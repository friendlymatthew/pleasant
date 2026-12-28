mod bench;
mod strings;
mod tape;
mod token;
mod validate;

use anyhow::{Context, Result, ensure};
use pleasant::{
    Buffer, Compile, Gpu,
    monoid::{MaxU32, MinI32, MinU32, SumI32},
};
use std::{env, fs, path::PathBuf};

use crate::strings::{ComposeQuoteTransitions, quote_transition};
use crate::tape::TapeEntry;

const SAMPLE: &[u8] = include_bytes!("sample.json");

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1).peekable();
    let benchmark = args.next_if(|arg| arg == "--bench").is_some();
    let path = args.next().map(PathBuf::from);

    let bytes = match path {
        Some(path) => fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
        None => SAMPLE.to_vec(),
    };

    ensure!(!bytes.is_empty(), "invalid json at byte 0");

    let gpu = Gpu::new()?;
    let input = Buffer::from_slice(&gpu, &bytes)?;

    // step 1: determine the string state before each byte
    let string_state = input
        .iter()
        .map(quote_transition)
        .exclusive_prefix_scan(ComposeQuoteTransitions)
        .map(|prefix| prefix.from_outside);

    // step 2: mark the first and last byte of each token
    let (start_flags, ends) = string_state
        .enumerate()
        .with_buffer(&input)
        .map(|((i, state), bytes)| {
            let [previous, byte, next] = bytes.window::<3>(i, b' ');

            token::boundaries(state, previous, byte, next)
        })
        .unzip();

    // step 3: extract the byte offsets of token starts and inclusive ends
    let starts = start_flags
        .enumerate()
        .filter(|(_, start)| start)
        .map(|(i, _)| i);

    let ends = ends.enumerate().filter(|(_, end)| end).map(|(i, _)| i);

    // step 4: compute the nesting depth before each token
    let depths = starts
        .gather(&input.iter(), b' ')
        .map(token::depth_delta)
        .exclusive_prefix_scan(SumI32);

    // step 5: depth-one tokens belong to the root, only deeper tokens need a search
    let parents = depths
        .find_previous_if(
            MinI32,
            |depth| depth.gt(1),
            |earlier, current| earlier.lt(current),
        )
        .zip(&depths)
        .map(|(parent, depth)| depth.eq(1).then(0u32).otherwise(parent));

    // step 6: build one tape entry per token start
    let tape = starts
        .zip(&depths)
        .zip(&parents)
        .enumerate()
        .with_stream(&ends)
        .with_buffer(&input)
        .map(|(((i, ((start, depth), parent)), ends), bytes)| {
            let end = ends.get(i).unwrap_or(u32::MAX);
            let byte = bytes.get(start).unwrap_or(0);

            TapeEntry::expr(start, end, depth, parent, token::kind(byte))
        });

    // step 7: check the grammar and literal spelling in token order
    let token_error = starts
        .enumerate()
        .with_stream(&tape)
        .with_buffer(&input)
        .map(|(((i, _), entries), bytes)| validate::token_error(i, entries, bytes))
        .reduce(MinU32);

    // one-based starts distinguish leading whitespace from a token at byte zero
    let token_starts = start_flags
        .enumerate()
        .map(|(i, start)| start.then(i + 1).otherwise(0u32))
        .inclusive_prefix_scan(MaxU32);

    let markers = input
        .iter()
        .enumerate()
        .map(|(i, byte)| validate::digit(byte).then(0u32).otherwise(i))
        .exclusive_prefix_scan(MaxU32);

    // check number syntax, string escapes and utf-8 in byte order
    let byte_error = token_starts
        .zip(&markers)
        .enumerate()
        .with_stream(&string_state)
        .with_buffer(&input)
        .map(|(((i, (start, marker)), states), bytes)| {
            validate::byte_error(i, start, marker, states, bytes)
        })
        .reduce(MinU32);

    let graph = (tape, token_error, byte_error).compile()?;
    if benchmark {
        return bench::run(&gpu, &input, &bytes, &graph);
    }

    let (_tape, token_error, byte_error) = graph.run()?;
    let error = token_error.to_vec()?[0].min(byte_error.to_vec()?[0]);

    ensure!(error == validate::VALID, "invalid json at byte {error}");

    Ok(())
}
