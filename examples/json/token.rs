use crate::strings::{INSIDE, OUTSIDE};
use pleasant::Expr;

fn is_punctuation(byte: Expr<'_, u8>) -> Expr<'_, bool> {
    byte.eq(b'{') | byte.eq(b'}') | byte.eq(b'[') | byte.eq(b']') | byte.eq(b':') | byte.eq(b',')
}

fn is_whitespace(byte: Expr<'_, u8>) -> Expr<'_, bool> {
    byte.eq(b' ') | byte.eq(b'\t') | byte.eq(b'\n') | byte.eq(b'\r')
}

pub(super) fn is_delimiter(byte: Expr<'_, u8>) -> Expr<'_, bool> {
    is_punctuation(byte) | is_whitespace(byte) | byte.eq(b'"')
}

pub(super) fn boundaries<'a>(
    state: Expr<'a, u32>,
    previous: Expr<'a, u8>,
    byte: Expr<'a, u8>,
    next: Expr<'a, u8>,
) -> (Expr<'a, bool>, Expr<'a, bool>) {
    let outside = state.eq(OUTSIDE);
    let punctuation = outside & is_punctuation(byte);
    let string_start = outside & byte.eq(b'"');
    let string_end = state.eq(INSIDE) & byte.eq(b'"');

    // numbers and literals continue until the next delimiter
    let primitive = outside & !is_delimiter(byte);

    let start = punctuation | string_start | (primitive & is_delimiter(previous));
    let end = punctuation | string_end | (primitive & is_delimiter(next));

    (start, end)
}

pub(super) fn depth_delta(byte: Expr<'_, u8>) -> Expr<'_, i32> {
    let open = byte.eq(b'{') | byte.eq(b'[');
    let close = byte.eq(b'}') | byte.eq(b']');

    open.select(1i32, close.select(-1i32, 0))
}

pub(super) const UNKNOWN: u32 = 0;
pub(super) const OBJECT_START: u32 = 1;
pub(super) const OBJECT_END: u32 = 2;
pub(super) const ARRAY_START: u32 = 3;
pub(super) const ARRAY_END: u32 = 4;
pub(super) const COLON: u32 = 5;
pub(super) const COMMA: u32 = 6;
pub(super) const STRING: u32 = 7;
pub(super) const NUMBER: u32 = 8;
pub(super) const TRUE: u32 = 9;
pub(super) const FALSE: u32 = 10;
pub(super) const NULL: u32 = 11;

// classify by the first byte and leave validation of the full token for later
pub(super) fn kind(byte: Expr<'_, u8>) -> Expr<'_, u32> {
    let number = byte.eq(b'-') | (byte.ge(b'0') & byte.le(b'9'));
    let mut kind = number.then(NUMBER).otherwise(UNKNOWN);

    for (first, tag) in [
        (b'{', OBJECT_START),
        (b'}', OBJECT_END),
        (b'[', ARRAY_START),
        (b']', ARRAY_END),
        (b':', COLON),
        (b',', COMMA),
        (b'"', STRING),
        (b't', TRUE),
        (b'f', FALSE),
        (b'n', NULL),
    ] {
        kind = byte.eq(first).then(tag).otherwise(kind);
    }

    kind
}

#[cfg(test)]
pub(super) mod tests {
    use crate::{
        SAMPLE,
        strings::{ComposeQuoteTransitions, quote_transition},
        tape::TapeEntry,
        token, validate,
    };
    use anyhow::Result;
    use pleasant::{
        Buffer, Compile, ComputeGraph, Dynamic, Gpu,
        monoid::{MaxU32, MinI32, MinU32, SumI32},
    };

    type Tape = Buffer<TapeEntry, Dynamic>;

    pub(crate) type Output = (Tape, Buffer<u32>, Buffer<u32>);

    pub(crate) fn test_graph(input: &Buffer<u8>) -> Result<ComputeGraph<Output>> {
        let string_state = input
            .iter()
            .map(quote_transition)
            .exclusive_prefix_scan(ComposeQuoteTransitions)
            .map(|prefix| prefix.from_outside);

        let (start_flags, ends) = string_state
            .enumerate()
            .with_buffer(input)
            .map(|((i, state), bytes)| {
                let [previous, byte, next] = bytes.window::<3>(i, b' ');

                super::boundaries(state, previous, byte, next)
            })
            .unzip();

        let starts = start_flags
            .enumerate()
            .filter(|(_, start)| start)
            .map(|(i, _)| i);

        let ends = ends.enumerate().filter(|(_, end)| end).map(|(i, _)| i);

        let depths = starts
            .gather(&input.iter(), b' ')
            .map(super::depth_delta)
            .exclusive_prefix_scan(SumI32);

        let parents = depths
            .find_previous_if(
                MinI32,
                |depth| depth.gt(1),
                |earlier, current| earlier.lt(current),
            )
            .zip(&depths)
            .map(|(parent, depth)| depth.eq(1).then(0u32).otherwise(parent));

        let tape = starts
            .zip(&depths)
            .zip(&parents)
            .enumerate()
            .with_stream(&ends)
            .with_buffer(input)
            .map(|(((i, ((start, depth), parent)), ends), bytes)| {
                let end = ends.get(i).unwrap_or(u32::MAX);
                let byte = bytes.get(start).unwrap_or(0);

                TapeEntry::expr(start, end, depth, parent, token::kind(byte))
            });

        let token_error = starts
            .enumerate()
            .with_stream(&tape)
            .with_buffer(input)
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
            .with_buffer(input)
            .map(|(((i, (start, marker)), states), bytes)| {
                validate::byte_error(i, start, marker, states, bytes)
            })
            .reduce(MinU32);

        (tape, token_error, byte_error).compile()
    }

    // walk whole tokens sequentially so the reference needs no neighboring byte masks
    fn reference(bytes: &[u8]) -> Vec<TapeEntry> {
        let mut entries = Vec::new();
        let mut stack = Vec::new();
        let mut i = 0;

        while i < bytes.len() {
            if bytes[i].is_ascii_whitespace() {
                i += 1;
                continue;
            }

            let index = entries.len() as u32;
            let start = i as u32;
            let depth = stack.len() as i32;
            let parent = stack.last().copied().unwrap_or(u32::MAX);
            let first = bytes[i];
            i += 1;

            let mut end = start;
            let kind = match first {
                b'"' => {
                    while i < bytes.len() && bytes[i] != b'"' {
                        i += if bytes[i] == b'\\' { 2 } else { 1 };
                    }

                    end = if i < bytes.len() { i as u32 } else { u32::MAX };
                    i += 1;

                    token::STRING
                }
                b'{' | b'[' => {
                    stack.push(index);

                    if first == b'{' {
                        token::OBJECT_START
                    } else {
                        token::ARRAY_START
                    }
                }
                b'}' | b']' => {
                    stack.pop();

                    if first == b'}' {
                        token::OBJECT_END
                    } else {
                        token::ARRAY_END
                    }
                }
                b',' => token::COMMA,
                b':' => token::COLON,
                _ => {
                    while i < bytes.len()
                        && !bytes[i].is_ascii_whitespace()
                        && !b"{}[],:\"".contains(&bytes[i])
                    {
                        i += 1;
                    }

                    end = (i - 1) as u32;

                    match &bytes[start as usize..i] {
                        b"true" => token::TRUE,
                        b"false" => token::FALSE,
                        b"null" => token::NULL,
                        _ if first.is_ascii_digit() || first == b'-' => token::NUMBER,
                        _ => token::UNKNOWN,
                    }
                }
            };

            entries.push(TapeEntry {
                start,
                end,
                depth,
                parent,
                kind,
            });
        }

        entries
    }

    fn check(bytes: &[u8], (tape, tokens, raw): Output) -> Result<()> {
        let error = tokens.to_vec()?[0].min(raw.to_vec()?[0]);
        assert_eq!(error, validate::VALID, "error at {error}");
        assert_eq!(tape.to_vec()?, reference(bytes));

        Ok(())
    }

    #[test]
    fn sample_shares_token_boundaries_with_parent_search() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, SAMPLE)?;
        let graph = test_graph(&input)?;
        let (output, profile) = graph.profile()?;

        let count = |name: &str| {
            profile
                .stages
                .iter()
                .filter(|stage| stage.name == name)
                .count()
        };

        assert_eq!(count("exclusive_prefix_scan"), 3);
        assert_eq!(count("inclusive_prefix_scan"), 1);
        assert_eq!(count("unzip"), 1);
        assert_eq!(count("filter"), 2);
        assert_eq!(count("find_previous_if"), 1);

        check(SAMPLE, output)
    }

    #[test]
    fn positions_are_ordered_and_inclusive() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, b"[123,true]")?;
        let entries = test_graph(&input)?.run()?.0.to_vec()?;
        let fields: Vec<_> = entries
            .iter()
            .map(|e| (e.start, e.end, e.depth, e.parent, e.kind))
            .collect();

        assert_eq!(
            fields,
            [
                (0, 0, 0, u32::MAX, token::ARRAY_START),
                (1, 3, 1, 0, token::NUMBER),
                (4, 4, 1, 0, token::COMMA),
                (5, 8, 1, 0, token::TRUE),
                (9, 9, 1, 0, token::ARRAY_END),
            ]
        );

        Ok(())
    }

    #[test]
    fn depth_precedes_each_token_and_ignores_quoted_brackets() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, br#"{"a":[1,"[{{"]}"#)?;
        let entries = test_graph(&input)?.run()?.0.to_vec()?;
        let depths: Vec<_> = entries.iter().map(|e| e.depth).collect();
        let parents: Vec<_> = entries.iter().map(|e| e.parent).collect();

        assert_eq!(depths, [0, 1, 1, 1, 2, 2, 2, 2, 1]);
        assert_eq!(parents, [u32::MAX, 0, 0, 0, 3, 3, 3, 3, 0]);

        Ok(())
    }

    #[test]
    fn parents_match_openers_across_sibling_containers() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, b" [ [], {}, [0] ]")?;
        let entries = test_graph(&input)?.run()?.0.to_vec()?;
        let parents: Vec<_> = entries.iter().map(|e| e.parent).collect();

        assert_eq!(parents, [u32::MAX, 0, 1, 0, 0, 4, 0, 0, 7, 7, 0]);

        Ok(())
    }

    #[test]
    fn flat_and_nested_arrays_share_a_replayed_parent_search() -> Result<()> {
        let gpu = Gpu::new()?;
        let flat = format!("[{}0]  ", "0,".repeat(2048));
        let nested = format!("[[{}0]]", "0,".repeat(2048));
        let input = Buffer::from_slice(&gpu, flat.as_bytes())?;
        let graph = test_graph(&input)?;

        for document in [&flat, &nested, &flat] {
            input.copy_from_slice(document.as_bytes())?;

            check(document.as_bytes(), graph.run()?)?;
        }

        Ok(())
    }

    #[test]
    fn depths_and_parents_cross_workgroup_boundaries() -> Result<()> {
        let gpu = Gpu::new()?;
        let bytes = format!("[{}1]", "[0],".repeat(1024));
        let input = Buffer::from_slice(&gpu, bytes.as_bytes())?;
        let graph = test_graph(&input)?;

        check(bytes.as_bytes(), graph.run()?)
    }

    #[test]
    fn parent_survives_a_deeply_nested_sibling() -> Result<()> {
        let gpu = Gpu::new()?;
        let bytes = format!("[{}0{},1]", "[".repeat(4096), "]".repeat(4096));
        let input = Buffer::from_slice(&gpu, bytes.as_bytes())?;
        let graph = test_graph(&input)?;

        check(bytes.as_bytes(), graph.run()?)
    }

    #[test]
    fn tokens_match_sequential_stack() -> Result<()> {
        let gpu = Gpu::new()?;
        let documents: &[&[u8]] = &[
            b"0",
            b"-12.34e+5",
            b"false",
            b"\"\"",
            b"\t[true, null,\r\nfalse,{},[]] ",
            r#"{"é":"\"{}[]:,猫","empty":""}"#.as_bytes(),
        ];

        for &bytes in documents {
            serde_json::from_slice::<serde_json::Value>(bytes)?;

            let input = Buffer::from_slice(&gpu, bytes)?;
            let graph = test_graph(&input)?;

            check(bytes, graph.run()?)?;
        }

        Ok(())
    }

    #[test]
    fn unmatched_start_keeps_its_tape_entry() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, br#"{"name":"alice"#)?;
        let entries = test_graph(&input)?.run()?.0.to_vec()?;

        assert_eq!(entries.len(), 4);
        assert_eq!(
            entries[3],
            TapeEntry {
                start: 8,
                end: u32::MAX,
                depth: 1,
                parent: 0,
                kind: token::STRING,
            }
        );

        Ok(())
    }

    #[test]
    fn replay_updates_the_tape() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::<u8>::zeros(&gpu, 5)?;
        let graph = test_graph(&input)?;

        for bytes in [
            b"[1,2]", b"[[0]]", b"\"a,b\"", b"     ", b"\"open", b"12345",
        ] {
            input.copy_from_slice(bytes)?;

            let (tape, tokens, raw) = graph.run()?;
            let error = tokens.to_vec()?[0].min(raw.to_vec()?[0]);

            assert_eq!(tape.to_vec()?, reference(bytes));
            assert_eq!(
                error == validate::VALID,
                serde_json::from_slice::<serde_json::Value>(bytes).is_ok()
            );
        }

        Ok(())
    }

    #[test]
    fn escaped_quotes_cross_scan_boundaries() -> Result<()> {
        let gpu = Gpu::new()?;

        for count in [255, 256, 65_535, 65_536] {
            let mut bytes = vec![b'"'];
            bytes.extend(std::iter::repeat_n(b'\\', count));
            bytes.push(b'"');

            if count % 2 == 1 {
                bytes.extend_from_slice(b",[]\"");
            }

            serde_json::from_slice::<String>(&bytes)?;

            let input = Buffer::from_slice(&gpu, &bytes)?;
            let graph = test_graph(&input)?;

            check(&bytes, graph.run()?)?;
        }

        Ok(())
    }
}
