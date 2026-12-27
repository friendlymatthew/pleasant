//! `cargo r --example balanced_parentheses`

use pleasant::{Buffer, Expr, Gpu, GpuStruct, Monoid};

const BUFFER_SIZE: usize = 1_000;

fn main() -> anyhow::Result<()> {
    let gpu = Gpu::new()?;

    let test_cases = [
        ("", true),
        ("(()())", true),
        ("(a + b) * (c + d)", true),
        ("(()", false),
        (")(", false),
    ];

    // we'll reuse the same GPU buffer across all test cases
    let input = Buffer::<u8>::zeros(&gpu, BUFFER_SIZE)?;

    // since each test case performs the same computation,
    // we only need to compile the graph once
    let graph = input
        .iter()
        .map(|byte| {
            let closes = byte.eq(b')').select(1u32, 0u32);
            let opens = byte.eq(b'(').select(1u32, 0u32);

            // we can even map to our own user defined types!
            Unmatched::expr(closes, opens)
        })
        .reduce(StackMonoid)
        .compile()?;

    for (text, expected) in test_cases {
        // upload the next input and load the graph
        input.copy_from_slice(&padded_bytes(text))?;

        let remaining = graph.run()?.to_vec()?[0];
        let balanced = remaining.opens == 0 && remaining.closes == 0;

        assert_eq!(balanced, expected, "{text:?}");
        println!("{text:?} → {balanced}");
    }

    Ok(())
}

#[derive(Clone, Copy, GpuStruct)]
#[repr(C)]
struct Unmatched {
    closes: u32,
    opens: u32,
}

// we can model a stack as a monoid by keeping track of unmatched
// opening and closing parentheses in each chunk
//
// This lets us validate balanced parentheses with a single
// parallel reduction!
struct StackMonoid;

impl Monoid for StackMonoid {
    type Element = Unmatched;

    fn identity(&self) -> Unmatched {
        Unmatched {
            closes: 0,
            opens: 0,
        }
    }

    fn combine<'a>(
        &self,
        left: Expr<'a, Unmatched>,
        right: Expr<'a, Unmatched>,
    ) -> Expr<'a, Unmatched> {
        // across the boundary, each '(' on the left can cancel 1 ')' on the right
        let pairs = left.opens.min(right.closes);

        let closes = left.closes + (right.closes - pairs);
        let opens = (left.opens - pairs) + right.opens;

        Unmatched::expr(closes, opens)
    }
}

fn padded_bytes(text: &str) -> [u8; BUFFER_SIZE] {
    let mut bs = [b' '; BUFFER_SIZE];
    bs[..text.len()].copy_from_slice(text.as_bytes());

    bs
}
