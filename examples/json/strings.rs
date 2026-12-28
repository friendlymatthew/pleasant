use pleasant::{Expr, GpuStruct, Monoid};

pub(super) const OUTSIDE: u32 = 0;
pub(super) const INSIDE: u32 = 1;
pub(super) const ESCAPED: u32 = 2;

// each field gives the final state for one possible starting state
#[derive(Clone, Copy, GpuStruct)]
#[repr(C)]
pub(super) struct QuoteTransition {
    pub from_outside: u32,
    pub from_inside: u32,
    pub from_escaped: u32,
}

pub(super) fn quote_transition(byte: Expr<'_, u8>) -> Expr<'_, QuoteTransition> {
    let quote = byte.eq(b'"');
    let slash = byte.eq(b'\\');

    QuoteTransition::expr(
        quote.then(INSIDE).otherwise(OUTSIDE),
        quote.select(OUTSIDE, slash.select(ESCAPED, INSIDE)),
        INSIDE,
    )
}

pub(super) struct ComposeQuoteTransitions;

impl Monoid for ComposeQuoteTransitions {
    type Element = QuoteTransition;

    fn identity(&self) -> QuoteTransition {
        QuoteTransition {
            from_outside: OUTSIDE,
            from_inside: INSIDE,
            from_escaped: ESCAPED,
        }
    }

    fn combine<'a>(
        &self,
        earlier: Expr<'a, QuoteTransition>,
        later: Expr<'a, QuoteTransition>,
    ) -> Expr<'a, QuoteTransition> {
        let apply = |state: Expr<'a, u32>| {
            state.eq(OUTSIDE).select(
                later.from_outside,
                state
                    .eq(INSIDE)
                    .select(later.from_inside, later.from_escaped),
            )
        };

        QuoteTransition::expr(
            apply(earlier.from_outside),
            apply(earlier.from_inside),
            apply(earlier.from_escaped),
        )
    }
}
