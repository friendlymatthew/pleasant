mod emit;
mod map;
mod reduce;

pub(crate) use emit::emit_function;
use emit::{emit_literal, emit_type};
pub(crate) use map::emit_map;
pub(crate) use reduce::emit_reduce;
