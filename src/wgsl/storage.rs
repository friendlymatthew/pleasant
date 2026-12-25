use super::emit_type;
use crate::types::Type;
use std::fmt::Write;

pub(super) fn packed(types: &[Type]) -> bool {
    types.iter().any(|ty| ty.packed_bits().is_some())
}

pub(super) fn lengths(types: &[Type], outputs: usize) -> String {
    if !packed(types) {
        return String::new();
    }
    let mut source = String::from("struct Lengths { count: u32,\n");
    for i in 0..types.len() {
        writeln!(source, "    len{i}: u32,").unwrap();
    }
    let binding = types.len() + outputs;
    writeln!(
        source,
        "}}\n@group(0) @binding({binding})\nvar<uniform> lengths: Lengths;\n"
    )
    .unwrap();
    source
}

pub(super) fn count(types: &[Type], name: &str) -> String {
    if packed(types) {
        "lengths.count".into()
    } else {
        format!("arrayLength(&{name})")
    }
}

pub(super) fn load(ty: Type, name: &str, index: &str) -> String {
    let Some(bits) = ty.packed_bits() else {
        return format!("{name}[{index}]");
    };
    let lanes = 32 / bits;
    let word = format!("{name}[{index} / {lanes}u]");
    format!("extractBits({word}, ({index} % {lanes}u) * {bits}u, {bits}u)")
}

pub(super) fn output(ty: Type, name: &str, binding: usize) -> String {
    format!(
        "@group(0) @binding({binding})\nvar<storage, read_write> {name}: array<{}>;",
        emit_type(ty)
    )
}

pub(super) fn lanes(ty: Type) -> u32 {
    32 / ty.packed_bits().unwrap_or(32)
}

// Pack a fixed number of block summaries held in workgroup memory.
pub(super) fn summaries(ty: Type, stride: u32, base: u32) -> String {
    let bits = ty.packed_bits().unwrap_or(32);
    (0..lanes(ty))
        .map(|slot| {
            let index = slot * stride + base;
            format!("(scratch[{index}] << {}u)", slot * bits)
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

// The final invocation may have fewer than a word of logical elements.
pub(super) fn word_store(bits: u32, count: &str, loads: &str, value: &str) -> String {
    let lanes = 32 / bits;
    format!(
        r#"let base = word * {lanes}u;
    if base < {count} {{
        {loads}var result = 0u;
        for (var slot = 0u; slot < {lanes}u; slot++) {{
            let i = base + slot;
            if i < {count} {{
                result |= ({value}) << (slot * {bits}u);
            }}
        }}
        output[word] = result;
    }}"#
    )
}
