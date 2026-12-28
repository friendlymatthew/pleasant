use super::emit_type;
use crate::{layout::KernelLayout, types::Type};
use std::fmt::Write;

pub(super) fn storage_type(ty: Type) -> String {
    if ty == Type::Bool {
        "u32".into()
    } else {
        emit_type(ty)
    }
}

// keep booleans logical inside expressions and numeric inside storage words
pub(super) fn unpack(bits: u32, value: String) -> String {
    if bits == 1 {
        format!("({value} != 0u)")
    } else {
        value
    }
}

pub(super) fn pack(bits: u32, value: &str) -> String {
    if bits == 1 {
        format!("select(0u, 1u, {value})")
    } else {
        value.into()
    }
}

pub(super) fn input_name(first: &str, index: usize) -> String {
    if index == 0 {
        first.into()
    } else {
        format!("input{index}")
    }
}

pub(super) fn declare_input(source: &mut String, index: usize, first: &str, ty: Type) {
    let name = input_name(first, index);
    let ty = storage_type(ty);

    writeln!(source, "@group(0) @binding({index})").unwrap();
    writeln!(source, "var<storage, read> {name}: array<{ty}>;\n").unwrap();
}

pub(super) fn bindings(layout: &KernelLayout, first: &str, outputs: &[&str]) -> String {
    assert_eq!(layout.outputs.len(), outputs.len());
    let mut source = super::emit::declarations(
        layout
            .inputs
            .iter()
            .map(|input| input.ty())
            .chain(layout.outputs.iter().copied()),
    );

    for (index, input) in layout.inputs.iter().enumerate() {
        declare_input(&mut source, index, first, input.ty());
    }

    if let Some(binding) = layout.lengths_binding() {
        source.push_str("struct Lengths { count: u32,\n");

        for i in 0..layout.inputs.len() {
            writeln!(source, "    len{i}: u32,").unwrap();
        }

        writeln!(
            source,
            "}}\n@group(0) @binding({binding})\nvar<uniform> lengths: Lengths;\n"
        )
        .unwrap();
    }

    for (slot, binding) in layout.dynamic_slots() {
        writeln!(
            source,
            "@group(0) @binding({binding})\nvar<uniform> count{slot}: u32;\n"
        )
        .unwrap();
    }

    for (index, name) in outputs.iter().enumerate() {
        if index > 0 {
            source.push_str("\n\n");
        }

        let binding = layout.inputs.len() + index;
        let ty = storage_type(layout.outputs[index]);
        writeln!(source, "@group(0) @binding({binding})").unwrap();
        write!(source, "var<storage, read_write> {name}: array<{ty}>;").unwrap();
    }

    source
}

pub(super) fn count(layout: &KernelLayout, name: &str) -> String {
    if layout.inputs[0].dynamic() {
        "count0".into()
    } else {
        capacity(layout, name)
    }
}

pub(super) fn capacity(layout: &KernelLayout, name: &str) -> String {
    if layout.lengths_binding().is_some() {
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

    unpack(
        bits,
        format!("extractBits({word}, ({index} % {lanes}u) * {bits}u, {bits}u)"),
    )
}

pub(super) fn lanes(ty: Type) -> u32 {
    32 / ty.packed_bits().unwrap_or(32)
}

// naga 31.0.1 gives workgroup bool arrays a one-byte stride
//
// todo: remove the u32 scratch workaround once we require a naga release
// that includes https://github.com/gfx-rs/wgpu/pull/11132
pub(super) fn scratch_combine(ty: Type, left: &str, right: &str) -> String {
    let bits = ty.packed_bits().unwrap_or(32);
    let left = unpack(bits, format!("scratch[{left}]"));
    let right = unpack(bits, format!("scratch[{right}]"));

    pack(bits, &format!("combine({left}, {right})"))
}

// boolean scratch entries are already zero or one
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

// the final invocation may have fewer than a word of logical elements
pub(super) fn word_store(bits: u32, count: &str, loads: &str, value: &str) -> String {
    let lanes = 32 / bits;
    let value = pack(bits, value);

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
