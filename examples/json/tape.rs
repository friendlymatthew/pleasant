use pleasant::GpuStruct;

// byte offsets are inclusive, a missing end or parent uses u32::MAX
#[derive(Clone, Copy, Debug, PartialEq, Eq, GpuStruct)]
#[repr(C)]
pub(super) struct TapeEntry {
    pub start: u32,
    pub end: u32,
    pub depth: i32,
    pub parent: u32,
    pub kind: u32,
}
