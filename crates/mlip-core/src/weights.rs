//! Weight blobs embedded in the generated model modules (`include_bytes!`).
//!
//! Every model family's generated module stores its dense parameters as one
//! little-endian `f64` blob next to the Rust source; these helpers turn the
//! embedded bytes into a `&'static [f64]` without copying.

/// View an `include_bytes!` blob as `&[f64]`.
///
/// The generated code wraps the bytes in a 64-byte aligned static, so the
/// cast is sound; length and endianness are checked here.
pub fn weights_from_bytes(bytes: &'static [u8], n: usize) -> &'static [f64] {
    #[cfg(not(target_endian = "little"))]
    compile_error!("weight blobs are little-endian");
    assert_eq!(bytes.len(), n * 8, "weight blob has the wrong size");
    assert_eq!(bytes.as_ptr() as usize % 8, 0, "weight blob is not aligned");
    // SAFETY: length checked, alignment checked, every bit pattern is a valid f64.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f64, n) }
}

/// 64-byte aligned wrapper so `include_bytes!` data can be read as `f64`.
#[repr(C, align(64))]
pub struct Aligned<B: ?Sized> {
    pub bytes: B,
}
