//! A dependency-free C ABI over the generated kernels of every model family
//! compiled in, for wasm32 (`cargo build --release -p mlip-wasm --target
//! wasm32-unknown-unknown`, with `RUSTFLAGS="-C target-feature=+simd128"`
//! for the SIMD128 kernels).
//!
//! The host allocates input/output buffers in the module's memory with
//! [`mlip_alloc`], fills them, and calls [`mlip_compute`]. Models are
//! addressed by index (`0..mlip_n_models()`, names via [`mlip_model_name`]).
//! `tests/wasm/run.mjs` is the reference harness (node).

use mlip::kern::Precision;
use mlip::{ModelEntry, System};

fn model(i: u32) -> Option<&'static ModelEntry> {
    mlip::models().nth(i as usize)
}

/// Allocate `bytes` bytes (8-byte aligned) in linear memory.
#[no_mangle]
pub extern "C" fn mlip_alloc(bytes: usize) -> *mut u8 {
    let mut v = Vec::<u64>::with_capacity(bytes.div_ceil(8));
    let p = v.as_mut_ptr() as *mut u8;
    std::mem::forget(v);
    p
}

/// Free memory returned by [`mlip_alloc`] with the same `bytes`.
///
/// # Safety
/// `p` must come from `mlip_alloc(bytes)` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn mlip_free(p: *mut u8, bytes: usize) {
    drop(Vec::<u64>::from_raw_parts(
        p as *mut u64,
        0,
        bytes.div_ceil(8),
    ));
}

#[no_mangle]
pub extern "C" fn mlip_n_models() -> u32 {
    mlip::models().count() as u32
}

/// Copy model `i`'s name into `out` (at most `cap` bytes); returns its length.
///
/// # Safety
/// `out` must be valid for `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn mlip_model_name(i: u32, out: *mut u8, cap: u32) -> u32 {
    let Some(m) = model(i) else {
        return 0;
    };
    let b = m.name.as_bytes();
    let n = b.len().min(cap as usize);
    std::ptr::copy_nonoverlapping(b.as_ptr(), out, n);
    b.len() as u32
}

/// 1 if the SIMD128 kernels were compiled in.
#[no_mangle]
pub extern "C" fn mlip_simd128() -> u32 {
    cfg!(all(target_arch = "wasm32", target_feature = "simd128")) as u32
}

/// Energy (and forces) of one system. `pbc` bit `d` = periodic along cell
/// vector `d`; `f32` selects the f32 kernels. Writes `energy[0]` and, when
/// `forces` is non-null, `forces[0..3n]`. Returns 0 on success, 1 for an
/// unknown model, 2 for an element the model does not cover.
///
/// # Safety
/// Pointers must be valid for `3n` (positions, forces), `n` (numbers), `9`
/// (cell) and `1` (energy) elements.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mlip_compute(
    index: u32,
    n: u32,
    positions: *const f64,
    numbers: *const u32,
    cell: *const f64,
    pbc: u32,
    f32: u32,
    energy: *mut f64,
    forces: *mut f64,
) -> i32 {
    let Some(entry) = model(index) else {
        return 1;
    };
    let n = n as usize;
    let pos: Vec<[f64; 3]> = (0..n)
        .map(|i| {
            [
                *positions.add(3 * i),
                *positions.add(3 * i + 1),
                *positions.add(3 * i + 2),
            ]
        })
        .collect();
    let nums = std::slice::from_raw_parts(numbers, n);
    let c = std::slice::from_raw_parts(cell, 9);
    let sys = System {
        positions: &pos,
        numbers: nums,
        cell: [[c[0], c[1], c[2]], [c[3], c[4], c[5]], [c[6], c[7], c[8]]],
        pbc: [pbc & 1 != 0, pbc & 2 != 0, pbc & 4 != 0],
    };
    let prec = if f32 != 0 {
        Precision::F32
    } else {
        Precision::F64
    };
    match mlip::compute(entry, &sys, !forces.is_null(), 1, prec) {
        Ok(out) => {
            *energy = out.energy;
            if let Some(f) = out.forces {
                let out = std::slice::from_raw_parts_mut(forces, 3 * n);
                for (dst, v) in out.chunks_exact_mut(3).zip(&f) {
                    dst.copy_from_slice(v);
                }
            }
            0
        }
        Err(_) => 2,
    }
}
