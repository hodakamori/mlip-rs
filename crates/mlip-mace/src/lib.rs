//! The MACE family: generated kernels for mace-torch models.
//!
//! `mlip-codegen generate MODEL.model --name NAME` writes
//! `generated/mace/NAME/{model.rs, kernel.rs, weights.bin}`; the build script
//! compiles every such directory into [`models::MODELS`] (restricted with
//! `MLIP_MODELS=a,b`). Each entry's kernel is the specialised code; its
//! reference engine is [`generic`], a transcription of the NumPy reference
//! (`codegen/mlip_codegen/mace/reference.py`).
//!
//! The generated sources refer to `crate::desc`, `crate::kern` and
//! `crate::simd`; [`kern`] and [`simd`] re-export the shared building
//! blocks of `mlip-core` (plus MACE's own) so that they resolve here.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub mod desc;
pub mod generic;

pub use mlip_core::{neighbor, simd};
use mlip_core::{Graph, ModelEntry};

/// Kernel building blocks: everything from `mlip_core::kern` plus the
/// MACE-specific tuning knobs.
pub mod kern {
    pub use mlip_core::kern::*;

    /// Target size (bytes) of the per-block TP-weight buffer of the fused last
    /// layer (`MLIP_MACE_FUSED_BYTES` overrides; see docs/mace/phase4-optimizations.md).
    pub fn fused_block_bytes() -> f64 {
        use std::sync::OnceLock;
        static B: OnceLock<f64> = OnceLock::new();
        *B.get_or_init(|| {
            std::env::var("MLIP_MACE_FUSED_BYTES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(DEFAULT_FUSED_BYTES)
        })
    }
    pub const DEFAULT_FUSED_BYTES: f64 = 2.0e6;
}

/// Family name in [`ModelEntry::family`].
pub const FAMILY: &str = "mace";

/// The generic engine on an explicit graph (the body of every MACE model's
/// [`mlip_core::ReferenceFn`]).
pub fn reference(d: &desc::ModelDesc, w: &[f64], g: &Graph, forces: bool) -> kern::KernelOut {
    let edges = neighbor::EdgeList {
        offsets: Vec::new(),
        sender: g.sender.to_vec(),
        receiver: g.receiver.to_vec(),
        unit_shift: Vec::new(),
    };
    let f = generic::forward(d, w, g.positions, g.species, &edges, g.shifts);
    let forces = forces.then(|| generic::backward(d, w, g.positions, g.species, &edges, &f));
    kern::KernelOut {
        energy: f.energy,
        interaction_energy: f.interaction_energy,
        node_energy: f.node_energy,
        forces,
        timings: Vec::new(),
    }
}

/// The generated MACE models compiled into this build.
pub mod models {
    use super::ModelEntry;
    include!(concat!(env!("OUT_DIR"), "/models.rs"));
}
pub use models::MODELS;
