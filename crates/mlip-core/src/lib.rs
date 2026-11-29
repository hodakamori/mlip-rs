//! Model-independent runtime for generated MLIP kernels.
//!
//! A model *family* (MACE, ...) lives in its own crate (`mlip-mace`, ...):
//! its code generator writes one Rust module per trained model, and the
//! family crate registers each of them as a [`ModelEntry`]. Everything a
//! family needs that does not depend on the architecture is here:
//!
//! * [`neighbor`]: cell-list neighbour search (matscipy-equivalent edges)
//! * [`verlet`]: skin neighbour list reused across MD steps
//! * [`simd`]: the `Isa` back-ends (AVX-512, AVX2, scalar, wasm SIMD128;
//!   f64 and f32) with run-time dispatch, GEMM, vector exp / SiLU
//! * [`kern`]: precision, activations, radial basis, timers, threading
//!   (static partitions over rayon) and scratch-buffer pools
//! * [`weights`]: weight blobs embedded with `include_bytes!`
//!
//! The contract between a family and the runtime is [`KernelFn`]: the
//! weights, positions, species indices and a receiver-grouped (CSR) edge
//! list in; energy, per-atom energies and forces out. The driver functions
//! ([`compute`], [`compute_cached`], [`compute_reference`]) build the
//! neighbour list and map atomic numbers to species for every family alike.
//! See `docs/architecture.md` and `docs/adding-a-family.md`.

// Index-based loops mirror the tensor algebra they implement, and the
// kernels' inner functions take their operands explicitly.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub mod kern;
pub mod neighbor;
pub mod simd;
pub mod verlet;
pub mod weights;

/// A generated, model-specialised kernel:
/// `(weights, positions, species, offsets, sender, shifts, forces, threads,
/// precision)`.
///
/// * `species[i]` is the index of atom `i`'s element in
///   [`ModelEntry::elements`];
/// * the edges are grouped by receiver: the edges of receiver `j` are
///   `offsets[j]..offsets[j + 1]`, `sender[e]` is the other atom and
///   `shifts[e]` the Cartesian lattice shift, so the edge vector is
///   `positions[j] - positions[sender[e]] + shifts[e]` (all edges have
///   length `< r_max`);
/// * `threads` is the number of threads to use (0 = all cores);
/// * forces are returned in eV/Å when `forces` is set.
pub type KernelFn = fn(
    &[f64],
    &[[f64; 3]],
    &[usize],
    &[usize],
    &[u32],
    &[[f64; 3]],
    bool,
    usize,
    kern::Precision,
) -> kern::KernelOut;

/// An explicit graph for a family's reference engine: directed edges
/// `sender[e] -> receiver[e]` with Cartesian shifts (any order).
pub struct Graph<'a> {
    pub positions: &'a [[f64; 3]],
    pub species: &'a [usize],
    pub sender: &'a [u32],
    pub receiver: &'a [u32],
    pub shifts: &'a [[f64; 3]],
}

/// A family's straightforward reference engine (f64, one thread), against
/// which its specialised kernels are validated: `(weights, graph, forces)`.
pub type ReferenceFn = fn(&[f64], &Graph, bool) -> kern::KernelOut;

/// A generated model compiled into this build.
pub struct ModelEntry {
    /// Name given at generation time (`mlip-codegen generate --name`).
    pub name: &'static str,
    /// Model family (`"mace"`, ...).
    pub family: &'static str,
    /// Cutoff radius (Å).
    pub r_max: f64,
    /// Atomic numbers the model covers; the species index is the position.
    pub elements: &'static [u32],
    /// The model's parameters (little-endian `f64` blob).
    pub weights: fn() -> &'static [f64],
    /// The specialised kernel.
    pub kernel: KernelFn,
    /// The family's reference engine, if it has one.
    pub reference: Option<ReferenceFn>,
}

/// Atomic system in Cartesian Å.
pub struct System<'a> {
    pub positions: &'a [[f64; 3]],
    pub numbers: &'a [u32],
    pub cell: [[f64; 3]; 3],
    pub pbc: [bool; 3],
}

#[derive(Debug)]
pub enum Error {
    UnknownElement(u32),
    Shape(&'static str),
    NoReference(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnknownElement(z) => write!(f, "element Z={z} is not supported by this model"),
            Error::Shape(s) => write!(f, "{s}"),
            Error::NoReference(m) => write!(f, "model {m:?} has no reference engine"),
        }
    }
}
impl std::error::Error for Error {}

/// Species indices of `numbers` in `elements`.
pub fn species(elements: &[u32], numbers: &[u32]) -> Result<Vec<usize>, Error> {
    numbers
        .iter()
        .map(|&z| {
            elements
                .iter()
                .position(|&t| t == z)
                .ok_or(Error::UnknownElement(z))
        })
        .collect()
}

/// Energy, per-atom energies and (optionally) forces of one system.
#[derive(Clone, Debug)]
pub struct Output {
    pub energy: f64,
    /// Energy without the isolated-atom reference energies (where the
    /// family has them; otherwise equal to `energy`).
    pub interaction_energy: f64,
    pub timings: Vec<(&'static str, f64)>,
    pub node_energy: Vec<f64>,
    pub forces: Option<Vec<[f64; 3]>>,
    pub n_edges: usize,
}

fn check(sys: &System) -> Result<(), Error> {
    if sys.positions.len() != sys.numbers.len() {
        return Err(Error::Shape("positions and numbers differ in length"));
    }
    Ok(())
}

fn finish(k: kern::KernelOut, mut timings: Vec<(&'static str, f64)>, n_edges: usize) -> Output {
    timings.extend(k.timings);
    Output {
        energy: k.energy,
        interaction_energy: k.interaction_energy,
        node_energy: k.node_energy,
        forces: k.forces,
        n_edges,
        timings,
    }
}

/// Neighbour list + the family's reference engine.
pub fn compute_reference(entry: &ModelEntry, sys: &System, forces: bool) -> Result<Output, Error> {
    check(sys)?;
    let reference = entry.reference.ok_or(Error::NoReference(entry.name))?;
    let sp = species(entry.elements, sys.numbers)?;
    let edges = neighbor::build(sys.positions, &sys.cell, sys.pbc, entry.r_max);
    let shifts = neighbor::shifts(&edges, &sys.cell);
    let g = Graph {
        positions: sys.positions,
        species: &sp,
        sender: &edges.sender,
        receiver: &edges.receiver,
        shifts: &shifts,
    };
    let k = reference((entry.weights)(), &g, forces);
    Ok(finish(k, Vec::new(), edges.len()))
}

/// Neighbour list + generated (specialised) kernel.
pub fn compute(
    entry: &ModelEntry,
    sys: &System,
    forces: bool,
    threads: usize,
    precision: kern::Precision,
) -> Result<Output, Error> {
    check(sys)?;
    let sp = species(entry.elements, sys.numbers)?;
    let mut tm = kern::Timer::new();
    let edges = neighbor::build(sys.positions, &sys.cell, sys.pbc, entry.r_max);
    let shifts = neighbor::shifts(&edges, &sys.cell);
    tm.lap("neighbor_list");
    let k = (entry.kernel)(
        (entry.weights)(),
        sys.positions,
        &sp,
        &edges.offsets,
        &edges.sender,
        &shifts,
        forces,
        threads,
        precision,
    );
    Ok(finish(k, tm.laps, edges.len()))
}

/// Like [`compute`], reusing a skin neighbour list across calls.
pub fn compute_cached(
    entry: &ModelEntry,
    sys: &System,
    forces: bool,
    threads: usize,
    precision: kern::Precision,
    cache: &mut verlet::NeighborCache,
) -> Result<Output, Error> {
    check(sys)?;
    let sp = species(entry.elements, sys.numbers)?;
    let mut tm = kern::Timer::new();
    let (edges, shifts) = cache.active(sys.positions, &sys.cell, sys.pbc, entry.r_max);
    tm.lap("neighbor_list");
    let k = (entry.kernel)(
        (entry.weights)(),
        sys.positions,
        &sp,
        &edges.offsets,
        &edges.sender,
        &shifts,
        forces,
        threads,
        precision,
    );
    Ok(finish(k, tm.laps, edges.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zero_kernel(
        _w: &[f64],
        pos: &[[f64; 3]],
        _sp: &[usize],
        offsets: &[usize],
        _sender: &[u32],
        _shifts: &[[f64; 3]],
        forces: bool,
        _threads: usize,
        _p: kern::Precision,
    ) -> kern::KernelOut {
        // energy = number of edges, so the driver's edge list is visible
        let n_edges = offsets[pos.len()] as f64;
        kern::KernelOut {
            energy: n_edges,
            interaction_energy: n_edges,
            node_energy: vec![0.0; pos.len()],
            forces: forces.then(|| vec![[0.0; 3]; pos.len()]),
            timings: vec![("zero", 0.0)],
        }
    }

    fn no_weights() -> &'static [f64] {
        &[]
    }

    const ENTRY: ModelEntry = ModelEntry {
        name: "zero",
        family: "test",
        r_max: 1.5,
        elements: &[1, 8],
        weights: no_weights,
        kernel: zero_kernel,
        reference: None,
    };

    fn dimer() -> (Vec<[f64; 3]>, Vec<u32>) {
        (vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![8, 1])
    }

    #[test]
    fn species_follow_the_element_table() {
        assert_eq!(species(&[1, 8], &[8, 1, 1]).unwrap(), vec![1, 0, 0]);
        assert!(matches!(
            species(&[1, 8], &[6]),
            Err(Error::UnknownElement(6))
        ));
    }

    #[test]
    fn drivers_pass_the_edge_list_to_the_kernel() {
        let (pos, z) = dimer();
        let sys = System {
            positions: &pos,
            numbers: &z,
            cell: [[0.0; 3]; 3],
            pbc: [false; 3],
        };
        let out = compute(&ENTRY, &sys, true, 1, kern::Precision::F64).unwrap();
        assert_eq!((out.energy, out.n_edges), (2.0, 2));
        assert_eq!(out.forces.unwrap().len(), 2);
        assert_eq!(out.timings[0].0, "neighbor_list");
        let mut cache = verlet::NeighborCache::new(0.5);
        let out = compute_cached(&ENTRY, &sys, false, 1, kern::Precision::F64, &mut cache).unwrap();
        assert_eq!((out.energy, out.forces.is_none()), (2.0, true));
    }

    #[test]
    fn drivers_reject_bad_input() {
        let (pos, _) = dimer();
        let sys = System {
            positions: &pos,
            numbers: &[8],
            cell: [[0.0; 3]; 3],
            pbc: [false; 3],
        };
        assert!(matches!(
            compute(&ENTRY, &sys, false, 1, kern::Precision::F64),
            Err(Error::Shape(_))
        ));
        let z = [8, 6];
        let sys = System {
            positions: &pos,
            numbers: &z,
            cell: [[0.0; 3]; 3],
            pbc: [false; 3],
        };
        assert!(matches!(
            compute(&ENTRY, &sys, false, 1, kern::Precision::F64),
            Err(Error::UnknownElement(6))
        ));
        let z = [8, 1];
        let sys = System {
            positions: &pos,
            numbers: &z,
            cell: [[0.0; 3]; 3],
            pbc: [false; 3],
        };
        assert!(matches!(
            compute_reference(&ENTRY, &sys, false),
            Err(Error::NoReference("zero"))
        ));
    }
}
