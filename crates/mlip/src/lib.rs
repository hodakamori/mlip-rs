//! Generated, model-specialised MLIP kernels: every model of every family
//! compiled into this build behind one registry.
//!
//! ```no_run
//! let entry = mlip::find_model("mace-off23-small").expect("not compiled in");
//! # let (positions, numbers) = (vec![[0.0; 3]], vec![8]);
//! let sys = mlip::System { positions: &positions, numbers: &numbers, cell: [[0.0; 3]; 3], pbc: [false; 3] };
//! let out = mlip::compute(entry, &sys, true, 0, mlip::kern::Precision::F64).unwrap();
//! println!("{} eV", out.energy);
//! ```
//!
//! Families are cargo features (`mace`, on by default); each one's crate
//! (`mlip-mace`, ...) owns its generated models. Everything else comes from
//! `mlip-core` and is re-exported here.

pub use mlip_core::*;

#[cfg(feature = "mace")]
pub use mlip_mace;

/// Every model compiled into this build, family by family.
pub fn models() -> impl Iterator<Item = &'static ModelEntry> {
    let none: &'static [ModelEntry] = &[];
    #[cfg(feature = "mace")]
    let mace = mlip_mace::MODELS;
    #[cfg(not(feature = "mace"))]
    let mace = none;
    // a new family: `.chain(mlip_<family>::MODELS)`
    none.iter().chain(mace.iter())
}

/// The model compiled in under `name`.
pub fn find_model(name: &str) -> Option<&'static ModelEntry> {
    models().find(|m| m.name == name)
}

/// Names of the families compiled into this build.
pub fn families() -> Vec<&'static str> {
    let f: &[&'static str] = &[
        #[cfg(feature = "mace")]
        mlip_mace::FAMILY,
    ];
    f.to_vec()
}

#[cfg(test)]
mod tests {
    #[test]
    fn registry_is_consistent() {
        for m in super::models() {
            assert!(super::families().contains(&m.family), "{}", m.name);
            assert!(m.r_max > 0.0 && !m.elements.is_empty(), "{}", m.name);
            assert!(std::ptr::eq(super::find_model(m.name).unwrap(), m));
        }
        assert!(super::find_model("no such model").is_none());
    }
}
