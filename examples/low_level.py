"""The model directly, without ASE: arrays in, dict out."""

import mlip_rs
import numpy as np

print("families:", mlip_rs.families())
print("models:  ", mlip_rs.available_models())

model = mlip_rs.Model("mace-mp-0-small")
print(f"{model.name}: family {model.family}, cutoff {model.r_max} A, {len(model.elements)} elements")

# a water molecule in a 10 A box, not periodic
positions = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
out = model.compute(
    positions,
    [8, 1, 1],                      # atomic numbers
    [10, 0, 0, 0, 10, 0, 0, 0, 10],  # cell, row-major (ignored without pbc)
    [False, False, False],          # pbc
    forces=True,
    threads=1,
    dtype="float64",
)
print(f"E = {out['energy']:.6f} eV, {out['n_edges']} edges")
print("F =", np.array(out["forces"]).reshape(-1, 3).round(4).tolist())

# for a trajectory, a Session keeps a skin neighbour list between calls
session = mlip_rs.Session("mace-mp-0-small", skin=1.0)
for step in range(3):
    positions = positions + 0.01 * np.random.default_rng(step).normal(size=positions.shape)
    e = session.compute(positions, [8, 1, 1], [10, 0, 0, 0, 10, 0, 0, 0, 10], [False] * 3)["energy"]
    print(f"step {step}: {e:.6f} eV")
