"""Molecular dynamics: NVT Langevin, then NVE, with the f32 kernels."""

import numpy as np
from ase import units
from ase.build import bulk
from ase.md.langevin import Langevin
from ase.md.verlet import VelocityVerlet
from mlip_rs import MlipCalculator

atoms = bulk("Al", "fcc", a=4.05, cubic=True).repeat((4, 4, 4))  # 256 atoms
# dtype="float32": about 2-3x faster, within 1e-6 eV/atom and 1e-4 eV/A of f64
atoms.calc = MlipCalculator("mace-mp-0-small", dtype="float32")

# velocities for 600 K: half of the kinetic energy goes into the potential
rng = np.random.default_rng(0)
m = atoms.get_masses()[:, None]
atoms.set_momenta(rng.normal(size=(len(atoms), 3)) * np.sqrt(m * units.kB * 600))

Langevin(atoms, 2 * units.fs, temperature_K=300, friction=0.02, fixcm=False, rng=rng).run(100)
e0 = atoms.get_total_energy()
VelocityVerlet(atoms, 1 * units.fs).run(100)
drift = (atoms.get_total_energy() - e0) / len(atoms) * 1e3
print(f"T = {atoms.get_temperature():.0f} K, NVE energy change over 100 fs: {drift:+.3f} meV/atom")
session = atoms.calc.session  # the skin neighbour list kept between steps
print(f"neighbour list: {session.rebuilds} builds, {session.reuses} reuses")
