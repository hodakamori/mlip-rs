"""Relax the atomic positions of a crystal with a vacancy."""

from ase.build import bulk
from ase.optimize import BFGS
from mlip_rs import MlipCalculator

atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))  # 64 atoms
del atoms[0]  # vacancy
atoms.calc = MlipCalculator("mace-mp-0-small")

e0 = atoms.get_potential_energy()
opt = BFGS(atoms, logfile=None)
opt.run(fmax=0.01, steps=200)
print(f"{opt.nsteps} steps: E {e0:.4f} -> {atoms.get_potential_energy():.4f} eV, |F|max {abs(atoms.get_forces()).max():.4f} eV/A")
