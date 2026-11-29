"""Energy and forces of a crystal with the ASE calculator."""

from ase.build import bulk
from mlip_rs import MlipCalculator

atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((3, 3, 3))  # 108 atoms
atoms.rattle(0.05, seed=0)
atoms.calc = MlipCalculator("mace-mp-0-small")  # threads=0: every core

print(f"energy  {atoms.get_potential_energy():.6f} eV")
print(f"|F|max  {abs(atoms.get_forces()).max():.4f} eV/A")
print(f"per atom {atoms.get_potential_energies()[:3]} eV")
