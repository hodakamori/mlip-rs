"""Generated, model-specialised MLIP kernels (Rust) for Python / ASE.

Every model of every family compiled into this build is reachable by name:
``Model(name)`` / ``Session(name)`` (``available_models()``, ``families()``).
"""

from ._mlip_rs import Model, Session, available_models, families, neighbor_list

__all__ = ["Model", "Session", "available_models", "families", "neighbor_list", "MlipCalculator"]


def __getattr__(name):
    # ASE is optional: import the calculator lazily
    if name == "MlipCalculator":
        from .calculator import MlipCalculator

        return MlipCalculator
    raise AttributeError(name)
