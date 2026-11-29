"""Generate model-specialised Rust inference kernels from trained MLIPs.

One subpackage per model family (:mod:`mlip_codegen.mace`, ...) extracts a
trained model and writes ``generated/<family>/<name>/``, which the family's
crate (``crates/mlip-<family>``) compiles in. :mod:`mlip_codegen.rust` and
:mod:`mlip_codegen.systems` are shared. See docs/adding-a-family.md.
"""

FAMILIES = ("mace",)


def family(name: str):
    """The family module ``mlip_codegen.<name>``."""
    import importlib

    if name not in FAMILIES:
        raise KeyError(f"unknown model family {name!r}; known: {FAMILIES}")
    return importlib.import_module(f"mlip_codegen.{name}")
