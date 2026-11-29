"""The MACE family: mace-torch 0.3.17 ``MACE`` / ``ScaleShiftMACE`` models.

* :mod:`.extract`: probe a torch model into a :class:`~.spec.ModelSpec`
  (no guessed layouts: unit inputs and least squares, see docs/mace/)
* :mod:`.reference`: NumPy forward from the spec alone (Phase 1 gate)
* :mod:`.rustgen` / :mod:`.kernelgen`: the Rust module (descriptor,
  weight blob) and the model-specialised kernel
* :mod:`.testmodels`: randomly initialised test models
* :mod:`.torchref`: mace-torch helpers for validation

The family interface used by :mod:`mlip_codegen.cli` is :data:`FAMILY`,
:func:`detect`, :func:`add_arguments`, :func:`generate`,
:func:`test_models` and :data:`FOUNDATION_MODELS`.
"""

from __future__ import annotations

from pathlib import Path

FAMILY = "mace"

# downloaded by scripts/fetch_models.sh
FOUNDATION_MODELS = ("mace-mp-0-small", "mace-mp-0-medium", "mace-off23-small")


def detect(model) -> bool:
    """Is ``model`` (an object loaded with ``torch.load``) one this family handles?"""
    try:
        from mace.modules.models import MACE
    except ImportError:
        return False
    return isinstance(model, MACE)


def add_arguments(p) -> None:
    g = p.add_argument_group("MACE generator options (measured trade-offs: docs/mace/)")
    g.add_argument("--no-const-dims", action="store_true", help="read the channel count at run time")
    g.add_argument("--no-unroll", action="store_true", help="table-driven contraction instead of straight-line code")
    g.add_argument("--no-fuse", action="store_true", help="do not fuse the last layer's backward into its forward")
    g.add_argument("--no-elem-fact", action="store_true", help="do not factorise layer 0 by element")


def options(args) -> dict:
    return dict(
        const_dims=not getattr(args, "no_const_dims", False),
        unroll=not getattr(args, "no_unroll", False),
        fuse_last=not getattr(args, "no_fuse", False),
        elem_fact=not getattr(args, "no_elem_fact", False),
    )


def generate(model, name: str, out_dir: Path, opts: dict, save_spec: bool = True) -> Path:
    """Write ``out_dir/{model.rs, kernel.rs, weights.bin, spec.npz}`` for ``model``."""
    from . import rustgen, spec as specmod
    from .extract import extract

    spec = extract(model, name=name)
    target = rustgen.generate(spec, out_dir, **opts)
    if save_spec:
        specmod.save_spec(spec, target / "spec.npz")
    return target


def load(path: Path):
    from .torchref import load_model

    return load_model(path)


def test_models(models_dir: Path) -> list[tuple[str, Path]]:
    """The randomly initialised test models (created on first use)."""
    from .testmodels import RANDOM_MODELS, ensure_random_model

    return [(name, ensure_random_model(name, models_dir)) for name in RANDOM_MODELS]
