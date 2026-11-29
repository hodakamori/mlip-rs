"""Command line: ``python -m mlip_codegen <command>`` (or ``mlip-codegen``).

    generate MODEL --name NAME [--family auto|mace] [--out generated/]
        trained model -> generated/<family>/<NAME>/
    test-models [--family mace] [--foundation] [--out generated/]
        every test model of the family (and the downloaded foundation models)

Family-specific generator options (e.g. MACE's ``--no-unroll``) are listed
by ``generate --help``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import FAMILIES, family

ROOT = Path(__file__).resolve().parents[2]


def _detect(model) -> str:
    for name in FAMILIES:
        if family(name).detect(model):
            return name
    sys.exit(f"no model family recognises {type(model).__module__}.{type(model).__name__}; known: {FAMILIES}")


def _generate(fam: str, path: Path, name: str, out: Path, args) -> Path:
    mod = family(fam)
    model = mod.load(path)
    target = mod.generate(model, name, out / fam / name, mod.options(args))
    print(f"{fam}/{name}: {target}")
    return target


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mlip-codegen")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="generate the Rust module of one trained model")
    g.add_argument("model", type=Path)
    g.add_argument("--name", required=True)
    g.add_argument("--family", default="auto", choices=("auto", *FAMILIES))
    g.add_argument("--out", type=Path, default=ROOT / "generated")
    t = sub.add_parser("test-models", help="generate every test model of a family")
    t.add_argument("--family", default="mace", choices=FAMILIES)
    t.add_argument("--out", type=Path, default=ROOT / "generated")
    t.add_argument("--foundation", action="store_true", help="also the downloaded foundation models")
    t.add_argument("--models-dir", type=Path, default=ROOT / "models")
    for p in (g, t):
        for name in FAMILIES:
            family(name).add_arguments(p)
    args = ap.parse_args(argv)

    if args.cmd == "generate":
        fam = args.family
        if fam == "auto":
            import torch

            fam = _detect(torch.load(args.model, map_location="cpu", weights_only=False))
        _generate(fam, args.model, args.name, args.out, args)
    elif args.cmd == "test-models":
        mod = family(args.family)
        for name, path in mod.test_models(args.models_dir):
            _generate(args.family, path, name, args.out, args)
        if args.foundation:
            for name in mod.FOUNDATION_MODELS:
                path = args.models_dir / f"{name}.model"
                if not path.exists():
                    sys.exit(f"{path} missing: run scripts/fetch_models.sh")
                _generate(args.family, path, name, args.out, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
