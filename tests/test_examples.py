"""Every script in examples/ (shown in the README) runs without errors or
deprecation warnings, so the README cannot drift from the code."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
mlip_rs = pytest.importorskip("mlip_rs")
pytest.importorskip("ase")


@pytest.mark.parametrize("script", EXAMPLES, ids=[p.name for p in EXAMPLES])
def test_example_runs(script):
    if "mace-mp-0-small" not in mlip_rs.available_models():
        pytest.skip("the examples use mace-mp-0-small, which is not compiled in")
    res = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-W", "error::FutureWarning", str(script)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=600,
        check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    assert res.stdout.strip(), "the example printed nothing"
