"""Rank 0's start-up must not load NumPy or numba before `init_mpi` sets the thread counts."""

import subprocess
import sys
from pathlib import Path

RUN_FILE = Path(__file__).parent.parent / "params" / "PlanckHFI" / "param_PlanckHFI.yml"

# What rank 0 does in `cli.py` before `init_mpi`, run in a fresh Python: the test process itself
# has loaded NumPy long ago.
SCRIPT = f"""
import sys
import commander4.cli
from commander4.parameters.bands import check_run
from commander4.parameters.document import dump_resolved
from commander4.parameters.parse import load_params
from commander4.parameters.resolve import as_bunch_recursive, resolve_params
params = resolve_params(load_params({str(RUN_FILE)!r}))
check_run(as_bunch_recursive(params))
dump_resolved(params)
print([module for module in ("numpy", "numba") if module in sys.modules])
"""


def test_reading_the_parameters_loads_neither_numpy_nor_numba() -> None:
    """OpenBLAS, MKL and numba read their thread counts once, when they are loaded."""
    result = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
