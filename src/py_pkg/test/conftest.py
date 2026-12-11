"""Skip-collection hook for Tier 3 (sim) and Tier 4 (hil) tests, plus the
``scripts/`` path hook shared by every tier.

Stricter than the pytest.ini marker filter: pytest applies markers AFTER
importing modules, so without this hook a default ``pytest test/`` would
still pay the launch_testing import cost (and crash if it's missing).

Opt in with ``pytest -m sim`` or by targeting the dir (``pytest test/sim/``).

The sys.path insert makes the host-side sweep modules under the repo's
``scripts/`` (``sampling.*``, ``analysis.*``, ``lhs_sample``, …) importable
from any test tier — the sampling-spec unit tests and the sim parity tests
both read them. Done once here, before any test module imports.
"""

import os
import sys
from pathlib import Path

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


def _opted_in_for(marker: str, target_dir: str) -> bool:
    argv = " ".join(sys.argv)
    if "-m" in sys.argv:
        try:
            idx = sys.argv.index("-m")
            expr = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else ""
            if marker in expr:
                return True
        except ValueError:
            pass
    if target_dir in argv:
        return True
    return False


_HERE = os.path.dirname(__file__)

collect_ignore = []
if not _opted_in_for("sim", "sim"):
    collect_ignore.append("sim")
if not _opted_in_for("hil", "hil"):
    collect_ignore.append("hil")


# Jazzy's launch_testing pytest plugin registers a ``tryfirst``
# ``pytest_ignore_collect`` that returns ``False`` (not ``None``) for every
# path. The hook is firstresult, so that ``False`` short-circuits pytest's
# own handler and ``collect_ignore`` above is silently never consulted:
# ``pytest test/`` would then import test/sim/ (and crash without the
# nautilus-dave sim packages). Conftest hooks register after entry-point
# plugins, so this ``tryfirst`` impl runs ahead of launch_testing's and
# re-applies the tier gate. Returning ``None`` defers everything else.
_IGNORED_DIRS = {Path(_HERE, name).resolve() for name in collect_ignore}


@pytest.hookimpl(tryfirst=True)
def pytest_ignore_collect(collection_path, config):
    if Path(collection_path).resolve() in _IGNORED_DIRS:
        return True
    return None
