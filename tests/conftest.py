import os
import re
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_RUN = time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"


@pytest.fixture
def out_dir(request, tmp_path) -> Path:
    """Per-test output folder: $RMBG_TEST_OUT or <repo>/../dev_work/pp_test/runs/<run>/<test>, else tmp_path."""
    base = os.environ.get("RMBG_TEST_OUT")
    if not base:
        dev = ROOT.parent / "dev_work"
        base = str(dev / "pp_test" / "runs") if dev.is_dir() else None
    if not base:
        return tmp_path
    p = Path(base) / _RUN / re.sub(r"[^\w\-]+", "_", request.node.name)[:80]
    p.mkdir(parents=True, exist_ok=True)
    return p
