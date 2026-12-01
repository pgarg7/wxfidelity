"""The six worked examples on the demo cohort (slow: about 2 GB and 20 minutes with a GPU).

Set WXFIDELITY_DEMO_DIR to a folder (made with ``wxfidelity demo make DIR`` if empty) and run ``pytest -m slow
tests/test_demo.py``. Each example asserts the answers the demo is built to give (Theorem 1 on data, Q of the added
model, P_hat ~ P, ...).
"""
import os
import runpy
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.torch]
DEMO = os.environ.get("WXFIDELITY_DEMO_DIR")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.skipif(not DEMO, reason="set WXFIDELITY_DEMO_DIR to run the examples on the demo cohort")
@pytest.mark.parametrize("script", ["01_demo_end_to_end.py", "02_evaluate_new_model.py", "03_report_card.py",
                                    "04_sfs_your_ensemble.py", "05_shorter_forecasts.py", "06_average_the_members.py"])
def test_example(script, monkeypatch):
    pytest.importorskip("torch"); pytest.importorskip("torch_harmonics"); pytest.importorskip("matplotlib")
    monkeypatch.setattr(sys, "argv", [script, DEMO])
    runpy.run_path(str(EXAMPLES / script), run_name="__main__")
