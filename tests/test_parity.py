"""Rebuild every table from stored per-file records and compare with the stored tables (bit-identical expected).

Skipped unless WXFIDELITY_PARITY_DIR points at a stored results folder (run_a/, events_a/, events_b/, ensemble_a/,
consensus_a/, genesis_a/tracks/ plus the stored aggregate_a/, aggregate_b/, figures_a/ and genesis_a/ tables) and
WXFIDELITY_PARITY_REF at the reference folder holding ibtracs.csv. Takes about seven minutes.
"""
import os
from pathlib import Path

import pytest

pytestmark = [pytest.mark.parity, pytest.mark.slow]
STORED = os.environ.get("WXFIDELITY_PARITY_DIR")


@pytest.mark.skipif(not STORED, reason="set WXFIDELITY_PARITY_DIR (and WXFIDELITY_PARITY_REF) to run")
def test_tables_reproduce_stored_results(tmp_path):
    from wxfidelity.cli import main
    from wxfidelity.validation import compare_tree
    stored = Path(STORED)
    for d in ("run_a", "events_a", "events_b", "ensemble_a", "consensus_a"):
        (tmp_path / d).symlink_to(stored / d)
    (tmp_path / "genesis_a").mkdir(); (tmp_path / "genesis_a" / "tracks").symlink_to(stored / "genesis_a" / "tracks")
    cfg = tmp_path / "wxfidelity.toml"
    ref = os.environ.get("WXFIDELITY_PARITY_REF", stored)
    cfg.write_text(f'[paths]\nresults = "{tmp_path}"\nreference = "{ref}"\n')
    main(["--config", str(cfg), "tables"])
    names = [str(p.relative_to(stored)) for sub in ("aggregate_a", "aggregate_b", "figures_a", "genesis_a")
             for p in (stored / sub).rglob("*") if p.suffix in (".json", ".csv") and "tracks" not in p.parts]
    res = compare_tree(tmp_path, stored, names)
    assert names and all(r.identical_bytes for r in res), "\n".join(r.line() for r in res if not r.identical_bytes)
