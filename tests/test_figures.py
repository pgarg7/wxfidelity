"""The figure registry (drawing every figure is checked against the paper's figure code by the parity tools)."""
import pytest

pytest.importorskip("matplotlib")


def test_registry_and_entry_points():
    from wxfidelity.figures import paper
    assert len(paper.ALL) == 31 and len(set(paper.ALL)) == 31          # 28 of the first revision, the theory tests, ensemble means, records
    assert "supp_s20_theory_tests" in paper.ALL
    assert all(callable(getattr(paper, n)) for n in paper.ALL)
    assert callable(paper.configure) and callable(paper.setup) and callable(paper.draw)
    with pytest.raises(ValueError, match="unknown figure"):
        from wxfidelity.config import config_from_dict
        paper.draw(config_from_dict({}), ["no_such_figure"])


def test_paper_colours_match_registry():
    from wxfidelity.figures import paper
    from wxfidelity.registry import PAPER
    assert {m: paper.S.MODEL_STYLE[m]["color"] for m in PAPER.forecasts} == {m.name: m.color for m in PAPER.models}


def test_source_data_list_names_every_figure():
    """docs/DATA.md lists, for each table of the paper's deposited source data, the figure name and the table that
    `wxfidelity figures` writes. Every figure must be in the list, so a new figure cannot be left out of it."""
    import re
    from pathlib import Path
    from wxfidelity.figures import paper
    doc = Path(__file__).resolve().parents[1] / "docs" / "DATA.md"
    if not doc.exists():
        pytest.skip("installed without the documentation")
    text = doc.read_text(); section = text[text.index("## Source data of the paper's figures"):]
    assert "https://doi.org/10.5281/zenodo." in section
    rows = re.findall(r"^\| `(Figure_\d+|Supplementary_Figure_S\d+[ab]?)` \| `(\w+)` \| `((?:main_fig|supp_)\w+\.csv)` \|$", section, flags=re.M)
    assert len(rows) == 32 and len({r[0] for r in rows}) == 32 and len({r[2] for r in rows}) == 32
    assert {name for _, name, _ in rows} == set(paper.ALL)

