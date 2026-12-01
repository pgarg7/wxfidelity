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
