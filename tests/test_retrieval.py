import pytest

from app.retrieval import reciprocal_rank_fusion, tokenize
from app.tools.regulations import expand_query


def test_rrf_rewards_documents_ranked_by_both_retrievers() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "d", "a"]], k=60)
    ids = [doc for doc, _ in fused]
    assert ids[0] == "a"  # rank 1 + rank 3
    assert ids[1] == "c"  # rank 3 + rank 1 (ties broken by insertion order)
    assert set(ids) == {"a", "b", "c", "d"}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 63)


def test_rrf_single_list_keeps_order() -> None:
    assert [d for d, _ in reciprocal_rank_fusion([["x", "y", "z"]])] == ["x", "y", "z"]


def test_tokenize_keeps_decimals_and_formulas() -> None:
    assert tokenize("CH4 above 1.25% in Reg. 153(2)(c)") == ["ch4", "above", "1.25", "in", "reg", "153", "2", "c"]


def test_expand_query_adds_regulation_wording() -> None:
    q = expand_query("What if CH4 crosses 1.25%?")
    assert "inflammable gas" in q and "one and a quarter" in q
    assert expand_query("ventilation fan stoppage") == "ventilation fan stoppage"
