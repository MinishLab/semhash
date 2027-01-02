import numpy as np
import pytest

from semhash import SemHash, Strategy
from semhash.datamodels import FilterResult
from semhash.utils import Encoder


def test_representative_selection_rejects_negative_bounds(model: Encoder) -> None:
    """Negative selection_size or candidate_limit must raise ValueError instead of slicing from the end."""
    semhash = SemHash.from_records(["apple", "banana", "cherry", "date"], model=model)

    with pytest.raises(ValueError, match="selection_size must be non-negative"):
        semhash.self_find_representative(selection_size=-1)

    with pytest.raises(ValueError, match="candidate_limit must be non-negative or 'auto'"):
        semhash.self_find_representative(selection_size=2, candidate_limit=-1)

    with pytest.raises(ValueError, match="selection_size must be non-negative"):
        semhash.find_representative(["apple", "banana", "date"], selection_size=-1)

    with pytest.raises(ValueError, match="candidate_limit must be non-negative or 'auto'"):
        semhash.find_representative(["apple", "banana", "date"], selection_size=1, candidate_limit=-1)

    ranking = FilterResult(selected=["a", "b"], filtered=[], scores_selected=[1.0, 0.5], scores_filtered=[])
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="selection_size must be non-negative"):
        semhash._diversify(ranking, embeddings, candidate_limit=2, selection_size=-1, diversity=0.5)
    with pytest.raises(ValueError, match="candidate_limit must be non-negative"):
        semhash._diversify(ranking, embeddings, candidate_limit=-1, selection_size=1, diversity=0.5)


@pytest.mark.parametrize("strategy", ["MMR", "MSD", "DPP", "COVER", "SSD", "Mmr"])
def test_representative_selection_accepts_case_insensitive_strategy_names(model: Encoder, strategy: str) -> None:
    """Uppercase and mixed-case strategy strings documented in docstrings must match their enum equivalents."""
    semhash = SemHash.from_records(["apple", "banana", "cherry", "date"], model=model)
    expected = semhash.self_find_representative(selection_size=2, strategy=Strategy(strategy.lower()))
    actual = semhash.self_find_representative(selection_size=2, strategy=strategy)
    assert actual == expected

    cross_expected = semhash.find_representative(
        ["apple", "cherry", "date"], selection_size=2, strategy=Strategy(strategy.lower())
    )
    cross_actual = semhash.find_representative(["apple", "cherry", "date"], selection_size=2, strategy=strategy)
    assert cross_actual == cross_expected


def test_representative_selection_rejects_unknown_strategy(model: Encoder) -> None:
    """Unknown strategy names still raise ValueError."""
    semhash = SemHash.from_records(["apple", "banana", "cherry"], model=model)
    with pytest.raises(ValueError, match="Unknown strategy"):
        semhash.self_find_representative(selection_size=1, strategy="unknown")
