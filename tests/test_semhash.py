from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from PIL import Image

from semhash import SemHash
from semhash.datamodels import FilterResult
from semhash.utils import Encoder


def test_single_dataset_deduplication(model: Encoder) -> None:
    """Test single dataset deduplication."""
    # No duplicates
    texts = [
        "It's dangerous to go alone!",
        "The master sword can seal the darkness.",
        "Ganondorf has invaded Hyrule!",
    ]
    semhash = SemHash.from_records(records=texts, model=model)
    deduplicated_texts = semhash.self_deduplicate().selected

    assert deduplicated_texts == texts

    # With duplicates
    texts = [
        "It's dangerous to go alone!",
        "It's dangerous to go alone!",  # Exact duplicate
        "It's not safe to go alone!",  # Semantically similar
    ]
    semhash = SemHash.from_records(records=texts, model=model)
    deduplicated_texts = semhash.self_deduplicate(0.7).selected
    assert deduplicated_texts == ["It's dangerous to go alone!"]


def test_multi_dataset_deduplication(model: Encoder) -> None:
    """Test deduplication across two datasets."""
    # No duplicates
    texts1 = [
        "It's dangerous to go alone!",
        "It's a secret to everybody.",
        "Ganondorf has invaded Hyrule!",
    ]
    texts2 = [
        "Link is the hero of time.",
        "Zelda is the princess of Hyrule.",
        "Ganon is the king of thieves.",
    ]
    semhash = SemHash.from_records(texts1, columns=None, model=model)
    deduplicated_texts = semhash.deduplicate(texts2).selected
    assert deduplicated_texts == texts2

    # With duplicates
    texts2 = [
        "It's dangerous to go alone!",  # Exact duplicate
        "It's risky to go alone!",  # Semantically similar
        "Ganondorf has attacked Hyrule!",  # Semantically similar
    ]
    deduplicated_texts = semhash.deduplicate(texts2, threshold=0.7).selected
    assert deduplicated_texts == []


def test_single_dataset_deduplication_multicolumn(model: Encoder) -> None:
    """Test single dataset deduplication with multi-column records."""
    records = [
        {"question": "What is the hero's name?", "context": "The hero is Link", "answer": "Link"},
        {"question": "What is the hero's name?", "context": "The hero is Link", "answer": "Link"},  # Exact duplicate
        {
            "question": "Who is the protagonist?",
            "context": "In this story, Link is the hero",
            "answer": "Link",
        },  # Semantically similar
        {"question": "Who is the princess?", "context": "The princess is Zelda", "answer": "Zelda"},
    ]
    semhash = SemHash.from_records(
        records,
        columns=["question", "context", "answer"],
        model=model,
    )
    deduplicated = semhash.self_deduplicate(threshold=0.7)

    assert deduplicated.selected == [
        {"question": "What is the hero's name?", "context": "The hero is Link", "answer": "Link"},
        {"question": "Who is the princess?", "context": "The princess is Zelda", "answer": "Zelda"},
    ]


def test_multi_dataset_deduplication_multicolumn(model: Encoder) -> None:
    """Test multi dataset deduplication with multi-column records."""
    train_records = [
        {"question": "What is the hero's name?", "context": "The hero is Link", "answer": "Link"},
        {"question": "Who is the princess?", "context": "The princess is Zelda", "answer": "Zelda"},
    ]
    test_records = [
        {"question": "What is the hero's name?", "context": "The hero is Link", "answer": "Link"},  # Exact duplicate
        {
            "question": "Who is the princess?",
            "context": "Zelda is the princess",
            "answer": "Zelda",
        },  # Semantically similar
        {"question": "What is the villain's name?", "context": "The villain is Ganon", "answer": "Ganon"},
    ]
    semhash = SemHash.from_records(
        train_records,
        columns=["question", "context", "answer"],
        model=model,
    )
    deduplicated = semhash.deduplicate(test_records).selected
    assert deduplicated == [
        {"question": "What is the villain's name?", "context": "The villain is Ganon", "answer": "Ganon"}
    ]


def test_from_records_without_columns(model: Encoder) -> None:
    """Test fitting without specifying columns."""
    records = [
        {"question": "What is the hero's name?", "context": "The hero is Link", "answer": "Link"},
        {"question": "Who is the princess?", "context": "The princess is Zelda", "answer": "Zelda"},
    ]
    with pytest.raises(ValueError):
        SemHash.from_records(records, columns=None, model=model)


def test_deduplicate_with_only_exact_duplicates(model: Encoder) -> None:
    """Test deduplicating with only exact duplicates."""
    texts1 = [
        "It's dangerous to go alone!",
        "It's dangerous to go alone!",
        "It's dangerous to go alone!",
    ]
    texts2 = [
        "It's dangerous to go alone!",
        "It's dangerous to go alone!",
        "It's dangerous to go alone!",
    ]
    semhash = SemHash.from_records(texts1, model=model)
    deduplicated = semhash.self_deduplicate()
    deduplicated.rethreshold(0.99)
    assert deduplicated.selected == ["It's dangerous to go alone!"]
    # Each copy lists only the kept record, so the output grows linearly with the number of copies.
    assert [(d.exact, d.duplicate_of, d.score) for d in deduplicated.filtered] == [(True, texts1[0], 1.0)] * 2

    deduplicated = semhash.deduplicate(texts2)
    deduplicated.rethreshold(0.99)
    assert deduplicated.selected == []
    # Records are mapped back to strings, also when every record is an exact duplicate.
    assert [d.record for d in deduplicated.filtered] == texts2
    assert [(d.exact, d.duplicate_of, d.score) for d in deduplicated.filtered] == [(True, texts2[0], 1.0)] * 3


def test_rethreshold_keeps_exact_duplicate_group(model: Encoder) -> None:
    """A near-duplicate with exact copies is not listed as a duplicate of its own copies, so rethresholding keeps it."""
    records = [
        {"text": "It's dangerous to go alone!", "id": 1},
        {"text": "It's dangerous to go alone! Take this.", "id": 2},
        {"text": "It's dangerous to go alone! Take this.", "id": 3},
    ]
    deduplicated = SemHash.from_records(records, columns=["text"], model=model).self_deduplicate(threshold=0.5)
    deduplicated.rethreshold(0.99)
    assert [record["id"] for record in deduplicated.selected] == [1, 2]


def test_self_find_representative(model: Encoder, train_texts: list[str]) -> None:
    """Test the self_find_representative method."""
    semhash = SemHash.from_records(records=train_texts, model=model)

    # Test with explicit candidate_limit
    result = semhash.self_find_representative(candidate_limit=5, selection_size=3, diversity=0.5)
    assert len(result.selected) == 3, "Expected 3 representatives"
    selected = set(result.selected)
    assert selected == {"blueberry", "pineapple", "grape"}

    # Test with auto candidate_limit (default)
    result_auto = semhash.self_find_representative(selection_size=3, diversity=0.5)
    assert len(result_auto.selected) == 3


def test_find_representative(model: Encoder, train_texts: list[str], test_texts: list[str]) -> None:
    """Test the find_representative method."""
    semhash = SemHash.from_records(records=train_texts, model=model)

    # Test with explicit candidate_limit
    result = semhash.find_representative(records=test_texts, candidate_limit=5, selection_size=3, diversity=0.5)
    assert len(result.selected) == 3, "Expected 3 representatives"
    selected = set(result.selected)
    assert selected == {"grapefruit", "banana", "apple"}

    # Test with auto candidate_limit (default)
    result_auto = semhash.find_representative(records=test_texts, selection_size=3, diversity=0.5)
    assert len(result_auto.selected) == 3


def test_self_find_representative_returns_all_records(model: Encoder, train_texts: list[str]) -> None:
    """Records outside the candidate pool and exact copies are returned as filtered."""
    records = train_texts * 2
    semhash = SemHash.from_records(records=records, model=model)

    result = semhash.self_find_representative(candidate_limit=5, selection_size=3)

    assert len(result.selected) == 3
    assert sorted(result.selected + result.filtered) == sorted(records)
    assert len(result.scores_filtered) == len(result.filtered)
    assert result.scores_filtered == sorted(result.scores_filtered, reverse=True)


def test_find_representative_returns_all_records(model: Encoder, train_texts: list[str], test_texts: list[str]) -> None:
    """Records outside the candidate pool are returned as filtered."""
    semhash = SemHash.from_records(records=train_texts, model=model)

    result = semhash.find_representative(records=test_texts, candidate_limit=5, selection_size=3)

    assert len(result.selected) == 3
    assert sorted(result.selected + result.filtered) == sorted(test_texts)
    assert len(result.scores_filtered) == len(result.filtered)
    assert result.scores_filtered == sorted(result.scores_filtered, reverse=True)


def test_filter_outliers(model: Encoder, train_texts: list[str], test_texts: list[str]) -> None:
    """Test the filter_outliers method."""
    semhash = SemHash.from_records(records=train_texts, model=model)
    result = semhash.filter_outliers(records=test_texts, outlier_percentage=0.2)
    assert len(result.filtered) == 2, "Expected 2 outliers"
    assert len(result.selected) == len(test_texts) - 2
    filtered = set(result.filtered)
    assert filtered == {"motorcycle", "plane"}, "Expected outliers to be motorcycle and plane"

    # Test FilterResult ratio properties
    assert result.filter_ratio == len(result.filtered) / len(test_texts)
    assert result.selected_ratio == len(result.selected) / len(test_texts)
    assert result.filter_ratio + result.selected_ratio == 1.0

    # Test with outlier_percentage=0.0 (should return no outliers)
    result_zero = semhash.filter_outliers(records=test_texts, outlier_percentage=0.0)
    assert result_zero.filtered == []
    assert len(result_zero.selected) == len(test_texts)
    assert result_zero.filter_ratio == 0.0
    assert result_zero.selected_ratio == 1.0

    # Invalid outlier_percentage raises ValueError
    with pytest.raises(ValueError, match="outlier_percentage must be between 0 and 1"):
        semhash.filter_outliers(records=test_texts, outlier_percentage=-0.1)
    with pytest.raises(ValueError, match="outlier_percentage must be between 0 and 1"):
        semhash.filter_outliers(records=test_texts, outlier_percentage=1.5)


def test_self_filter_outliers(model: Encoder, train_texts: list[str]) -> None:
    """Test the self_filter_outliers method."""
    semhash = SemHash.from_records(records=train_texts, model=model)
    result = semhash.self_filter_outliers(outlier_percentage=0.1)
    assert len(result.filtered) == 2, "Expected 2 outliers"
    assert len(result.selected) == len(train_texts) - 2
    filtered = set(result.filtered)
    assert filtered == {"car", "bicycle"}, "Expected outliers to be car and bicycle"

    # Test with outlier_percentage=0.0 (should return no outliers)
    result_zero = semhash.self_filter_outliers(outlier_percentage=0.0)
    assert result_zero.filtered == []
    assert len(result_zero.selected) == len(train_texts)

    # Invalid outlier_percentage raises ValueError
    with pytest.raises(ValueError, match="outlier_percentage must be between 0 and 1"):
        semhash.self_filter_outliers(outlier_percentage=-0.1)
    with pytest.raises(ValueError, match="outlier_percentage must be between 0 and 1"):
        semhash.self_filter_outliers(outlier_percentage=1.5)


def test__diversify() -> None:
    """Test the _diversify method."""
    semhash_instance = SemHash(index=None, model=None, columns=["text"], was_string=True)
    # Prepare a fake ranking with three records
    records = ["a", "b", "c"]
    scores = [3.0, 2.0, 1.0]
    ranking = FilterResult(selected=records, filtered=[], scores_selected=scores, scores_filtered=[])
    # Dummy embeddings for the records, in ranked order
    embeddings = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])

    # Test diversity=0.0: pure relevance, should pick top 2 by score
    result_rel = semhash_instance._diversify(ranking, embeddings, candidate_limit=3, selection_size=2, diversity=0.0)
    assert result_rel.selected == ["a", "b"]

    # Test diversity=1.0: pure diversity, should first pick 'a', then pick most dissimilar: 'c'
    result_div = semhash_instance._diversify(ranking, embeddings, candidate_limit=3, selection_size=2, diversity=1.0)
    assert result_div.selected == ["a", "c"]

    # Test empty candidates (candidate_limit=0)
    result_empty = semhash_instance._diversify(ranking, embeddings, candidate_limit=0, selection_size=2, diversity=0.5)
    assert result_empty.selected == []
    assert result_empty.filtered == records
    assert result_empty.scores_selected == []
    assert result_empty.scores_filtered == scores


def test_from_embeddings(model: Encoder, train_texts: list[str]) -> None:
    """Test from_embeddings constructor with validation and comparison to from_records."""
    # Validation: empty records
    with pytest.raises(ValueError, match="records must not be empty"):
        SemHash.from_embeddings(embeddings=np.array([[]]), records=[], model=model)

    # Validation: non-2D embeddings
    with pytest.raises(ValueError, match="must be a 2D array"):
        SemHash.from_embeddings(embeddings=np.array([1, 2, 3]), records=["a", "b", "c"], model=model)

    # Validation: mismatched shapes
    with pytest.raises(ValueError, match="Number of embeddings"):
        wrong_embeddings = model.encode(["apple", "banana"])
        SemHash.from_embeddings(embeddings=wrong_embeddings, records=train_texts, model=model)

    # Test that from_embeddings behaves same as from_records
    semhash_from_records = SemHash.from_records(records=train_texts, model=model)
    embeddings = model.encode(train_texts)
    semhash_from_embeddings = SemHash.from_embeddings(embeddings=embeddings, records=train_texts, model=model)

    result1 = semhash_from_records.self_deduplicate(threshold=0.95)
    result2 = semhash_from_embeddings.self_deduplicate(threshold=0.95)
    assert len(result1.selected) == len(result2.selected)

    # Test that from_embeddings keeps first-occurrence embeddings and drops duplicates
    records = ["apple", "banana", "apple", "cherry"]
    embeddings = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    semhash = SemHash.from_embeddings(embeddings=embeddings, records=records, model=model)
    assert semhash.index.vectors.shape == (3, 1)
    assert semhash.index.vectors.tolist() == [[0.0], [1.0], [3.0]]


def test_empty_columns_raise(model: Encoder) -> None:
    """Test that empty columns are rejected for dictionary records."""
    records = [{"text": "apple"}, {"text": "banana"}]
    with pytest.raises(ValueError, match="Columns must be specified"):
        SemHash.from_records(records, columns=[], model=model)
    with pytest.raises(ValueError, match="Columns must be specified"):
        SemHash.from_embeddings(np.eye(2, dtype=np.float32), records, model=model, columns=[])


def test_array_columns(model: Encoder) -> None:
    """Test that column names can be passed as an array."""
    records = [{"question": "apple", "answer": "fruit"}, {"question": "car", "answer": "vehicle"}]
    columns = np.array(["question", "answer"])
    embeddings = np.eye(2, dtype=np.float32)

    for semhash in (
        SemHash.from_records(records, columns=columns, model=model),
        SemHash.from_embeddings(embeddings, records, model=model, columns=columns),
    ):
        assert semhash.self_deduplicate().selected == records


def test_from_records_edge_cases(model: Encoder) -> None:
    """Test from_records edge cases: coercion, order preservation, None rejection."""
    # Coerces non-string dict values to strings
    records = [{"id": 1}, {"id": 2}, {"id": 1}]  # Integers, with duplicate
    semhash = SemHash.from_records(records, columns=["id"], model=model)
    assert semhash.index.vectors.shape[0] == 2  # Deduplicated
    assert 2 in [len(bucket) for bucket in semhash.index.items]  # id=1 bucket has 2

    # Preserves first-occurrence order (deterministic)
    texts = ["zebra", "apple", "zebra", "banana", "apple", "cherry"]
    semhash = SemHash.from_records(texts, model=model)
    firsts = [bucket[0]["text"] for bucket in semhash.index.items]
    assert firsts == ["zebra", "apple", "banana", "cherry"]

    # Rejects None values in dict records
    with pytest.raises(ValueError, match="has None value"):
        SemHash.from_records([{"text": "apple"}, {"text": None}], columns=["text"], model=model)
    with pytest.raises(ValueError, match="Missing column 'text'"):
        SemHash.from_records([{"text": "apple"}, {"other": "b"}], columns=["text"], model=model)


def test_preserve_non_embedding_fields(model: Encoder) -> None:
    """Test that fields not specified in columns are preserved in results."""
    records = [
        {"id": 0, "text": "triforce", "metadata": "game1"},
        {"id": 1, "text": "master sword", "metadata": "game2"},
        {"id": 2, "text": "hylian shield", "metadata": "game3"},
    ]
    semhash = SemHash.from_records(records, columns=["text"], model=model)

    # Test self_deduplicate preserves non-embedding fields
    result = semhash.self_deduplicate(threshold=0.9)
    assert len(result.selected) == 3, "All records should be unique"

    # All results should have id and metadata fields preserved
    for record in result.selected:
        assert "id" in record, "id field should be preserved"
        assert "text" in record, "text field should be preserved"
        assert "metadata" in record, "metadata field should be preserved"

    # Check specific values are correct
    ids = {r["id"] for r in result.selected}
    assert ids == {0, 1, 2}, "All id values should be preserved"

    metadatas = {r["metadata"] for r in result.selected}
    assert metadatas == {"game1", "game2", "game3"}, "All metadata values should be preserved"

    # Test that cross-dataset deduplication also preserves fields
    new_records = [{"id": 10, "text": "triforce", "metadata": "duplicate"}]
    dup_result = semhash.deduplicate(new_records, threshold=0.9)

    assert len(dup_result.filtered) == 1, "Should detect duplicate"
    assert "id" in dup_result.filtered[0].record, "id should be preserved in filtered records"
    assert dup_result.filtered[0].record["id"] == 10, "Correct id value"


def test_deduplicate_edge_cases(model: Encoder) -> None:
    """Test deduplicate() edge cases: coercion, None rejection, empty records, type mismatches."""
    semhash = SemHash.from_records(["1", "2", "3"], model=model)

    # Coerces non-string dict values
    result = semhash.deduplicate([{"text": 1}, {"text": 4}], threshold=0.95)
    assert len(result.filtered) + len(result.selected) == 2

    # Rejects None values
    with pytest.raises(ValueError, match="has None value"):
        semhash.deduplicate([{"text": "cherry"}, {"text": None}], threshold=0.95)
    with pytest.raises(ValueError, match="Missing column 'text'"):
        semhash.deduplicate([{"other": "cherry"}], threshold=0.95)

    # Rejects empty records
    with pytest.raises(ValueError, match="records must not be empty"):
        semhash.deduplicate([], threshold=0.95)

    # Type mismatch: strings passed to dict-based index
    semhash_dict = SemHash.from_records([{"col": "a"}, {"col": "b"}], columns=["col"], model=model)
    with pytest.raises(ValueError, match="Records were not originally strings"):
        semhash_dict.deduplicate(["x", "y"], threshold=0.95)

    # Type mismatch: mixed strings
    with pytest.raises(ValueError, match="Records must be all strings"):
        semhash.deduplicate(["a", {"text": "b"}], threshold=0.95)

    # Type mismatch: mixed dicts
    with pytest.raises(ValueError, match="Records must be all dictionaries"):
        semhash_dict.deduplicate([{"col": "a"}, "b"], threshold=0.95)


def test_representatives_reuse_embeddings(model: Encoder, train_texts: list[str], test_texts: list[str]) -> None:
    """Representative selection reuses the ranking embeddings instead of encoding candidates again."""

    class CountingEncoder:
        calls = 0

        def encode(self, inputs: Sequence[Any], **kwargs: Any) -> np.ndarray:
            CountingEncoder.calls += 1
            return model.encode(inputs, **kwargs)

    semhash = SemHash.from_records(train_texts, model=CountingEncoder())
    CountingEncoder.calls = 0
    semhash.self_find_representative(selection_size=3)
    assert CountingEncoder.calls == 0
    semhash.find_representative(test_texts, selection_size=3)
    assert CountingEncoder.calls == 1


def test_self_filter_outliers_keeps_exact_copies(model: Encoder, train_texts: list[str]) -> None:
    """Exact copies are ranked with their group, so every fitted record is returned."""
    records = train_texts + ["car", "car"]
    result = SemHash.from_records(records, model=model).self_filter_outliers(outlier_percentage=0.2)
    assert sorted(result.selected + result.filtered) == sorted(records)
    assert result.filtered.count("car") == 3


def test_records_are_returned_unchanged(model: Encoder) -> None:
    """Records come back exactly as passed in, including tabs and non-string column values."""
    texts = ["a\tb", "a\tb", "c"]
    semhash = SemHash.from_records(texts, model=model)
    result = semhash.self_deduplicate()
    assert sorted(result.selected + [d.record for d in result.filtered]) == sorted(texts)
    assert semhash.deduplicate(["x\ty"]).selected == ["x\ty"]

    records = [{"id": 1, "text": "hello"}, {"id": 2, "text": "world"}]
    semhash = SemHash.from_records(records, columns=["id", "text"], model=model)
    result = semhash.self_deduplicate(threshold=0.99)
    assert result.selected == records
    assert all(type(record["id"]) is int for record in result.selected)
    outliers = semhash.self_filter_outliers(outlier_percentage=0.5)
    assert sorted(outliers.selected + outliers.filtered, key=lambda r: r["id"]) == records


@pytest.fixture
def angular_model() -> Encoder:
    """Encode known angles so similarity thresholds do not depend on a trained model."""

    class AngularEncoder:
        def encode(self, inputs: Sequence[Any] | Any, **kwargs: Any) -> np.ndarray:
            angles = np.deg2rad([{"A": 0, "B": 40, "C": 50}[text] for text in inputs])
            return np.column_stack((np.cos(angles), np.sin(angles))).astype(np.float32)

    return AngularEncoder()


def test_deduplicate_preserves_dict_queries_against_string_index(angular_model: Encoder) -> None:
    """Keep query metadata and the original string references across match types."""
    semhash = SemHash.from_records(["A"], model=angular_model, ann_backend="basic")
    exact, near, distinct = records = [{"id": i, "text": text} for i, text in enumerate("ABC")]

    result = semhash.deduplicate(records, threshold=0.7)

    assert result.selected == [distinct]
    assert [(duplicate.record, duplicate.duplicate_of, duplicate.exact) for duplicate in result.filtered] == [
        (exact, "A", True),
        (near, "A", False),
    ]
    result.rethreshold(0.8)
    assert result.selected == [distinct, near]


def test_cross_dataset_filters_preserve_dict_queries_against_string_index(angular_model: Encoder) -> None:
    """Keep dictionary records in both groups returned by each cross-dataset filter."""
    semhash = SemHash.from_records(["A"], model=angular_model, ann_backend="basic")
    records = [{"id": i, "text": text} for i, text in enumerate("ABC")]

    outliers = semhash.filter_outliers(records, outlier_percentage=0.25)
    representatives = semhash.find_representative(records, selection_size=1)

    assert outliers.selected == records[:2]
    assert outliers.filtered == records[2:]
    assert representatives.selected == records[:1]
    assert representatives.filtered == records[1:]


@pytest.mark.parametrize("backend", ["basic", "usearch"])
def test_cross_dataset_reports_one_canonical(angular_model: Encoder, backend: str) -> None:
    """Report the best reference record, not every near match or exact copy."""
    records = [{"id": i, "text": text} for i, text in enumerate("ABB")]
    semhash = SemHash.from_records(records, columns=["text"], model=angular_model, ann_backend=backend)
    query = {"id": 3, "text": "C"}
    result = semhash.deduplicate([query], threshold=0.6)
    assert result.selected == []
    assert result.filtered[0].duplicate_of == records[1]
    result.rethreshold(0.995)
    assert result.selected == [query]


@pytest.mark.parametrize(
    "texts,threshold,selected,targets",
    [("ABBC", 0.6, [0], [0, 0, 0]), ("ABC", 0.7, [0, 2], [0]), ("ACB", 0.75, [0, 1], [1])],
)
def test_self_deduplication_uses_direct_canonicals(
    angular_model: Encoder, texts: str, threshold: float, selected: list[int], targets: list[int]
) -> None:
    """Every filtered record points to one selected record it directly matches, also after rethresholding."""
    records = [{"id": i, "text": text, "metadata": [i]} for i, text in enumerate(texts)]
    semhash = SemHash.from_records(records, model=angular_model, columns=["text"], ann_backend="basic")
    result = semhash.self_deduplicate(threshold)
    assert [r["id"] for r in result.selected] == selected
    assert [d.duplicate_of["id"] for d in result.filtered] == targets
    reconstructed = [r for g in result.selected_with_duplicates for r in [g.record] + [d for d, _ in g.duplicates]]
    assert sorted(reconstructed, key=lambda r: r["id"]) == records
    for duplicate in result.filtered:
        canonical = duplicate.duplicate_of
        vectors = angular_model.encode([duplicate.record["text"], canonical["text"]])
        assert canonical in result.selected
        assert duplicate.score == pytest.approx(float(vectors[0] @ vectors[1]), abs=1e-6)
        assert duplicate.exact is (duplicate.record["text"] == canonical["text"])
    for cutoff in (0.95, 0.99):
        result.rethreshold(cutoff)
        assert result == semhash.self_deduplicate(cutoff)


def test_dense_cluster_beyond_neighbor_limit(angular_model: Encoder) -> None:
    """A near-duplicate cluster larger than the ANN neighbor limit keeps a single record, next to a zero vector."""
    rng = np.random.default_rng(0)
    cluster = rng.normal(size=16) + rng.normal(scale=0.05, size=(2000, 16))
    embeddings = np.vstack([np.zeros(16), cluster])
    semhash = SemHash.from_embeddings(embeddings, [str(i) for i in range(2001)], model=angular_model)
    result = semhash.self_deduplicate(0.9)
    assert result.selected == ["0", "1"]
    result.rethreshold(0.95)
    assert result.selected == ["0", "1"]


@pytest.fixture
def case_insensitive_model() -> Encoder:
    """Encode letters to random vectors that are identical for the upper and lower case of a letter."""

    class CaseInsensitiveEncoder:
        def encode(self, inputs: Sequence[Any] | Any, **kwargs: Any) -> np.ndarray:
            vectors = np.random.default_rng(0).normal(size=(26, 4096)).astype(np.float32)
            return np.stack([vectors[ord(text.lower()) - ord("a")] for text in inputs])

    return CaseInsensitiveEncoder()


def test_identical_embeddings_at_maximum_threshold(case_insensitive_model: Encoder) -> None:
    """Test that distinct records with identical embeddings are duplicates at a threshold of 1.0."""
    lower = list("abcdefghijklmnopqrstuvwxyz")
    upper = [text.upper() for text in lower]

    semhash = SemHash.from_records(lower + upper, model=case_insensitive_model, ann_backend="basic")
    assert semhash.self_deduplicate(threshold=1.0).selected == lower
    result = semhash.self_deduplicate(threshold=0.9)
    result.rethreshold(1.0)
    assert result.selected == lower

    semhash = SemHash.from_records(lower, model=case_insensitive_model, ann_backend="basic")
    assert semhash.deduplicate(upper, threshold=1.0).selected == []
    result = semhash.deduplicate(upper, threshold=0.9)
    result.rethreshold(1.0)
    assert result.selected == []


@pytest.mark.parametrize("backend", ["basic", "usearch"])
def test_identical_embedding_of_single_record(case_insensitive_model: Encoder, backend: str) -> None:
    """Test that both backends match an identical embedding at a threshold of 1.0."""
    for text in "abcdefghijklmnopqrstuvwxyz":
        semhash = SemHash.from_records([text], model=case_insensitive_model, ann_backend=backend)
        assert semhash.deduplicate([text.upper()], threshold=1.0).selected == []


def test_zero_vectors_are_not_near_duplicates(model: Encoder) -> None:
    """Texts that embed to zero vectors are never near duplicates, in self and cross deduplication."""
    semhash = SemHash.from_records(["", " ", "hello world"], model=model)
    assert semhash.self_deduplicate().selected == ["", " ", "hello world"]
    assert semhash.deduplicate(["  ", "hello world"]).selected == ["  "]


@pytest.mark.parametrize("backend", ["basic", "usearch"])
def test_array_shapes_are_not_exact_duplicates(backend: str) -> None:
    """Different array shapes reach the encoder in both self and cross-dataset deduplication."""

    class RowEncoder:
        def encode(self, inputs: Sequence[Any], **kwargs: Any) -> np.ndarray:
            return np.asarray([[image[0].mean(), image[-1].mean()] for image in inputs], dtype=np.float32)

    pixels = np.array([255, 0, 255, 0], dtype=np.uint8)
    square = {"id": 0, "image": pixels.reshape(2, 2)}
    portrait = {"id": 1, "image": pixels.reshape(4, 1)}
    square_copy = {"id": 2, "image": square["image"].copy()}
    records = [square, portrait, square_copy]

    semhash = SemHash.from_records(records, columns=["image"], model=RowEncoder(), ann_backend=backend)
    result = semhash.self_deduplicate(threshold=0.9)
    assert [r["id"] for r in result.selected] == [0, 1]
    assert [(d.record["id"], d.duplicate_of["id"], d.exact) for d in result.filtered] == [(2, 0, True)]

    reference = SemHash.from_records([square], columns=["image"], model=RowEncoder(), ann_backend=backend)
    result = reference.deduplicate([portrait, square_copy], threshold=0.9)
    assert [r["id"] for r in result.selected] == [1]
    assert [(d.record["id"], d.duplicate_of["id"], d.exact) for d in result.filtered] == [(2, 0, True)]


def test_palette_swapped_images_are_not_exact_duplicates() -> None:
    """Images that differ only in palette are kept, while true copies are removed."""

    class MeanColorEncoder:
        def encode(self, inputs: Sequence[Any] | Any, /) -> np.ndarray:
            return np.stack([np.asarray(image.convert("RGB"), dtype=np.float32).mean(axis=(0, 1)) for image in inputs])

    red = Image.new("P", (2, 2))
    red.putpalette([255, 0, 0])
    blue = red.copy()
    blue.putpalette([0, 0, 255])
    records = [{"image": red}, {"image": blue}, {"image": red.copy()}]

    semhash = SemHash.from_records(records, columns=["image"], model=MeanColorEncoder())
    result = semhash.self_deduplicate(threshold=0.9)

    assert result.selected == records[:2]
    assert len(result.filtered) == 1
