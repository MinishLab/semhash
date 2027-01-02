import numpy as np
import pytest

from semhash import SemHash
from semhash.records import prepare_records
from semhash.utils import Encoder


@pytest.mark.parametrize("empty_columns", [[], ()])
def test_prepare_records_rejects_empty_columns(model: Encoder, empty_columns: tuple[str, ...] | list[str]) -> None:
    """Empty columns must raise ValueError instead of collapsing all records or failing inside NumPy."""
    records = [{"text": "apple"}, {"text": "banana"}]

    with pytest.raises(ValueError, match="columns must not be empty"):
        prepare_records(records, columns=empty_columns)

    with pytest.raises(ValueError, match="columns must not be empty"):
        SemHash.from_records(records, columns=empty_columns, model=model)

    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="columns must not be empty"):
        SemHash.from_embeddings(embeddings=embeddings, records=records, columns=empty_columns, model=model)


def test_prepare_records_rejects_non_string_non_dict_records() -> None:
    """Records that are neither strings nor dicts raise an accurate ValueError."""
    with pytest.raises(ValueError, match="All records must be strings or dicts"):
        prepare_records([123, 456], columns=None)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="All records must be strings or dicts"):
        prepare_records([123, {"text": "apple"}], columns=["text"])  # type: ignore[list-item]
