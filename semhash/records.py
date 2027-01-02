from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from frozendict import frozendict

from semhash.datamodels import DeduplicationResult, DuplicateRecord
from semhash.utils import Record, to_frozendict


def group_records_by_key(
    records: Sequence[dict[str, Any]],
    columns: Sequence[str],
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """
    Group records by exact match on columns, preserving first-occurrence order.

    :param records: Records to group.
    :param columns: Columns to use as grouping key.
    :return: Tuple of (deduplicated_records, items) where:
        - deduplicated_records: first record from each unique group
        - items: list of groups, each group is a list of exact duplicates
    """
    # Track buckets by key and preserve first-occurrence order
    buckets: dict[frozendict[str, Any], list[dict[str, Any]]] = {}
    order: list[frozendict[str, Any]] = []

    for record in records:
        key = to_frozendict(record, columns)
        bucket = buckets.get(key)
        if bucket is None:
            # First occurrence: create new bucket and track order
            buckets[key] = [record]
            order.append(key)
        else:
            # Duplicate: add to existing bucket
            bucket.append(record)

    # Reconstruct in first-occurrence order
    items = [buckets[k] for k in order]
    deduplicated_records = [bucket[0] for bucket in items]
    return deduplicated_records, items


def remove_exact_duplicates(
    records: Sequence[dict[str, Any]],
    columns: Sequence[str],
    reference_records: list[list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], list[dict[str, Any]]]]]:
    """
    Remove exact duplicates based on the hashable representation of each record.

    If reference_records is None, the function will only check for duplicates within the records list.

    :param records: A list of records to check for exact duplicates.
    :param columns: Columns to unpack.
    :param reference_records: A list of records to compare against. These are already unpacked
    :return: A list of deduplicated records and a list of duplicates.
    """
    deduplicated: list[dict[str, Any]] = []
    duplicates: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    column_set = set(columns)

    # Build seen set from reference_records (cross-dataset mode) or empty (single-dataset mode)
    seen: defaultdict[frozendict[str, Any], list[dict[str, Any]]] = defaultdict(list)
    if reference_records is not None:
        for record_set in reference_records:
            # Only the first record of each group is listed as the duplicate, like in self-deduplication.
            seen[to_frozendict(record_set[0], column_set)] = [record_set[0]]

    for record in records:
        frozen_record = to_frozendict(record, column_set)
        if duplicated_records := seen.get(frozen_record):
            duplicates.append((record, duplicated_records))
        else:
            deduplicated.append(record)
            # Single-dataset mode: track this record for future comparisons
            if reference_records is None:
                seen[frozen_record].append(record)

    return deduplicated, duplicates


def validate_columns(records: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    """
    Check that every record has a non-None value for each column.

    :param records: The records to check.
    :param columns: The columns that must be present.
    :raises ValueError: If a column is missing from a record.
    :raises ValueError: If a column has a None value in a record.
    """
    for record in records:
        for column in columns:
            if record.get(column) is None:
                if column not in record:
                    raise ValueError(f"Missing column '{column}' in record {record}")
                raise ValueError(f"Column '{column}' has None value in record {record}")


def prepare_records(
    records: Sequence[Record], columns: Sequence[str] | None
) -> tuple[list[dict[str, Any]], Sequence[str], bool]:
    """
    Validate and prepare records for processing.

    :param records: A list of records (strings or dictionaries).
    :param columns: Columns to use if records are dictionaries.
    :return: Tuple of (dict_records, columns, was_string).
    :raises ValueError: If records are empty.
    :raises ValueError: If columns are missing or empty for dictionary records.
    :raises ValueError: If dict record contains None values.
    :raises ValueError: If records are not homogeneous strings or dicts.
    """
    if len(records) == 0:
        raise ValueError("records must not be empty")

    if not isinstance(records[0], (str, dict)):
        raise ValueError("All records must be strings or dicts.")

    if columns is None and isinstance(records[0], dict):
        raise ValueError("Columns must be specified when passing dictionaries.")

    # String path: convert to dicts with "text" column
    if isinstance(records[0], str):
        if not all(isinstance(r, str) for r in records):
            raise ValueError("All records must be strings when the first record is a string.")
        columns = ["text"]
        dict_records: list[dict[str, Any]] = [{"text": record} for record in records]
        was_string = True
    # Dict path: validate and coerce values
    else:
        if not all(isinstance(r, dict) for r in records):
            raise ValueError("All records must be dicts when the first record is a dict.")
        assert columns is not None
        if len(columns) == 0:
            raise ValueError("columns must not be empty")

        # Records are returned unchanged; values are only coerced when embedding and hashing them.
        dict_records = list(records)  # type: ignore[arg-type]
        validate_columns(dict_records, columns)
        was_string = False

    return dict_records, columns, was_string


def dict_to_string(record: dict[str, str], columns: Sequence[str]) -> str:
    r"""
    Turn a record into a single string, joining the columns with '\t'.

    Only used to return string records, which have a single column, so the separator never appears in the output.

    :param record: A record to unpack.
    :param columns: Columns to unpack.
    :return: A single string representation of the record.
    """
    return "\t".join(str(record.get(c, "")) for c in columns)


def map_deduplication_result_to_strings(
    result: DeduplicationResult, columns: Sequence[str], *, queries_are_strings: bool = True
) -> DeduplicationResult:
    """Restore string references and restore query strings only when the queries were strings."""
    selected = (
        [dict_to_string(record, columns) for record in result.selected] if queries_are_strings else result.selected
    )
    mapped = []
    for dup_rec in result.filtered:
        mapped.append(
            DuplicateRecord(
                record=dict_to_string(dup_rec.record, columns) if queries_are_strings else dup_rec.record,
                duplicate_of=dict_to_string(dup_rec.duplicate_of, columns),
                score=dup_rec.score,
                exact=dup_rec.exact,
            )
        )
    return DeduplicationResult(selected=selected, filtered=mapped, threshold=result.threshold, columns=columns)
