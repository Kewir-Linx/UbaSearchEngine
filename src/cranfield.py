"""Load and validate the Cranfield documents, queries, and relevance judgments."""

import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


Document = Dict[str, str]
Documents = Dict[int, Document]
Queries = Dict[int, str]
Qrels = Dict[int, Dict[int, int]]

_ID_LINE = re.compile(r"^\.I\s+(\d+)\s*$")
_FIELD_LINE = re.compile(r"^\.([A-Z])\s*$")
_DOCUMENT_FIELDS = {"T", "A", "B", "W"}
_FIELD_NAMES = {
    "T": "title",
    "A": "author",
    "B": "bibliography",
    "W": "abstract",
}
_RELEVANCE_CODES = {-1, 1, 2, 3, 4}


class CranfieldFormatError(ValueError):
    """Raised when an input file does not match the Cranfield format."""


class CranfieldValidationError(ValueError):
    """Raised when parsed records are inconsistent or incomplete."""


def _read_marked_records(
    path: Path, allowed_fields: Iterable[str]
) -> List[Tuple[int, Dict[str, List[str]]]]:
    allowed_fields = set(allowed_fields)
    records: List[Tuple[int, Dict[str, List[str]]]] = []
    current_id = None
    fields: Dict[str, List[str]] = {}
    active_field = None

    def save_record() -> None:
        if current_id is not None:
            records.append((current_id, fields.copy()))

    with path.open(encoding="utf-8") as source:
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.rstrip("\r\n")
            id_match = _ID_LINE.fullmatch(line)
            if id_match:
                save_record()
                current_id = int(id_match.group(1))
                fields = {}
                active_field = None
                continue

            if line.startswith(".I"):
                raise CranfieldFormatError(
                    "{}:{}: malformed record ID".format(path, line_number)
                )

            marker_match = _FIELD_LINE.fullmatch(line)
            if marker_match:
                marker = marker_match.group(1)

                # The supplied documents contain .A and .B lines inside some
                # abstracts; after .W, preserve those lines as abstract text.
                if active_field == "W" and marker != "W":
                    fields["W"].append(line)
                    continue

                if marker not in allowed_fields:
                    raise CranfieldFormatError(
                        "{}:{}: unexpected field .{}".format(
                            path, line_number, marker
                        )
                    )
                if marker in fields:
                    fields[marker].append("")
                else:
                    fields[marker] = []
                active_field = marker
                continue

            if current_id is None:
                if line.strip():
                    raise CranfieldFormatError(
                        "{}:{}: content before the first .I record".format(
                            path, line_number
                        )
                    )
                continue
            if active_field is None:
                if line.strip():
                    raise CranfieldFormatError(
                        "{}:{}: content outside a field".format(path, line_number)
                    )
                continue
            fields[active_field].append(line)

    save_record()
    if not records:
        raise CranfieldFormatError("{}: no records found".format(path))

    seen_ids = set()
    for record_id, _ in records:
        if record_id in seen_ids:
            raise CranfieldFormatError(
                "{}: duplicate record ID {}".format(path, record_id)
            )
        seen_ids.add(record_id)
    return records


def _normalize_field(lines: List[str]) -> str:
    return " ".join(line.strip() for line in lines if line.strip())


def load_documents(path: Path) -> Documents:
    """Parse documents keyed by integer ID, with title/author/bibliography/abstract."""
    documents: Documents = {}
    for document_id, fields in _read_marked_records(path, _DOCUMENT_FIELDS):
        documents[document_id] = {
            name: _normalize_field(fields.get(marker, []))
            for marker, name in _FIELD_NAMES.items()
        }
    return documents


def load_queries(path: Path) -> Queries:
    """Parse queries keyed by integer ID, normalizing IDs such as ``001`` to 1."""
    queries: Queries = {}
    for query_id, fields in _read_marked_records(path, {"W"}):
        queries[query_id] = _normalize_field(fields.get("W", []))
    return queries


def load_qrels(path: Path) -> Qrels:
    """Parse qrels as query ID -> document ID -> original relevance code."""
    qrels: Qrels = {}
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 3:
                raise CranfieldFormatError(
                    "{}:{}: expected query ID, document ID, and relevance code".format(
                        path, line_number
                    )
                )
            try:
                query_id, document_id, relevance = (int(value) for value in parts)
            except ValueError as error:
                raise CranfieldFormatError(
                    "{}:{}: qrels values must be integers".format(path, line_number)
                ) from error

            if query_id <= 0 or document_id <= 0:
                raise CranfieldFormatError(
                    "{}:{}: query and document IDs must be positive".format(
                        path, line_number
                    )
                )
            if relevance not in _RELEVANCE_CODES:
                raise CranfieldFormatError(
                    "{}:{}: unsupported relevance code {}".format(
                        path, line_number, relevance
                    )
                )
            judgments = qrels.setdefault(query_id, {})
            if document_id in judgments:
                raise CranfieldFormatError(
                    "{}:{}: duplicate judgment for query {} and document {}".format(
                        path, line_number, query_id, document_id
                    )
                )
            judgments[document_id] = relevance

    if not qrels:
        raise CranfieldFormatError("{}: no qrels found".format(path))
    return qrels


def map_qrels_to_queries(queries: Queries, qrels: Qrels) -> Qrels:
    """Map qrels query numbers to query IDs, using query-file order when needed.

    The supplied Cranfield files use consecutive qrels query numbers (1..225),
    while the query records have non-consecutive IDs. In that case, qrels query
    number N corresponds to the Nth query record.
    """
    qrel_query_ids = set(qrels)
    query_ids = set(queries)
    if qrel_query_ids == query_ids:
        return {query_id: judgments.copy() for query_id, judgments in qrels.items()}

    expected_qrel_ids = set(range(1, len(queries) + 1))
    if qrel_query_ids == expected_qrel_ids:
        ordered_query_ids = list(queries)
        return {
            ordered_query_ids[qrel_query_id - 1]: judgments.copy()
            for qrel_query_id, judgments in qrels.items()
        }

    raise CranfieldValidationError(
        "qrels query IDs do not match query record IDs or consecutive query order"
    )


def validate_dataset(
    documents: Documents, queries: Queries, qrels: Qrels
) -> Dict[str, object]:
    """Validate qrels references and return counts plus any missing-text issues."""
    errors = []
    issues = []
    for document_id, document in documents.items():
        for field in ("title", "abstract"):
            if not document.get(field, "").strip():
                issues.append("document {} is missing {}".format(document_id, field))
    for query_id, query in queries.items():
        if not query.strip():
            issues.append("query {} has empty text".format(query_id))

    for query_id, judgments in qrels.items():
        if query_id not in queries:
            errors.append("qrels refer to missing query {}".format(query_id))
        for document_id, relevance in judgments.items():
            if document_id not in documents:
                errors.append(
                    "qrels for query {} refer to missing document {}".format(
                        query_id, document_id
                    )
                )
            if relevance not in _RELEVANCE_CODES:
                errors.append(
                    "unsupported relevance code {} for query {} document {}".format(
                        relevance, query_id, document_id
                    )
                )

    if errors:
        raise CranfieldValidationError("; ".join(errors))

    qrel_count = sum(len(judgments) for judgments in qrels.values())
    return {
        "valid": not issues,
        "document_count": len(documents),
        "query_count": len(queries),
        "qrel_count": qrel_count,
        "queries_without_qrels": sorted(set(queries) - set(qrels)),
        "issues": issues,
    }
