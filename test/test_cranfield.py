import tempfile
import unittest
from pathlib import Path

from src.cranfield import (
    CranfieldFormatError,
    CranfieldValidationError,
    load_documents,
    load_qrels,
    load_queries,
    map_qrels_to_queries,
    validate_dataset,
)


class CranfieldParserTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

    def write_file(self, name, content):
        path = self.root / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_parses_records_and_normalizes_padded_query_ids(self):
        documents_path = self.write_file(
            "documents",
            ".I 1\n"
            ".T\nA title\n"
            ".A\nAn author\n"
            ".B\nA source\n"
            ".W\nAn abstract.\n"
            ".A\nText inside the abstract.\n",
        )
        queries_path = self.write_file("queries", ".I 001\n.W\nA query?\n")
        qrels_path = self.write_file("qrels", "1 1 2\n")

        documents = load_documents(documents_path)
        queries = load_queries(queries_path)
        raw_qrels = load_qrels(qrels_path)
        qrels = map_qrels_to_queries(queries, raw_qrels)

        self.assertEqual(documents[1]["title"], "A title")
        self.assertEqual(
            documents[1]["abstract"], "An abstract. .A Text inside the abstract."
        )
        self.assertEqual(queries, {1: "A query?"})
        self.assertEqual(qrels, {1: {1: 2}})
        self.assertEqual(
            validate_dataset(documents, queries, qrels),
            {
                "document_count": 1,
                "query_count": 1,
                "qrel_count": 1,
                "queries_without_qrels": [],
                "valid": True,
                "issues": [],
            },
        )

    def test_maps_consecutive_qrels_numbers_to_query_file_order(self):
        queries = {1: "first query", 4: "second query", 8: "third query"}
        qrels = {1: {10: 1}, 2: {20: 2}, 3: {30: 3}}

        self.assertEqual(
            map_qrels_to_queries(queries, qrels),
            {1: {10: 1}, 4: {20: 2}, 8: {30: 3}},
        )

    def test_rejects_duplicate_record_ids(self):
        path = self.write_file(
            "queries",
            ".I 1\n.W\nFirst query\n.I 001\n.W\nDuplicate query\n",
        )
        with self.assertRaises(CranfieldFormatError):
            load_queries(path)

    def test_validation_reports_missing_qrels_references(self):
        documents = {
            1: {"title": "Title", "author": "", "bibliography": "", "abstract": "Text"}
        }
        queries = {1: "Query"}
        qrels = {2: {99: 1}}

        with self.assertRaisesRegex(
            CranfieldValidationError, "missing query 2.*missing document 99"
        ):
            validate_dataset(documents, queries, qrels)

    def test_validation_reports_missing_document_text_without_dropping_record(self):
        documents = {
            1: {"title": "", "author": "", "bibliography": "", "abstract": ""}
        }

        report = validate_dataset(documents, {1: "Query"}, {1: {1: 1}})

        self.assertFalse(report["valid"])
        self.assertEqual(
            report["issues"],
            ["document 1 is missing title", "document 1 is missing abstract"],
        )

    def test_rejects_duplicate_qrel_pairs(self):
        path = self.write_file("qrels", "1 1 2\n1 1 3\n")
        with self.assertRaises(CranfieldFormatError):
            load_qrels(path)


if __name__ == "__main__":
    unittest.main()
