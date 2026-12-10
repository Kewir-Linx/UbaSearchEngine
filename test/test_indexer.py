import unittest
import os

from src.indexer import load_documents


class TestDocumentLoader(unittest.TestCase):

    def test_load_documents(self):
        path = os.path.join("Data", "cran.all.1400")

        documents = load_documents(path)

        # Check that documents were loaded
        self.assertGreater(len(documents), 0)

        # Check that all 1400 documents were loaded
        self.assertEqual(len(documents), 1400)

        # Check that document 1 exists
        self.assertIn("1", documents)

        # Check document structure
        self.assertIn("title", documents["1"])
        self.assertIn("text", documents["1"])


if __name__ == "__main__":
    unittest.main()