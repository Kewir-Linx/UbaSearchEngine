import json
import os
import re
from collections import defaultdict
from .textproc import tokenize, STOP_WORDS, stemmer

def load_documents(file_path):
    """
    Read and separate documents from the Cranfield dataset.
    """

    documents = {}
    current_id = None
    current_section = None

    sections = {
        ".T": "title",
        ".A": "author",
        ".B": "bibliography",
        ".W": "text"
    }

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:

            line = line.rstrip()

            # Identify a new document
            match = re.match(r"^\.I\s+(\d+)$", line)

            if match:
                current_id = match.group(1)
                documents[current_id] = {
                    "title": "",
                    "author": "",
                    "bibliography": "",
                    "text": ""
                }
                current_section = None
                continue

            # Identify document sections
            if line in sections:
                current_section = sections[line]
                continue

            # Store section content
            if current_id and current_section and line:
                documents[current_id][current_section] += line + " "

    return documents
from collections import defaultdict
def build_inverted_index(documents):
    """
    Build an inverted index containing terms,
    document IDs, positions and term frequencies.
    """

    inverted_index = defaultdict(dict)

    for doc_id, document in documents.items():

        content = document["title"] + " " + document["text"]
        tokens = tokenize(content)

        for position, token in enumerate(tokens):

            if token in STOP_WORDS:
                continue

            term = stemmer.stem(token)

            if doc_id not in inverted_index[term]:
                inverted_index[term][doc_id] = {
                    "positions": [],
                    "frequency": 0
                }

            inverted_index[term][doc_id]["positions"].append(position)
            inverted_index[term][doc_id]["frequency"] += 1

    return dict(inverted_index)
def save_index(inverted_index, file_path):
    """Save the inverted index as a JSON file."""
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(inverted_index, file, indent=4)


def load_index(file_path):
    """Load a saved inverted index."""
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


if __name__ == "__main__":
    path = "Data/cran.all.1400"

    documents = load_documents(path)
    print("Total documents:", len(documents))

    inverted_index = build_inverted_index(documents)
    print("Vocabulary size:", len(inverted_index))

    save_index(inverted_index, "Data/inverted_index.json")
    print("Index saved successfully.")

    loaded_index = load_index("Data/inverted_index.json")
    print("Reloaded vocabulary size:", len(loaded_index))
    index_size = os.path.getsize("Data/inverted_index.json")
    print("Index storage size:", index_size, "bytes")
    print("Index storage size:", round(index_size / 1024, 2), "KB")
