import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from textproc import (
    lowercase,
    tokenize,
    remove_stopwords,
    stem_tokens,
    preprocess
)


def test_lowercase():
    assert lowercase("AIRCRAFT") == "aircraft"


def test_tokenize():
    assert tokenize("Aircraft Wings!") == ["aircraft", "wings"]


def test_stopword_removal():
    tokens = ["the", "aircraft", "is", "flying"]
    assert remove_stopwords(tokens) == ["aircraft", "flying"]


def test_stemming():
    tokens = ["playing", "played"]
    assert stem_tokens(tokens) == ["play", "play"]


def test_preprocess_without_stemming():
    result = preprocess(
        "The aircraft wings are flying",
        use_stemming=False
    )
    assert result == ["aircraft", "wings", "flying"]


def test_preprocess_with_stemming():
    result = preprocess(
        "The aircraft wings are flying",
        use_stemming=True
    )
    assert result == ["aircraft", "wing", "fli"]


if __name__ == "__main__":
    test_lowercase()
    test_tokenize()
    test_stopword_removal()
    test_stemming()
    test_preprocess_without_stemming()
    test_preprocess_with_stemming()

    print("All text processing tests passed!")