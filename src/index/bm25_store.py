"""Build and load the BM25 keyword index."""

import json
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

PROCESSED_DIR = Path("data/processed")
BM25_PATH = Path("data/processed/bm25_index.pkl")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer that preserves section/rule/circular numbers."""
    return re.findall(r"[a-z0-9]+", text.lower())


def load_chunks(processed_dir: Path = PROCESSED_DIR, json_path: Path | None = None) -> list[dict]:
    """Load all non-ToC chunks from one JSON file or all processed JSON files."""
    files = [json_path] if json_path else sorted(processed_dir.glob("*.json"))
    chunks = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for ch in data.get("chunks", []):
            if ch.get("metadata", {}).get("kind") != "toc":
                chunks.append(ch)
    return chunks


def build_index(
    processed_dir: Path = PROCESSED_DIR,
    index_path: Path = BM25_PATH,
    json_path: Path | None = None,
) -> int:
    """Build a BM25Okapi index over chunks (one JSON or processed_dir) and save to disk."""
    chunks = load_chunks(processed_dir, json_path=json_path)
    if not chunks:
        raise ValueError(f"No chunks found in {processed_dir}")

    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("wb") as f:
        pickle.dump({"bm25": bm25, "chunks": chunks}, f)

    print(f"[BM25] Indexed {len(chunks)} chunks into {index_path}")
    return len(chunks)


def load_index(index_path: Path = BM25_PATH) -> dict:
    """Load the saved BM25 index and chunk list from disk."""
    with index_path.open("rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    # build_index(json_path=Path('data/processed/circular_248_2025.json'))
    build_index()
