"""Build and load the ChromaDB vector index using BAAI/bge-small-en-v1.5."""

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

PROCESSED_DIR = Path("data/processed")

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "gst_docs"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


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


def get_collection(chroma_dir: Path = CHROMA_DIR) -> chromadb.Collection:
    """Open (or create) the persistent Chroma collection."""
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def build_index(
    processed_dir: Path = PROCESSED_DIR,
    chroma_dir: Path = CHROMA_DIR,
    batch_size: int = 64,
    json_path: Path | None = None,
) -> int:
    """Embed chunks (from one JSON or processed_dir) and upsert them into ChromaDB."""
    chunks = load_chunks(processed_dir, json_path=json_path)
    if not chunks:
        raise ValueError(f"No chunks found in {processed_dir}")

    model = SentenceTransformer(EMBED_MODEL)
    collection = get_collection(chroma_dir)

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c["text"] for c in batch]
        embeddings = model.encode(texts, normalize_embeddings=True).tolist()
        collection.upsert(
            ids=[c["chunk_id"] for c in batch],
            documents=texts,
            metadatas=[c["metadata"] for c in batch],
            embeddings=embeddings,
        )

    print(f"[Vector] Indexed {len(chunks)} chunks into {chroma_dir}/{COLLECTION_NAME}")
    return len(chunks)


if __name__ == "__main__":
    # build_index(json_path=Path('data/processed/circular_248_2025.json'))
    build_index()
