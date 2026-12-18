"""Part D Step 1: Chunk help-centre corpus, embed with all-MiniLM-L6-v2, persist to ChromaDB."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

DOCS_PATH = REPO_ROOT / "data" / "help_center.json"
CHROMA_DIR = REPO_ROOT / "chroma_store"
COLLECTION_NAME = "help_centre_chunks"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main() -> None:
    docs = json.loads(DOCS_PATH.read_text(encoding="utf-8"))
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)

    ids: list[str] = []
    texts: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    max_text_chars = 0

    for doc in docs:
        body = doc["text"]
        doc_id = doc["doc_id"]
        title = doc.get("title", doc_id)
        max_text_chars = max(max_text_chars, len(body))
        chunks = splitter.split_text(body)
        for i, chunk in enumerate(chunks):
            indexed = f"[{doc_id}] {chunk}"
            ids.append(f"{doc_id}_c{i}")
            texts.append(indexed)
            metadatas.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "category": doc.get("category", "policy"),
                    "chunk_index": i,
                }
            )

    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = embedder.encode(texts, normalize_embeddings=True).tolist()
    dim = len(embeddings[0])

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)

    max_indexed_chars = max(len(t) for t in texts)
    print(
        f"Part D index built | collection_count={collection.count()} | dim={dim} "
        f"| max_text_chars={max_text_chars} | max_indexed_chars={max_indexed_chars} "
        f"| chunks={len(texts)}"
    )


if __name__ == "__main__":
    main()
