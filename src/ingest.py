import json
from pathlib import Path
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 512      # characters (keep simple first; we'll test sizes later)
CHUNK_OVERLAP = 64
EMBEDDING_MODEL = "models/bge-small-en-v1.5"
RAW_DIR = Path("data/raw")
OUT_CHUNKS_PATH = Path("data/processed/chunks.jsonl")
QDRANT_PATH = "data/processed/qdrant_db"
COLLECTION_NAME = "rag_corpus"


def load_text(file_path: Path) -> str:
    if file_path.suffix.lower() == ".pdf":
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return file_path.read_text(encoding="utf-8")


def chunk_text(doc_id: str, text: str, chunk_size: int, overlap: int) -> list[dict]:
    chunks = []
    start = 0
    idx = 0
    clean_text = " ".join(text.split())  # normalize whitespace

    while start < len(clean_text):
        end = start + chunk_size
        chunk_body = clean_text[start:end].strip()
        if chunk_body:
            chunks.append({
                "chunk_id": f"{doc_id}_chunk_{idx:03d}",
                "doc_id": doc_id,
                "text": chunk_body,
            })
            idx += 1
        start += chunk_size - overlap
    return chunks


def main():
    files = list(RAW_DIR.glob("*.pdf")) + list(RAW_DIR.glob("*.md")) + list(RAW_DIR.glob("*.txt"))
    if not files:
        print(f"No .pdf, .md, or .txt files found in {RAW_DIR}. Add a few documents first!")
        return

    all_chunks = []
    for f in sorted(files):
        doc_id = f.stem.lower().replace(" ", "_")
        raw_text = load_text(f)
        doc_chunks = chunk_text(doc_id, raw_text, CHUNK_SIZE, CHUNK_OVERLAP)
        all_chunks.extend(doc_chunks)
        print(f"Loaded {f.name} -> {len(doc_chunks)} chunks")

    # 1. Save chunks with stable IDs for BM25 and Gold Dataset creation
    OUT_CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CHUNKS_PATH.open("w", encoding="utf-8") as out:
        for c in all_chunks:
            out.write(json.dumps(c) + "\n")
    print(f"Saved {len(all_chunks)} chunks to {OUT_CHUNKS_PATH}")

    # 2. Embed and store in local persistent Qdrant
    print(f"Embedding with {EMBEDDING_MODEL}...")
    encoder = SentenceTransformer(EMBEDDING_MODEL)
    vectors = encoder.encode([c["text"] for c in all_chunks], show_progress_bar=True)

    client = QdrantClient(path=QDRANT_PATH)
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=i,
            vector=vec.tolist(),
            payload={"chunk_id": chunk["chunk_id"], "doc_id": chunk["doc_id"], "text": chunk["text"]},
        )
        for i, (chunk, vec) in enumerate(zip(all_chunks, vectors))
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Indexed {len(points)} chunks into Qdrant at {QDRANT_PATH}")


if __name__ == "__main__":
    main()