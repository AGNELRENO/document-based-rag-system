
import json
import chromadb

from pathlib import Path
from sentence_transformers import SentenceTransformer


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks.jsonl"
DB_PATH = BASE_DIR / "chroma_db"

# Embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Load embedding model
print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME)

# Initialize ChromaDB
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_or_create_collection(
    name="rag_documents",
    metadata={"hnsw:space": "cosine"}
)


def load_chunks():

    chunks = []

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:

        for line in file:
            chunks.append(json.loads(line))

    return chunks


def store_embeddings():

    chunks = load_chunks()

    if not chunks:
        print("No chunks found!")
        return

    print("Total chunks:", len(chunks))

    batch_size = 64

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        texts = [item["text"] for item in batch]

        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        collection.upsert(
            ids=[item["id"] for item in batch],
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=[
                {
                    "source": item["source"],
                    "page": item["page"],
                    "chunk_number": item["chunk_number"]
                }
                for item in batch
            ]
        )

        print(
            f"Stored {min(start + batch_size, len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    print("\n========== VECTOR DATABASE REPORT ==========")
    print("Collection:", collection.name)
    print("Total stored vectors:", collection.count())
    print("Database:", DB_PATH)
    print("Embedding model:", MODEL_NAME)
    print("Embedding dimension:", model.get_sentence_embedding_dimension())


if __name__ == "__main__":
    store_embeddings()
