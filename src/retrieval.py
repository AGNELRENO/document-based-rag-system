
import chromadb

from pathlib import Path
from sentence_transformers import SentenceTransformer


# Project configuration
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "chroma_db"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5


# Load embedding model
print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME)


# Connect to ChromaDB
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_collection(
    name="rag_documents"
)


def retrieve_documents(question, top_k=TOP_K):
    """Retrieve relevant document chunks for a question."""

    if not question.strip():
        raise ValueError("Please enter a question.")

    if collection.count() == 0:
        raise ValueError("ChromaDB collection is empty. Run vector_store.py first.")

    # Convert question into an embedding
    query_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    # Search ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []

    for i in range(len(results["documents"][0])):

        retrieved.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "page": results["metadatas"][0][i]["page"],
            "distance": results["distances"][0][i]
        })

    return retrieved


def display_results(question):

    print("\nQUESTION:")
    print(question)

    results = retrieve_documents(question)

    print("\n========== RETRIEVED DOCUMENTS ==========")

    for i, item in enumerate(results, start=1):

        print(f"\nRESULT {i}")
        print("Source:", item["source"])
        print("Page:", item["page"])
        print("Cosine distance:", round(item["distance"], 4))
        print("Content:")
        print(item["text"])
        print("-" * 60)


if __name__ == "__main__":

    question = input("\nEnter your question: ")

    display_results(question)
