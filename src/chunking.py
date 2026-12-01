
from transformers import AutoTokenizer

# Embedding model tokenizer
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 75


def load_tokenizer():
    """Load tokenizer used for token-based chunking."""
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def create_chunks(text, tokenizer):
    """Split text into overlapping token chunks."""

    tokens = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    chunks = []
    start = 0

    while start < len(tokens):

        end = start + CHUNK_SIZE

        chunk_tokens = tokens[start:end]

        chunk_text = tokenizer.decode(
            chunk_tokens,
            skip_special_tokens=True
        )

        if chunk_text.strip():
            chunks.append(chunk_text.strip())

        if end >= len(tokens):
            break

        start = end - CHUNK_OVERLAP

    return chunks


if __name__ == "__main__":

    tokenizer = load_tokenizer()

    sample_text = """
    Retrieval Augmented Generation combines information
    retrieval with language generation. It retrieves
    relevant documents and provides them as context
    to a language model.
    """

    result = create_chunks(sample_text, tokenizer)

    print("Number of chunks:", len(result))

    for i, chunk in enumerate(result):
        print(f"\nCHUNK {i + 1}")
        print(chunk)
