
import fitz
import json

from pathlib import Path
from chunking import load_tokenizer, create_chunks


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

PDF_FOLDER = BASE_DIR / "data" / "documents"
OUTPUT_FOLDER = BASE_DIR / "data" / "processed"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_FOLDER / "chunks.jsonl"


def extract_pdf_text(pdf_path):
    """Extract text page by page from a PDF."""

    pages = []

    document = fitz.open(pdf_path)

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text")

        if text.strip():
            pages.append({
                "page": page_number,
                "text": text.strip()
            })

    document.close()

    return pages


def ingest_documents():

    pdf_files = list(PDF_FOLDER.glob("*.pdf"))

    if not pdf_files:
        print("ERROR: No PDF files found!")
        return

    tokenizer = load_tokenizer()

    all_chunks = []
    total_pages = 0

    for pdf_path in pdf_files:

        print(f"\nProcessing: {pdf_path.name}")

        pages = extract_pdf_text(pdf_path)

        total_pages += len(pages)

        print("Extracted pages:", len(pages))

        for page_data in pages:

            chunks = create_chunks(
                page_data["text"],
                tokenizer
            )

            for chunk_number, chunk in enumerate(chunks, start=1):

                all_chunks.append({
                    "id": f"{pdf_path.stem}_p{page_data['page']}_c{chunk_number}",
                    "text": chunk,
                    "source": pdf_path.name,
                    "page": page_data["page"],
                    "chunk_number": chunk_number
                })

    # Save all chunks as JSON Lines
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        for chunk in all_chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print("\n========== INGESTION REPORT ==========")
    print("PDF files:", len(pdf_files))
    print("Pages extracted:", total_pages)
    print("Total chunks:", len(all_chunks))
    print("Saved to:", OUTPUT_FILE)

    # Display first three chunks for manual inspection
    print("\n========== CHUNK PREVIEW ==========")

    for chunk in all_chunks[:3]:

        print("\nChunk ID:", chunk["id"])
        print("Source:", chunk["source"])
        print("Page:", chunk["page"])
        print("Content:")
        print(chunk["text"][:500])
        print("-" * 50)


if __name__ == "__main__":
    ingest_documents()
