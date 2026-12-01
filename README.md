
# 📚 Document-Based Retrieval-Augmented Generation (RAG) System

## 1. Project Overview

This project implements a Retrieval-Augmented Generation (RAG) system that answers user questions using information retrieved from a custom document collection.

Instead of relying only on the language model's general knowledge, the system retrieves relevant document chunks and provides them as context to Gemini for grounded answer generation.

## 2. Objectives

- Extract text from PDF documents.
- Divide documents into meaningful chunks.
- Generate embeddings using Sentence Transformers.
- Store embeddings in ChromaDB.
- Retrieve relevant document passages using similarity search.
- Generate grounded answers using the Gemini API.
- Compare answers generated with RAG and without RAG.
- Display answers and source references through Streamlit.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| ChromaDB | Vector database |
| Google Gemini API | Answer generation |
| Streamlit | Web interface |
| Transformers | Tokenization |

## 4. System Architecture

```text
PDF Documents
      |
      v
Text Extraction
      |
      v
Text Chunking
      |
      v
Embedding Generation
      |
      v
ChromaDB Vector Database
      |
      v
User Question
      |
      v
Query Embedding
      |
      v
Similarity Search
      |
      v
Retrieved Document Chunks
      |
      v
Gemini LLM
      |
      v
Grounded Answer + Sources
```

## 5. Project Structure

```text
RAG-System/
|
├── data/
│   ├── documents/
│   └── processed/
|
├── src/
│   ├── app.py
│   ├── chunking.py
│   ├── ingest.py
│   ├── vector_store.py
│   ├── retrieval.py
│   └── generate.py
|
├── chroma_db/
├── .env
├── .gitignore
└── README.md
```

## 6. Document Collection

The current knowledge base contains a 16-page PDF:

**Generative AI, Prompt Engineering and RAG Study Guide**

The document covers:
- Generative AI and Large Language Models
- Prompt Engineering
- Embeddings
- Retrieval-Augmented Generation
- Document Processing and Chunking
- Vector Databases
- Retrieval Evaluation
- Grounded Generation

## 7. Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RAG-System
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install pymupdf chromadb sentence-transformers google-genai python-dotenv streamlit transformers
```

## 8. API Configuration

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
```

Never upload your API key to GitHub.

## 9. Run the Project

First, place your PDF documents inside:

```text
data/documents/
```

Run document ingestion:

```bash
python src/ingest.py
```

Generate and store embeddings:

```bash
python src/vector_store.py
```

Launch the Streamlit application:

```bash
python -m streamlit run src/app.py
```

## 10. RAG vs Without RAG

The application provides two answer-generation approaches.

**Without RAG**
- Uses Gemini's general knowledge.
- Does not retrieve document passages.
- Does not provide document-based references.

**With RAG**
- Retrieves relevant passages from ChromaDB.
- Supplies retrieved passages to Gemini.
- Generates answers using document context.
- Displays source document names and page references.
- Can indicate when the answer is not found in the supplied context.

## 11. Current Implementation Results

- Successfully extracted text from the PDF.
- Generated 20 document chunks.
- Stored 20 embeddings in ChromaDB.
- Successfully retrieved document passages.
- Generated answers using Gemini.
- Launched the Streamlit application.
- Demonstrated RAG and non-RAG answer comparison.

## 12. Limitations

- The current knowledge base contains one PDF document.
- Retrieval quality depends on document chunking and similarity ranking.
- Irrelevant retrieved passages may require filtering.
- Gemini API availability and usage limits can affect answer generation.
- The system is limited to the documents currently indexed.

## 13. Future Enhancements

- Support multiple document formats.
- Add PDF uploading through the interface.
- Improve retrieval using reranking.
- Add relevance threshold filtering.
- Support larger document collections.
- Improve evaluation using precision@k and recall@k.

## 14. Conclusion

This project demonstrates a complete document-based RAG workflow using Python, Sentence Transformers, ChromaDB and Gemini.

It combines document retrieval with language generation to provide answers grounded in a custom knowledge base.
