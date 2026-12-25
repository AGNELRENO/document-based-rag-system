
import sys
from pathlib import Path

import chromadb
import streamlit as st

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
DB_PATH = BASE_DIR / "chroma_db"
PDF_FOLDER = BASE_DIR / "data" / "documents"

sys.path.insert(0, str(SRC_DIR))

st.set_page_config(
    page_title="Document-Based RAG Assistant",
    page_icon="📚",
    layout="wide"
)

# ==========================================
# 2. AUTOMATIC KNOWLEDGE BASE INITIALIZATION
# ==========================================

@st.cache_resource(show_spinner=False)
def initialize_knowledge_base():

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    try:
        collection = client.get_collection(
            name="rag_documents"
        )
        count = collection.count()

    except Exception:
        count = 0

    if count == 0:

        pdf_files = list(PDF_FOLDER.glob("*.pdf"))

        if not pdf_files:
            raise FileNotFoundError(
                "No PDF documents found in data/documents."
            )

        from ingest import ingest_documents
        from vector_store import store_embeddings

        ingest_documents()
        store_embeddings()

        collection = client.get_collection(
            name="rag_documents"
        )

        count = collection.count()

        if count == 0:
            raise RuntimeError(
                "Knowledge base initialization failed."
            )

    return count


# ==========================================
# 3. APPLICATION INTERFACE
# ==========================================

st.title("📚 Document-Based RAG Assistant")

st.write(
    "Ask questions and receive accurate answers "
    "grounded in your document knowledge base."
)

st.divider()

try:
    with st.spinner(
        "Checking and initializing document knowledge base..."
    ):
        total_chunks = initialize_knowledge_base()

    st.success(
        f"Knowledge base ready! {total_chunks} document chunks indexed."
    )

except Exception as error:
    st.error(
        f"Knowledge base initialization failed: {error}"
    )
    st.stop()


# ==========================================
# 4. LOAD AI GENERATION MODULE
# ==========================================

try:
    from generate import (
        generate_answer,
        generate_without_rag
    )

except Exception as error:
    st.error(f"AI initialization failed: {error}")
    st.stop()


# ==========================================
# 5. USER QUESTION
# ==========================================

question = st.text_input(
    "Enter your question",
    placeholder="Ask something about your documents..."
)

if st.button(
    "Compare RAG vs Without RAG",
    type="primary"
):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        try:
            with st.spinner(
                "Retrieving documents and generating answers..."
            ):

                normal_answer = generate_without_rag(
                    question
                )

                rag_result = generate_answer(
                    question
                )

            st.divider()

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Without RAG")
                st.markdown(normal_answer)

                st.info(
                    "Uses Gemini's general knowledge."
                )

            with col2:
                st.subheader("With RAG")
                st.markdown(rag_result["answer"])

                st.success(
                    "Uses retrieved document information."
                )

            # ==================================
            # 6. SOURCE REFERENCES
            # ==================================

            st.divider()
            st.subheader("📄 Retrieved Sources")

            sources = rag_result.get("sources", [])

            if sources:

                for source in sources:

                    st.write(
                        f"📄 **{source['document']}** | "
                        f"Page {source['page']} | "
                        f"Distance: {source['distance']}"
                    )

            else:
                st.warning(
                    "No relevant document sources were retrieved."
                )

        except Exception as error:

            st.error(
                f"Unable to generate an answer: {error}"
            )


# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "Powered by Gemini, ChromaDB and Sentence Transformers."
)
