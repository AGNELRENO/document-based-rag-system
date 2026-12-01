
import streamlit as st
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from generate import generate_answer, generate_without_rag

st.set_page_config(
    page_title="Document RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Document-Based RAG Assistant")
st.write(
    "Ask questions and receive answers grounded in "
    "your uploaded knowledge base."
)

st.divider()

question = st.text_input(
    "Enter your question",
    placeholder="What is Retrieval-Augmented Generation?"
)


if st.button("Compare RAG vs Without RAG", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner("Generating answers..."):
                # Without RAG
                normal_answer = generate_without_rag(question)

                # With RAG
                rag_result = generate_answer(question)

            st.divider()

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Without RAG")
                st.markdown(normal_answer)
                st.info("Uses Gemini's general knowledge.")

            with col2:
                st.subheader("With RAG")
                st.markdown(rag_result["answer"])
                st.success("Uses retrieved document information.")

            st.divider()
            st.subheader("Retrieved Sources")

            for source in rag_result["sources"]:
                st.write(
                    f"📄 {source['document']} | "
                    f"Page {source['page']} | "
                    f"Distance: {source['distance']}"
                )

        except Exception as error:
            st.error(f"An error occurred: {error}")

st.divider()
st.caption("Powered by ChromaDB, Sentence Transformers and Gemini")
