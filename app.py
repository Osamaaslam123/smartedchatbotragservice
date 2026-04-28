"""
Streamlit front-end for the PDF chatbot.

Run with:
    streamlit run app.py
"""

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from chatbot import (
    create_qa_chain,
    create_vector_store,
    get_answer,
    load_pdf,
    split_documents,
)

load_dotenv()

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📚",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar — HuggingFace token input
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Configuration")
    st.markdown(
        "A **free** HuggingFace token is required for the language model.\n\n"
        "Get yours at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)"
    )
    hf_token = st.text_input(
        "HuggingFace API Token",
        type="password",
        value=os.environ.get("HUGGINGFACEHUB_API_TOKEN", ""),
        help="Paste your free HuggingFace token here.",
    )
    if hf_token:
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    st.divider()
    st.markdown(
        "**Model info**\n"
        "- 🔡 Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (local)\n"
        "- 🤖 LLM: `google/flan-t5-xxl` via HuggingFace Hub (free)\n"
        "- 🗄️ Vector store: FAISS (local)\n"
    )

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

st.title("📚 PDF Chatbot")
st.markdown(
    "Upload a PDF and ask questions about its content. "
    "Powered by **LangChain** + **HuggingFace** free models — no paid APIs needed."
)

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    file_key = uploaded_file.name + str(uploaded_file.size)

    # Process the PDF only when a new file is uploaded
    if st.session_state.get("file_key") != file_key:
        with st.spinner("📄 Processing PDF — this may take a moment…"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            try:
                documents = load_pdf(tmp_path)
                chunks = split_documents(documents)
                vector_store = create_vector_store(chunks)
                qa_chain = create_qa_chain(vector_store)

                st.session_state.qa_chain = qa_chain
                st.session_state.file_key = file_key
                st.session_state.messages = []

                st.success(
                    f"✅ Ready! Loaded **{len(documents)} page(s)** → "
                    f"**{len(chunks)} chunk(s)** indexed."
                )
            except EnvironmentError as exc:
                st.error(str(exc))
                st.stop()
            except Exception as exc:
                st.error(f"Failed to process PDF: {exc}")
                st.stop()
            finally:
                os.unlink(tmp_path)

    # -----------------------------------------------------------------------
    # Chat interface
    # -----------------------------------------------------------------------

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Replay chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if question := st.chat_input("Ask a question about the PDF…"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking…"):
                try:
                    result = get_answer(st.session_state.qa_chain, question)
                    answer = result["answer"]
                    st.markdown(answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )

                    if result["source_documents"]:
                        with st.expander("📄 Source passages"):
                            for i, doc in enumerate(result["source_documents"]):
                                page = doc.metadata.get("page", 0)
                                st.markdown(
                                    f"**Passage {i + 1}** — page {page + 1}"
                                )
                                st.caption(
                                    doc.page_content[:400]
                                    + ("…" if len(doc.page_content) > 400 else "")
                                )
                except Exception as exc:
                    error_msg = f"❌ Error: {exc}"
                    st.error(error_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_msg}
                    )
else:
    st.info("👆 Upload a PDF to get started.")
    st.markdown(
        """
## How to use

1. **Get a free HuggingFace token** — visit [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)  
2. **Paste the token** in the sidebar  
3. **Upload any PDF** using the file uploader above  
4. **Ask questions** about the document in the chat box  

## Architecture

```
PDF file
  └─► PyPDFLoader          (extract text)
        └─► RecursiveCharacterTextSplitter  (chunk text)
              └─► HuggingFaceEmbeddings     (embed chunks, local — free)
                    └─► FAISS vector store  (local similarity search — free)
                          └─► RetrievalQA chain
                                └─► HuggingFace Hub LLM  (free inference API)
                                      └─► Answer + sources
```
        """
    )
