"""
Core RAG (Retrieval-Augmented Generation) pipeline for the PDF chatbot.

Uses only free APIs:
- HuggingFace Embeddings (sentence-transformers, runs locally — no API key needed)
- FAISS vector store (runs locally — no API key needed)
- HuggingFace Hub inference API (free tier — requires a free HuggingFace token)
"""

import os
from operator import itemgetter
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_REPO_ID = "google/flan-t5-xxl"

PROMPT_TEMPLATE = """Use the following pieces of context to answer the question at the end.
If you don't know the answer based on the context, just say "I don't know" — do not make up an answer.

Context:
{context}

Question: {question}

Answer:"""


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------


def load_pdf(file_path: str) -> list:
    """Load all pages from a PDF file and return a list of LangChain Documents."""
    loader = PyPDFLoader(file_path)
    return loader.load()


def split_documents(documents: list, chunk_size: int = 500, chunk_overlap: int = 50) -> list:
    """Split documents into smaller, overlapping text chunks for retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def create_vector_store(chunks: list) -> FAISS:
    """
    Embed document chunks and store them in a local FAISS index.

    The embedding model runs entirely on the local machine — no API key required.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return FAISS.from_documents(chunks, embeddings)


def get_llm() -> HuggingFaceEndpoint:
    """
    Return a HuggingFace Hub LLM using the free inference API.

    Requires the HUGGINGFACEHUB_API_TOKEN environment variable to be set.
    Free tokens are available at https://huggingface.co/settings/tokens
    """
    token = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    if not token:
        raise EnvironmentError(
            "HUGGINGFACEHUB_API_TOKEN is not set. "
            "Get a free token at https://huggingface.co/settings/tokens"
        )
    return HuggingFaceEndpoint(
        repo_id=LLM_REPO_ID,
        temperature=0.5,
        max_new_tokens=512,
        huggingfacehub_api_token=token,
    )


def _format_docs(docs: list) -> str:
    """Concatenate document page_content fields into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def create_qa_chain(vector_store: FAISS):
    """
    Build an LCEL RAG chain that retrieves relevant chunks and answers questions.

    Returns a runnable that accepts a question string and produces a dict with
    ``answer`` (str) and ``source_documents`` (list[Document]) keys.
    """
    llm = get_llm()
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    # Step 1: retrieve docs in parallel with passing the question through
    retrieve_step = RunnableParallel(
        source_documents=retriever,
        question=RunnablePassthrough(),
    )

    # Step 2: generate the answer from retrieved context; keep source_documents
    generate_step = RunnablePassthrough.assign(
        answer=(
            lambda x: {"context": _format_docs(x["source_documents"]), "question": x["question"]}
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return retrieve_step | generate_step


def get_answer(chain, question: str) -> dict[str, Any]:
    """
    Run the RAG chain for a given question and return the answer plus source docs.

    Returns:
        {
            "answer": str,
            "source_documents": list[Document]
        }
    """
    result = chain.invoke(question)
    return {
        "answer": result.get("answer", ""),
        "source_documents": result.get("source_documents", []),
    }
