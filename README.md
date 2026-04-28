# smartedchatbotragservice

A **PDF chatbot** powered by [LangChain](https://www.langchain.com/) and 100 % free models — no paid APIs required.

Upload any PDF and ask natural-language questions about its content. The system uses a **Retrieval-Augmented Generation (RAG)** pipeline:

```
PDF file
  └─► PyPDFLoader              (extract text)
        └─► RecursiveCharacterTextSplitter   (chunk text)
              └─► HuggingFaceEmbeddings      (embed chunks, runs locally — free)
                    └─► FAISS vector store   (local similarity search — free)
                          └─► RetrievalQA chain
                                └─► HuggingFace Hub LLM  (free inference API)
                                      └─► Answer + source passages
```

---

## Free models used

| Component     | Model / Library                                 | Cost      |
|---------------|-------------------------------------------------|-----------|
| Embeddings    | `sentence-transformers/all-MiniLM-L6-v2`        | Free (local) |
| Vector store  | FAISS                                           | Free (local) |
| LLM           | `google/flan-t5-xxl` via HuggingFace Hub        | Free tier |

---

## Quick start

### 1. Clone & install dependencies

```bash
git clone https://github.com/Osamaaslam123/smartedchatbotragservice.git
cd smartedchatbotragservice
pip install -r requirements.txt
```

### 2. Set your free HuggingFace token

Create a `.env` file (copy from the template):

```bash
cp .env.example .env
```

Then open `.env` and paste your free token.  
Get one at <https://huggingface.co/settings/tokens> (no credit card required).

### 3. Run the app

```bash
streamlit run app.py
```

Open <http://localhost:8501> in your browser, upload a PDF, and start chatting!

---

## Project structure

```
smartedchatbotragservice/
├── app.py            # Streamlit UI
├── chatbot.py        # RAG pipeline (load → chunk → embed → retrieve → answer)
├── requirements.txt  # Python dependencies
├── .env.example      # Environment variable template
└── README.md
```

---

## Requirements

- Python 3.9+
- A free HuggingFace account and API token
