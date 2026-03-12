# RAG Document Chatbot

A lightweight **Retrieval-Augmented Generation (RAG)** system that allows users to upload a document and interact with it through natural language questions.
The system retrieves relevant document segments using **FAISS vector search** and generates contextual answers using a **local Large Language Model (LLM)**.

This project demonstrates the core architecture behind modern **document-aware AI assistants**, combining embeddings, vector databases, and LLM reasoning.

---

## Overview

Traditional LLMs rely only on their pre-trained knowledge and cannot access external documents directly.
This project solves that limitation by implementing a **RAG pipeline** that retrieves relevant information from user-provided documents before generating responses.

The workflow follows these steps:

1. **Document Upload**
2. **Text Chunking**
3. **Embedding Generation**
4. **Vector Storage with FAISS**
5. **Semantic Retrieval**
6. **Answer Generation using an LLM**

---

## Features

* Upload and query custom documents
* Sentence-aware document chunking
* FAISS-based vector similarity search
* HuggingFace embedding models
* Local LLM inference
* Interactive **Gradio chatbot interface**
* Simple CLI interface for terminal interaction
* Modular architecture for easy extension

---

## Architecture

The system follows a standard **RAG pipeline architecture**:

User Question
→ Embed Question
→ Retrieve Relevant Chunks from FAISS
→ Inject Context into LLM Prompt
→ Generate Final Answer

Key pipeline components:

* **Document Loader**
* **Text Splitter**
* **Embedding Model**
* **Vector Database**
* **Retriever**
* **LLM Generation Chain**

---

## Project Structure

```
rag-document-chatbot
│
├── app
│   ├── __init__.py
│   ├── config.py
│   ├── embeddings.py
│   ├── indexer.py
│   ├── retriever.py
│   ├── rag_chain.py
│   ├── llm.py
│   └── ui.py
│
├── data
│   └── sample_document.txt
│
├── db
│   ├── index.faiss
│   └── index.pkl
│
├── build_index.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Technology Stack

* **Python**
* **LangChain**
* **FAISS**
* **HuggingFace Transformers**
* **Sentence Transformers**
* **Gradio**
* **NLTK**

---

## Installation

Clone the repository:

```
git clone https://github.com/beshoy122003/RAG-Document-Chatbot.git
cd rag-document-chatbot
```

Install dependencies:

```
pip install -r requirements.txt
```

Download NLTK tokenizer (required for sentence splitting):

```
python -c "import nltk; nltk.download('punkt')"
```

---

## Running the Application

### Launch the Chat UI

```
python app/ui.py
```

Then open the local Gradio interface in your browser.

---

### CLI Mode

You can also interact with the system directly from the terminal:

```
python main.py
```

Example:

```
Ask: What skills does the person have?
```

---

## How It Works

1. The uploaded document is loaded and split into **sentence-based chunks**.
2. Each chunk is converted into embeddings using a **HuggingFace embedding model**.
3. Embeddings are stored inside a **FAISS vector index**.
4. When a user asks a question:

   * The question is embedded
   * Similar chunks are retrieved
   * Retrieved context is passed to the LLM
5. The LLM generates an answer grounded in the retrieved content.

---

## Example Use Cases

* Chat with resumes or personal profiles
* Query research papers
* Internal knowledge base assistants
* Document search assistants
* AI-powered document exploration tools

---

## Future Improvements

Potential enhancements for production-level systems:

* Hybrid search (BM25 + vector search)
* Cross-encoder reranking
* Streaming LLM responses
* Multi-document support
* Metadata filtering
* FastAPI backend
* Docker deployment
* LangGraph orchestration