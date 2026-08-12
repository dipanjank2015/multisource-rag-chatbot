# 🤖 Multi-Source RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows users to interact with information from multiple sources such as **PDF, DOCX, TXT files, and web URLs** using natural language.

The application uses **OpenAI embeddings, ChromaDB, LangChain, and an OpenAI LLM** to retrieve relevant information from the provided sources and generate context-aware answers through a **Streamlit** interface.

---

## 🚀 Project Overview

Large Language Models (LLMs) are powerful, but they may not have access to private documents, recently updated information, or specific external knowledge.

This project solves that problem using **Retrieval-Augmented Generation (RAG)**.

Instead of asking the LLM to answer only from its pre-trained knowledge, the application:

1. Loads information from documents and web sources.
2. Splits the content into smaller chunks.
3. Converts the chunks into vector embeddings.
4. Stores the embeddings in ChromaDB.
5. Retrieves the most relevant chunks when the user asks a question.
6. Sends the retrieved context to the OpenAI LLM.
7. Generates a grounded answer based on the retrieved information.
8. Displays the source used for the answer.

---

## ✨ Key Features

- 📄 Upload and process PDF documents
- 📝 Support for DOCX documents
- 📃 Support for TXT files
- 🌐 Add web URLs as knowledge sources
- 🔍 Semantic similarity search
- 🧠 OpenAI text embeddings
- 🗄️ ChromaDB vector database
- 💬 Context-aware conversational question answering
- 📚 Source/reference display
- 🛡️ Source-grounded responses to reduce hallucination
- 🎨 Interactive Streamlit interface
- ☁️ Streamlit Cloud deployment support
- 🔐 API key protection using environment variables / Streamlit Secrets

---

# 🏗️ System Architecture

```text
                    ┌─────────────────────┐
                    │       User          │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │     Streamlit UI    │
                    └──────────┬──────────┘
                               │
              ┌────────────────┴────────────────┐
              │                                 │
              ▼                                 ▼
       PDF / DOCX / TXT                     Web URLs
              │                                 │
              └────────────────┬────────────────┘
                               ▼
                    ┌─────────────────────┐
                    │   Document Loaders  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  Text Extraction    │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │      Chunking       │
                    │ RecursiveCharacter   │
                    │    TextSplitter      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ OpenAI Embeddings   │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │      ChromaDB       │
                    │   Vector Database   │
                    └──────────┬──────────┘
                               │
                               │
                     User asks a question
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Question Embedding  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Similarity Search   │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Relevant Chunks     │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ OpenAI LLM          │
                    │ Question + Context  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Grounded Answer     │
                    │ + Sources           │
                    └─────────────────────┘