🧠 Local AI Q&A Bot (RAG with Ollama + LangChain)

This project implements a Retrieval-Augmented Generation (RAG) Q&A Bot using Ollama models and LangChain.
It allows you to query documents locally by retrieving relevant chunks from a FAISS vector database and generating answers using a Large Language Model (LLM).

🚀 Features

Uses FAISS for fast semantic search over documents.

Embeddings generated with Ollama Embeddings (nomic-embed-text).

Answers generated using Ollama LLM (phi, mistral, or other supported models).

Local and privacy-friendly (no external API calls).

⚙️ How It Works

Documents are embedded and stored in a FAISS vector database.

User asks a question via app.py.

The retriever fetches the top 3 most relevant chunks from FAISS.

Retrieved chunks + query are passed to the LLM (phi/mistral).

LLM generates a grounded answer.

File Structure:

pipeline.py → Builds the RAG pipeline (retriever + LLM).

app.py → Runs the interactive Q&A loop using the pipeline.

🛠️ Installation

Install dependencies

pip install langchain langchain-community langchain-ollama faiss-cpu


Install Ollama (if not already installed)
👉 Download Ollama

Pull required models

ollama pull phi
ollama pull mistral
ollama pull nomic-embed-text

▶️ Running the Project

Make sure you have a vectorstore directory created with your documents indexed (FAISS).
(If not, create embeddings first — you can add a script for that.)

Run the app:

python app.py


Ask questions in the terminal:

Ask a question: What is LangChain?
Answer: LangChain is a framework for building applications with LLMs...


Type exit or quit to stop.