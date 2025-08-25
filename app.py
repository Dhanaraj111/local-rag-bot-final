


import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
import os

# Paths
VECTORSTORE_PATH = "vectorstore"

# Step 1: Extract text from uploaded PDF
def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# Step 2: Split text into chunks
def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_text(text)

# Step 3: Create vectorstore (FAISS) with Ollama embeddings
def create_vectorstore(chunks):
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return FAISS.from_texts(chunks, embeddings)

# Step 4: Build QA chain
def get_qa_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    llm = Ollama(model="phi")   # you can swap with mistral/llama3 if installed
    # llm = Ollama(model="mistral", options={"num_ctx": 512, "num_thread": 2})
    return RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="📄 Local PDF Q&A Bot", layout="wide")
st.title("📄 Local PDF Q&A Bot with Ollama + LangChain")

# File uploader
uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    st.success("PDF uploaded successfully ✅")

    if st.button("Process PDF"):
        with st.spinner("Extracting and indexing PDF..."):
            text = extract_text_from_pdf(uploaded_file)
            chunks = chunk_text(text)
            vectorstore = create_vectorstore(chunks)
            st.session_state.qa_chain = get_qa_chain(vectorstore)
        st.success("PDF processed! You can now ask questions 🎉")

# Q&A section
if "qa_chain" in st.session_state:
    query = st.text_input("Ask a question about your PDF:")
    if query:
        with st.spinner("Thinking..."):
            answer = st.session_state.qa_chain.run(query)
        st.write("**Answer:**", answer)


# import time
# import rag_pipeline
# qa_chain = rag_pipeline.create_qa_chain("vectorstore")

# # from rag_pipeline import create_qa_chain


# # Create QA pipeline    
# qa_chain = create_qa_chain("vectorstore")

# print("📏 Chunking parameters → size=500, overlap=50 (set during indexing)")
# print("Type 'exit' or 'quit' to stop.\n")

# while True:
#     query = input("Ask a question: ")
#     if query.lower() in ["exit", "quit"]:
#         break

#     # Measure latency
#     start = time.time()

#     # Run the QA chain
#     result = qa_chain.invoke({"query": query})

#     end = time.time()
#     latency = end - start

#     # Show retrieved chunks
#     print("\n🔎 Retrieved Chunks:")
#     for i, doc in enumerate(result["source_documents"], 1):
#         print(f"\n--- Chunk {i} ---")
#         print(doc.page_content[:400], "...\n")  # show first 400 chars

#     # Show final answer
#     print("💡 Answer:", result["result"])
#     print(f"⚡ Latency: {latency:.2f} seconds\n")
