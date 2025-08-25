

from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings

def create_qa_chain(vector_store_path="vectorstore"):
    # Load FAISS vector database
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = FAISS.load_local(vector_store_path, embeddings, allow_dangerous_deserialization=True)

    retriever = db.as_retriever(search_kwargs={"k": 3})

    # Load Ollama model
    llm = OllamaLLM(model="phi")
    # llm = Ollama(model="mistral", options={"num_ctx": 512, "num_thread": 2})

    # Create a QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff"
    )

    return qa_chain


# from langchain_ollama import OllamaLLM
# from langchain.chains import RetrievalQA
# from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import OllamaEmbeddings


# def create_qa_chain(vector_store_path="vectorstore"):
#     # Load embeddings
#     embeddings = OllamaEmbeddings(model="nomic-embed-text")

#     # Load FAISS vector database
#     db = FAISS.load_local(
#         vector_store_path, embeddings, allow_dangerous_deserialization=True
#     )

#     # ✅ Log vector DB size
#     print(f"📊 Vector DB contains {len(db.index_to_docstore_id)} chunks.")

#     # Create retriever (top 3 chunks per query)
#     retriever = db.as_retriever(search_kwargs={"k": 3})

#     # Load Ollama model
#     llm = OllamaLLM(model="phi")
#     # llm = Ollama(model="mistral", options={"num_ctx": 512, "num_thread": 2})

#     # Create a QA chain
#     qa_chain = RetrievalQA.from_chain_type(
#         llm=llm,
#         retriever=retriever,
#         chain_type="stuff",
#         return_source_documents=True  # ✅ so we can inspect retrieved chunks
#     )

#     return qa_chain
