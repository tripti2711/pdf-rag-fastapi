from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def get_available_companies():
    embed = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local("vectorstore/faiss_index", embeddings=embed, allow_dangerous_deserialization=True)
    docs = db.similarity_search(".", k=1000)
    return sorted(set(doc.metadata.get("company", "unknown") for doc in docs))

def query_documents(question, k=6):
    embed = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local("vectorstore/faiss_index", embeddings=embed, allow_dangerous_deserialization=True)
    retriever = db.as_retriever(search_kwargs={"k": k})
    return retriever.get_relevant_documents(question)
