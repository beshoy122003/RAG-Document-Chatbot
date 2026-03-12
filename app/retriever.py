from langchain_community.vectorstores import FAISS

from .config import Vectore_DB_path, Top_k

def load_vector_db(embeddings):
    return FAISS.load_local(Vectore_DB_path, embeddings, allow_dangerous_deserialization=True)

def create_retriever(vector_db):
    return vector_db.as_retriever(search_kwargs={"k": Top_k})