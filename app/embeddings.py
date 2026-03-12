from langchain_huggingface import HuggingFaceEmbeddings
from .config import Embedding_Model

def load_embeddings():
    return HuggingFaceEmbeddings(model_name=Embedding_Model)