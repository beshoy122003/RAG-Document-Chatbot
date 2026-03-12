from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import NLTKTextSplitter
from langchain_community.vectorstores import FAISS

from .config import Chunk_size, Chunk_overlap


def build_vectorstore(file_path, embeddings):

    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()

    # Sentence based splitter
    splitter = NLTKTextSplitter(
        chunk_size=Chunk_size,       
        chunk_overlap=Chunk_overlap  
    )

    docs = splitter.split_documents(documents)

    vectorstore = FAISS.from_documents(docs, embeddings)

    return vectorstore