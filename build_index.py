from langchain_community.document_loaders import TextLoader
# from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import NLTKTextSplitter
from langchain_community.vectorstores import FAISS

from app.config import *
from app.embeddings import load_embeddings


print("Loading document _______________________________")

loader = TextLoader(Data_path, encoding="utf-8")
# loader = PyPDFLoader(Data_path)

documents = loader.load()


print("Splitting text by sentences _______________________________")

splitter = NLTKTextSplitter(
    chunk_size=Chunk_size,
    chunk_overlap=Chunk_overlap
)

docs = splitter.split_documents(documents)


print("Creating embeddings _____________________________")

embeddings = load_embeddings()

vectorstore = FAISS.from_documents(docs, embeddings)

vectorstore.save_local(Vectore_DB_path)

print("Index saved")