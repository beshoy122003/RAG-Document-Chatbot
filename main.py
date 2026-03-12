from app.embeddings import load_embeddings
from app.llm import load_llm
from app.retriever import load_vector_db, create_retriever
from app.rag_chain import build_rag_chain


embeddings = load_embeddings()

vectorstore = load_vector_db(embeddings)

retriever = create_retriever(vectorstore)

llm = load_llm()

qa_chain = build_rag_chain(llm, retriever)


while True:

    q = input("Ask: ")

    if q.lower() == "exit":
        break

    result = qa_chain.invoke(q)

    print(result)