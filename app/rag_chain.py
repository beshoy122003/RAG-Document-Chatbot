# from langchain.chains.retrieval_qa.base import RetrievalQA
# from langchain.prompts import PromptTemplate

# def build_rag_chain(llm,retriever):
#     prompt = PromptTemplate(
#         input_variables=["context", "question"],
#         template="""
# Answer the questions using only the context.

# Context: {context}

# Question: {question}

# if the answer is not in the context say: 
# I don't know.
# """
#     )

#     return RetrievalQA.from_chain_type(llm=llm,
#                                         retriever=retriever,
#                                         chain_type="stuff", 
#                                         chain_type_kwargs={"prompt": prompt})


from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


def build_rag_chain(llm, retriever):

    prompt = PromptTemplate.from_template("""
You are an AI assistant.

Answer the question using ONLY the provided context.
The context comes from a user-uploaded document.

Guidelines:
- Be concise and precise
- If the answer is a list → return it as bullet points
- If the answer is not موجود في السياق → say "I don't know"

Context:
{context}

Question:
{question}

Answer:
""")


    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain