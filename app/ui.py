import gradio as gr

from app.embeddings import load_embeddings
from app.llm import load_llm
from app.rag_chain import build_rag_chain
from app.indexer import build_vectorstore


embeddings = load_embeddings()
llm = load_llm()

rag_chain = None


def process_file(file):

    global rag_chain

    vectorstore = build_vectorstore(file.name, embeddings)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    rag_chain = build_rag_chain(llm, retriever)

    return "File processed successfully. You can start chatting."


def chat_fn(message, history):

    if rag_chain is None:
        return "Please upload a document first."

    response = rag_chain.invoke(message)

    return response


with gr.Blocks() as demo:

    gr.Markdown("# Personal RAG Chatbot")

    file_input = gr.File(label="Upload your document")
    status = gr.Textbox(label="Status")

    file_input.upload(process_file, file_input, status)

    gr.ChatInterface(fn=chat_fn)

demo.launch()