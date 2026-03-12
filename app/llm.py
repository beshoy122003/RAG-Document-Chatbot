import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from .config import LLM_Model
from langchain_huggingface import HuggingFacePipeline

# def load_llm():
#     pipe = pipeline("text2text-generation", 
#                         model=LLM_Model,
#                         max_new_tokens=512)
    
#     return HuggingFacePipeline(pipeline=pipe)

def load_llm():

    tokenizer = AutoTokenizer.from_pretrained(LLM_Model)

    model = AutoModelForCausalLM.from_pretrained(
        LLM_Model,
        device_map="auto",
        torch_dtype=torch.float16
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        do_sample=False
    )

    return HuggingFacePipeline(pipeline=pipe)
