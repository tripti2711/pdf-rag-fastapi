from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
import re

MODEL_CONFIGS = {
    "LLaMA 3.1 8B": {
        "id": "meta-llama/Llama-3.1-8B-Instruct",
        "max_tokens": 8192,
    },
    "Qwen2.5 7B Instruct": {
        "id": "Qwen/Qwen2.5-7B-Instruct-1M",
        "max_tokens": 8192,
    },
    "Gemma 7B": {
        "id": "google/gemma-7b-it",
        "max_tokens": 8192,
    }
}

def clean_text(text: str) -> str:
    return " ".join(text.split())

def generate_response(user_query, model_choice, investment_thesis, chat_history):
    from vectorstore import query_documents

    model_config = MODEL_CONFIGS[model_choice]
    MODEL_ID = model_config["id"]
    MAX_TOKENS_ALLOWED = model_config["max_tokens"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", torch_dtype="auto", trust_remote_code=True)
    hf_pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=1024, do_sample=True, return_full_text=False)
    llm = HuggingFacePipeline(pipeline=hf_pipe, model_kwargs={'temperature': 0.1})

    docs = query_documents(user_query)
    reference_map, numbered_chunks = {}, []
    for i, doc in enumerate(docs, 1):
        tag = f"<<REF{i}>>"
        reference_map[tag] = doc.metadata | {"text": doc.page_content}
        numbered_chunks.append(f"{tag} {clean_text(doc.page_content)}")

    context = "\n\n".join(numbered_chunks)

    with open("prompts/company_analysis_prompt.txt") as f:
        prompt_template = PromptTemplate(
            input_variables=["investment_thesis", "chat_history", "context", "question"],
            template=f.read()
        )

    prompt = prompt_template.format(
        investment_thesis=investment_thesis,
        chat_history=chat_history,
        context=context,
        question=user_query
    )

    if len(tokenizer.encode(prompt)) > MAX_TOKENS_ALLOWED:
        context = "\n\n".join(numbered_chunks[:3])
        prompt = prompt_template.format(
            investment_thesis=investment_thesis,
            chat_history=chat_history,
            context=context,
            question=user_query
        )

    raw = llm(prompt).strip()

    # Remap references
    used_refs = list(dict.fromkeys(re.findall(r"<<REF\d+>>", raw)))
    ref_map = {ref: i+1 for i, ref in enumerate(used_refs)}
    for ref in used_refs:
        raw = raw.replace(ref, f"[{ref_map[ref]}]")

    sources = []
    for ref in used_refs:
        meta = reference_map[ref]
        sources.append({
            "ref": ref_map[ref],
            "chunk_id": meta.get("chunk_id"),
            "page_number": meta.get("page_number"),
            "file": meta.get("source"),
            "text": meta.get("text")
        })

    return {"response": raw, "sources": sources}
