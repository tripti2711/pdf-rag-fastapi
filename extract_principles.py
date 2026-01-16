from langchain.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain.callbacks.tracers.langchain import LangChainTracer

def extract_thesis_summary(raw_text: str) -> str:
    print("idhar aaya hu mai ah")
    model_name = "meta-llama/Llama-3.1-8B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True
    )

    print('everutihng is looking fine now')
    # Set decoding parameters to encourage clean and controlled output
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        do_sample=False,  # Deterministic output
        temperature=0.7,  # Lower temperature = more focused
        top_p=0.95,
        repetition_penalty=1.2,  # Discourage repetition
        return_full_text=False
    )

    llm = HuggingFacePipeline(pipeline=pipe)

    print("llm ke neeche")
    prompt = f"""You are an expert investment analyst.

You will be given a raw investment thesis. Your task is to read and distill the underlying investment thinking into a set of generalized rules or decision criteria that an investor seems to be following.

These rules may relate to:
- capital efficiency
- governance principles
- risk appetite
- unit economics
- valuation expectations
- scalability requirements
- ethical considerations
- preferred business models

Return the extracted insights as a clean set of bullet points**.

---

Investment Thesis:
\"\"\"
{raw_text}
\"\"\"

Extracted Investment Principles:"""

    print("raw text is", raw_text)
    print("dfhjhfkjd")

    tracer = LangChainTracer()
    print("tracer me kuch to aaya h shyd")
    print("tracer", tracer)

    response = llm(prompt, callbacks=[tracer])
    print("response is", response)

    return response.strip()
