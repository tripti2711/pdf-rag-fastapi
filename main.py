from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import fitz
import os
import uuid
from extract import extract_thesis_summary
from vectorstore import get_available_companies, query_documents
from model_config import generate_response, MODEL_CONFIGS
from fastapi.responses import JSONResponse
from pathlib import Path
import shutil

from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from tag_and_chunk import process_pdf
from langchain.prompts import PromptTemplate
from langchain.llms import HuggingFacePipeline
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from extract_principles import extract_thesis_summary
import re

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok = True)

session_data = {
    "thesis_summary":"",
    "thesis_text":"",
    "chat_history":"",
    "last_uploaded_filename":""
}


MODEL_CONFIGS = {
    "LLaMA": {
        "id": "meta-llama/Llama-3.1-8B-Instruct",
        "max_tokens": 8192
    }
}


@app.post("/upload-docs")
async def upload_thesis(file: UploadFile = File(...)):
    try:
        # Save the uploaded file
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Process PDF and create documents
        all_docs = process_pdf(file_path)

        if not all_docs:
            return JSONResponse(content={"error": "No text found in PDF."}, status_code=400)

        # Create embeddings and FAISS index
        embed = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        db = FAISS.from_documents(all_docs, embed)

        # Save FAISS index
        db.save_local("vectorstore/faiss_index")

        return {"message": f"PDF '{file.filename}' uploaded and vectorstore saved."}

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
    

@app.get("/get-companies")
def get_companies():
    return {"companies":get_available_companies()}


@app.get("/models")
def list_models():
    return {"models":list(MODEL_CONFIGS.keys())}


class AskQueryRequest(BaseModel):
    thesis_text: str
    question: str
    chat_history: str = ""
    model_name: str = "LLaMA"
    
@app.post("/ask-query")
async def ask_query(data: AskQueryRequest):
    try:
        # Step 1: Load embeddings + FAISS
        embed = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        db = FAISS.load_local("vectorstore/faiss_index", embeddings=embed, allow_dangerous_deserialization=True)
        retriever = db.as_retriever(search_kwargs={"k": 6})
        
        print("i ma here")

        # Step 2: Extract summary
        thesis_summary = extract_thesis_summary(data.thesis_text)
        print("ab yaha")

        # Step 3: Get relevant docs
        relevant_docs = retriever.get_relevant_documents(data.question)
        print("helooo")
        # Step 4: Prepare references
        reference_map = {}
        numbered_chunks = []
        for idx, doc in enumerate(relevant_docs, 1):
            ref_tag = f"<<REF{idx}>>"
            reference_map[ref_tag] = {**doc.metadata, "text": doc.page_content}
            numbered_chunks.append(f"{ref_tag} {doc.page_content.strip()}")

        context_for_prompt = "\n\n".join(numbered_chunks)
        
        print("hhahahah")

        # Step 5: Load prompt template
        with open("prompts/company_analysis_prompt.txt") as f:
            raw_template = f.read()
        print("1")
        template = PromptTemplate(
            input_variables=["investment_thesis", "chat_history", "context", "question"],
            template=raw_template
        )

        prompt = template.format(
            investment_thesis=thesis_summary,
            chat_history=data.chat_history,
            context=context_for_prompt,
            question=data.question
        )
        
        print("2")

        # Step 6: Model inference
        model_id = MODEL_CONFIGS[data.model_name]["id"]
        max_tokens = MODEL_CONFIGS[data.model_name]["max_tokens"]
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        token_length = len(tokenizer.encode(prompt))
        if token_length > max_tokens:
            numbered_chunks = numbered_chunks[:3]  # reduce context
            context_for_prompt = "\n\n".join(numbered_chunks)
            prompt = template.format(
                investment_thesis=thesis_summary,
                chat_history=data.chat_history,
                context=context_for_prompt,
                question=data.question
            )

        print("3")
        model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", torch_dtype="auto", trust_remote_code=True)
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=1024, do_sample=True, return_full_text=False)
        llm = HuggingFacePipeline(pipeline=pipe, model_kwargs={'temperature': 0.1})

        generated = llm(prompt)
        response = generated.strip() if isinstance(generated, str) else generated[0]["generated_text"].strip()

        # Step 7: Reference remapping
        used_refs = re.findall(r"<<REF\d+>>", response)
        used_refs = list(dict.fromkeys(used_refs))
        dynamic_map = {tag: i+1 for i, tag in enumerate(used_refs)}
        final_response = response
        for tag, idx in dynamic_map.items():
            final_response = final_response.replace(tag, f"[{idx}]")
            
        print("4")

        sources = [
            {
                "index": dynamic_map[tag],
                "chunk": reference_map[tag].get("chunk_id"),
                "page": reference_map[tag].get("page_number"),
                "source": reference_map[tag].get("source"),
                "text": reference_map[tag].get("text")
            }
            for tag in used_refs
        ]
        print("5")

        return {
            "answer": final_response,
            "sources": sources,
            "token_length": token_length
        }
        

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history")
def get_history():
    return {"chat_history":session_data["chat_history"]}