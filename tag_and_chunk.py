import fitz 
from langchain.docstore.document import Document
import os


TAG_KEYWORDS = {
    "capital_efficiency": [
        "burn rate", "cash burn", "profitability", "ebitda", "net income", "operating margin", 
        "return on capital", "return on equity", "roe", "roi", "free cash flow", 
        "funding efficiency", "capex", "cost control", "breakeven", "unit cost", "cost optimization"
    ],
    "governance": [
        "board of directors", "audit committee", "corporate governance", "compliance", 
        "transparency", "disclosure", "internal controls", "esg", "risk management", 
        "fraud", "whistleblower", "code of conduct", "ethics", "shareholder rights", 
        "reporting standards", "regulatory", "related party", "conflict of interest"
    ],
    "unit_economics": [
        "subscription", "recurring revenue", "customer acquisition cost", "cac", "ltv", 
        "lifetime value", "churn rate", "retention rate", "gross margin", "contribution margin", 
        "arpu", "acv", "clv", "mrr", "arr", "payback period", "sales efficiency", 
        "cohort", "upsell", "customer lifetime", "net dollar retention"
    ],
    "product_market_fit": [
        "retention", "organic growth", "market fit", "customer feedback", "user adoption", 
        "net promoter score", "nps", "engagement", "conversion rate", "product usage", 
        "scale", "virality", "land and expand", "product traction", "user base", 
        "waitlist", "early adopters", "stickiness", "referral", "feature adoption"
    ]
}

def tag_text(text):
    tags = []
    for tag, keywords in TAG_KEYWORDS.items():
        if any(kw in text.lower() for kw in keywords):
            tags.append(tag)
    return tags

def extract_company(filename):
    name = filename.lower()
    if "byju" in name:
        return "byjus"
    elif "unacademy" in name:
        return "unacademy"
    elif "toppr" in name:
        return "toppr"
    elif "gradeup" in name:
        return "gradeup"
    elif "extramarks" in name:
        return "extramarks"
    else:
        return "unknown"

def process_pdf(path):
    docs = []
    file = os.path.basename(path)
    company = extract_company(file)
    chunk_id = 0

    with fitz.open(path) as pdf:
        for i, page in enumerate(pdf):
            text = page.get_text()
            for chunk in text.split("\n\n"):
                chunk = chunk.strip()
                if not chunk:
                    continue
                chunk = " ".join(chunk.split()) 
                tags = tag_text(chunk)
                metadata = {
                    "source": file,
                    "company": company,
                    "page_number": i,
                    "chunk_id": chunk_id,
                    "tags": tags
                }
                docs.append(Document(page_content=chunk, metadata=metadata))
                chunk_id += 1

    return docs


