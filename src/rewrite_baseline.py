from __future__ import annotations
from typing import Dict, Any
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass
class RewriteResult:
    mode: str
    prompt: str

RULES = {
    # naive expansions or hints; replace with your own rules
    "gdpr": "General Data Protection Regulation (GDPR)",
    "rag": "Retrieval-Augmented Generation (RAG)",
    "hipaa": "Health Insurance Portability and Accountability Act (HIPAA)",
    "ckd": "chronic kidney disease (CKD)",
}

def rewrite_with_rules(query: str) -> str:
    q = query.strip()
    # 1) lower-casing for matching, then restore
    lower = q.lower()
    for k, v in RULES.items():
        if k in lower:
            lower = lower.replace(k, v.lower())
    # 2) wrap into a retrieval-friendly template
    core = lower.capitalize()
    template = (
        "Retrieve authoritative, high-signal documents about: {core}.\n"
        "Prioritize definitions, best practices, and official/standard references.\n"
        "Return neutral, concise sources that cover key terminology and scope."
    )
    return template.format(core=core)

def rewrite_with_openai(query: str) -> str:
    # Optional: requires OPENAI_API_KEY
    from openai import OpenAI
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set; use rules mode or export your key.")
    client = OpenAI(api_key=api_key)
    system = (
        "You are a Prompt Refiner that rewrites user queries into clear, retrieval-optimized prompts.\n"
        "Be precise, expand abbreviations, add essential context, and avoid fluff.\n"
        "Avoid asking questions; produce a single refined prompt."
    )
    user = f"Original query: {query}\nRewrite:"
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.2,
        max_tokens=180,
    )
    return resp.choices[0].message.content.strip()

def rewrite(query: str, mode: str = "rules") -> RewriteResult:
    if mode == "openai":
        out = rewrite_with_openai(query)
    else:
        out = rewrite_with_rules(query)
    return RewriteResult(mode=mode, prompt=out)
