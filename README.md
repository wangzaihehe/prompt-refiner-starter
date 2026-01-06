# Prompt Refiner for Retrieval – Starter

A minimal, end-to-end scaffold to:
1) Build a small document corpus and FAISS index  
2) Run a *baseline* query rewriter (rules or OpenAI)  
3) Compare retrieval before vs. after rewriting (Recall@K, overlap)  
4) (Optional) Fine-tune T5-small with LoRA on <original → optimized> pairs

> You can run everything from the command line or open the `notebooks/Quickstart.ipynb` locally.

## Quickstart

```bash
# 1) Create environment (recommended: Python 3.10+)
python -m venv .venv && source .venv/bin/activate

# 2) Install deps
pip install -r requirements.txt

# 3) Build FAISS index from sample docs
python -m src.retriever --build --data_dir data/sample_docs --index_path artifacts/faiss.index --embed_model sentence-transformers/all-MiniLM-L6-v2

# 4) Evaluate baseline (rules) vs original
python -m src.evaluate --pairs data/sample_pairs.jsonl --index_path artifacts/faiss.index --embed_model sentence-transformers/all-MiniLM-L6-v2 --k 5 --rewriter rules

# (Optional) Use OpenAI-based rewriter (set your key first)
export OPENAI_API_KEY=sk-... # or set in .env
python -m src.evaluate --pairs data/sample_pairs.jsonl --index_path artifacts/faiss.index --embed_model sentence-transformers/all-MiniLM-L6-v2 --k 5 --rewriter openai

# 5) (Optional) Train T5-small with LoRA on the pairs (toy script)
python -m src.train_t5_lora --train_path data/sample_pairs.jsonl --output_dir artifacts/t5_lora
```

## Project Layout
```
prompt-refiner-starter/
├── data/
│   ├── sample_docs/                 # tiny toy corpus
│   └── sample_pairs.jsonl           # <original, optimized, target_doc_ids>
├── src/
│   ├── data.py
│   ├── retriever.py                 # FAISS + SentenceTransformer
│   ├── rewrite_baseline.py          # rules and OpenAI modes
│   ├── evaluate.py                  # Recall@K, set overlap
│   └── train_t5_lora.py             # minimal LoRA fine-tune (toy)
├── artifacts/                       # generated indexes / models
├── configs/
│   └── config.yaml
├── notebooks/
│   └── Quickstart.ipynb
├── requirements.txt
└── README.md
```

## Notes
- The OpenAI path is optional; rules-baseline works offline.
- `sample_pairs.jsonl` includes `target_doc_ids` to compute Recall@K.
- This is deliberately small for clarity; swap in your real corpus later.
