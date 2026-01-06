from __future__ import annotations
import os, json, glob
from typing import List, Dict, Iterable
import pandas as pd

def load_pairs(path: str) -> pd.DataFrame:
    """Load JSONL with fields: original, optimized, target_doc_ids."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return pd.DataFrame(rows)

def load_corpus(dir_path: str) -> Dict[str, str]:
    """Load *.txt files into {doc_id: text}."""
    corpus = {}
    for p in glob.glob(os.path.join(dir_path, "*.txt")):
        corpus[os.path.basename(p)] = open(p, "r", encoding="utf-8").read().strip()
    return corpus
