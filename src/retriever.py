from __future__ import annotations
import os, argparse, pickle
from typing import List, Dict, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

class Retriever:
    def __init__(self, embed_model: str):
        self.model_name = embed_model
        self.model = SentenceTransformer(embed_model)
        self.index = None
        self.doc_ids = []
        self.embeddings = None

    def fit(self, corpus: Dict[str, str], index_path: str):
        texts = [corpus[doc_id] for doc_id in corpus]
        self.doc_ids = list(corpus.keys())
        self.embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        d = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(d)
        # Normalize for cosine similarity via inner product
        faiss.normalize_L2(self.embeddings)
        self.index.add(self.embeddings)
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        faiss.write_index(self.index, index_path + ".faiss")
        with open(index_path + ".meta.pkl", "wb") as f:
            pickle.dump({"doc_ids": self.doc_ids, "model": self.model_name}, f)

    def load(self, index_path: str):
        self.index = faiss.read_index(index_path + ".faiss")
        import pickle
        with open(index_path + ".meta.pkl", "rb") as f:
            meta = pickle.load(f)
        self.doc_ids = meta["doc_ids"]
        self.model_name = meta["model"]
        self.model = SentenceTransformer(self.model_name)

    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        q = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q)
        scores, idxs = self.index.search(q, k)
        idxs = idxs[0]
        scores = scores[0]
        return [(self.doc_ids[i], float(scores[j])) for j, i in enumerate(idxs)]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Build FAISS index from data_dir")
    parser.add_argument("--data_dir", type=str, default="data/sample_docs")
    parser.add_argument("--index_path", type=str, default="artifacts/faiss.index")
    parser.add_argument("--embed_model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    if args.build:
        from src.data import load_corpus
        corpus = load_corpus(args.data_dir)
        r = Retriever(args.embed_model)
        r.fit(corpus, args.index_path)
        print(f"Built index with {len(corpus)} docs -> {args.index_path}.faiss")
