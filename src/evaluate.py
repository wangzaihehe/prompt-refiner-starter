from __future__ import annotations
import argparse, json, numpy as np
from typing import List, Dict, Any
from src.data import load_pairs
from src.retriever import Retriever
from src.rewrite_baseline import rewrite

def recall_at_k(targets: List[int], retrieved: List[int], k: int) -> float:
    topk = set(retrieved[:k])
    return len(set(targets) & topk) / max(1, len(set(targets)))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=str, default="data/sample_pairs.jsonl")
    parser.add_argument("--index_path", type=str, default="artifacts/faiss.index")
    parser.add_argument("--embed_model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--rewriter", type=str, choices=["rules", "openai"], default="rules")
    args = parser.parse_args()

    # Load index
    r = Retriever(args.embed_model)
    r.load(args.index_path)

    # Map doc_ids to integer ids (index order in retriever)
    id_to_pos = {doc_id: i for i, doc_id in enumerate(r.doc_ids)}

    df = load_pairs(args.pairs)

    base_scores = []
    rew_scores = []
    overlap_rates = []

    for _, row in df.iterrows():
        # Original
        hits = r.search(row["original"], k=args.k)
        retrieved_idxs = [id_to_pos[d] for d, _ in hits]
        target_idxs = [id_to_pos[t] for t in row["target_doc_ids"] if t in id_to_pos]
        base_scores.append(recall_at_k(target_idxs, retrieved_idxs, args.k))

        # Rewritten
        refined = rewrite(row["original"], mode=args.rewriter).prompt
        hits2 = r.search(refined, k=args.k)
        retrieved_idxs2 = [id_to_pos[d] for d, _ in hits2]
        rew_scores.append(recall_at_k(target_idxs, retrieved_idxs2, args.k))

        # set overlap (Jaccard on doc ids)
        set1, set2 = set([d for d, _ in hits]), set([d for d, _ in hits2])
        jacc = len(set1 & set2) / max(1, len(set1 | set2))
        overlap_rates.append(jacc)

    def stats(x):
        return float(np.mean(x)), float(np.std(x))

    b_mean, b_std = stats(base_scores)
    r_mean, r_std = stats(rew_scores)
    j_mean, j_std = stats(overlap_rates)

    print("=== Retrieval Evaluation ===")
    print(f"Recall@{args.k} (Original): {b_mean:.3f} ± {b_std:.3f}")
    print(f"Recall@{args.k} (Rewritten-{args.rewriter}): {r_mean:.3f} ± {r_std:.3f}")
    print(f"Set Overlap (Jaccard): {j_mean:.3f} ± {j_std:.3f}")
    print("Per-item deltas:")
    for i, (b, rr) in enumerate(zip(base_scores, rew_scores)):
        print(f"  {i:02d}  Δ={rr-b:+.3f}  base={b:.3f} -> rew={rr:.3f}")

if __name__ == "__main__":
    main()
