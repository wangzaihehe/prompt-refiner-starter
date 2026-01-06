# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, numpy as np
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import torch

def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            rows.append(json.loads(line))
    return rows

def cos_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return a @ b.T  # [N, M]

def rank_of_true(sim_row: np.ndarray, true_index: int) -> int:
    # 返回 true_index 在该行相似度降序排序中的名次(1-based)
    order = np.argsort(-sim_row)
    return int(np.where(order==true_index)[0][0]) + 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_path", type=str, default="artifacts/preds_sample.jsonl",
                    help="infer 产生的 JSONL，含 original/pred/ref")
    ap.add_argument("--encoder", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--k", type=int, default=5, help="Top-K 命中指标")
    ap.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    rows = read_jsonl(args.pred_path)
    # 构建语料：用所有 ref 作为文档集合（过滤空）
    docs = [r["ref"].strip() for r in rows if r.get("ref", "").strip()]
    # 对齐：只评测有 ref 的条目
    eval_rows = [r for r in rows if r.get("ref", "").strip()]
    if not eval_rows:
        print("No refs found, cannot run proxy retrieval.")
        return

    model = SentenceTransformer(args.encoder, device=args.device)

    # 编码文档
    doc_emb = model.encode(docs, convert_to_numpy=True, normalize_embeddings=True, batch_size=64)

    # 编码两种查询：原始 vs 重写
    q_orig = [r["original"] for r in eval_rows]
    q_pred = [r["pred"] for r in eval_rows]

    q_orig_emb = model.encode(q_orig, convert_to_numpy=True, normalize_embeddings=True, batch_size=64)
    q_pred_emb = model.encode(q_pred, convert_to_numpy=True, normalize_embeddings=True, batch_size=64)

    # 相似度矩阵
    S_orig = cos_sim(q_orig_emb, doc_emb)  # [N, N_docs]
    S_pred = cos_sim(q_pred_emb, doc_emb)

    # 由于第 i 条的正确“目标文档”就是它自己的 ref，在 docs 里的 index 要对齐
    # 这里我们按 eval_rows 的顺序与 docs 顺序一致（因为都来自 rows 的顺序过滤），因此 true_index = i
    hit_k_orig, hit_k_pred = 0, 0
    mrr_orig, mrr_pred = 0.0, 0.0
    topk = args.k
    for i in range(len(eval_rows)):
        r1 = rank_of_true(S_orig[i], i)
        r2 = rank_of_true(S_pred[i], i)
        if r1 <= topk: hit_k_orig += 1
        if r2 <= topk: hit_k_pred += 1
        mrr_orig += 1.0 / r1
        mrr_pred += 1.0 / r2

    n = len(eval_rows)
    out = {
        "n": n,
        f"hit@{topk}_orig": hit_k_orig / n,
        f"hit@{topk}_pred": hit_k_pred / n,
        "MRR_orig": mrr_orig / n,
        "MRR_pred": mrr_pred / n,
        "encoder": args.encoder,
    }
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
