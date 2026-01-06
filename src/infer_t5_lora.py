# src/infer_t5_lora.py
from __future__ import annotations
import argparse, json, os, random, re
from typing import List, Dict

import torch
from transformers import AutoModelForSeq2SeqLM, T5Tokenizer

try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except Exception:
    PEFT_AVAILABLE = False

# ---- MPS / 环境 ----
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


# ---------------- I/O ----------------
def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pick_samples(rows: List[Dict], domains: List[str], n_per_domain: int, seed: int = 42) -> List[Dict]:
    random.seed(seed)
    out = []
    for d in domains:
        cand = [r for r in rows if r.get("domain") == d]
        random.shuffle(cand)
        out.extend(cand[:n_per_domain])
    return out


# ---------------- 模型加载 ----------------
def load_model_and_tokenizer(model_dir: str, base_model: str | None):
    """
    - 分词器：优先从 model_dir 取；失败再退到 base / flan-t5-small；统一 legacy=True
    - 模型：先试直接加载完整模型；失败则按 LoRA 适配器 + base_model 方式加载
    """
    tok = None
    # 先尝试用合并模型目录的 tokenizer
    try:
        tok = T5Tokenizer.from_pretrained(model_dir, legacy=True)
    except Exception:
        pass

    # 如果还没有，退到 base_model 或 flan-t5-small
    if tok is None:
        tok_from = base_model if base_model else "google/flan-t5-small"
        tok = T5Tokenizer.from_pretrained(tok_from, legacy=True)

    # 模型
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
        return model.to(DEVICE).eval(), tok
    except Exception:
        if not PEFT_AVAILABLE:
            raise RuntimeError("检测到这是 LoRA 适配器目录，但当前环境未安装 peft。请 `pip install peft` 或改用合并后模型目录。")
        if not base_model:
            raise RuntimeError("检测到 LoRA 适配器目录，请提供 --base_model（如 google/flan-t5-small）。")
        base = AutoModelForSeq2SeqLM.from_pretrained(base_model)
        model = PeftModel.from_pretrained(base, model_dir)
        return model.to(DEVICE).eval(), tok


# ---------------- 轻清洗（把政策话术 → 关键词; 约束） ----------------
STOP_PHRASES = [
    r"\bretrieve\b", r"\breturn\b", r"\bprefer\b", r"\bprioriti[sz]e\b",
    r"\bavoid\b", r"\binclude\b", r"\bfocus on\b", r"\bprovide\b",
    r"\brank\b", r"\bsurface\b", r"\bdownrank\b", r"\bregulatory\b",
    r"\bauthoritative\b", r"\bsources?\b", r"\bguidance\b", r"\binfo(rmation)?\b",
    r"\bdetails?\b", r"\bquick\b", r"\bhelp\b",
]

REMAP = [
    (r"\b(us)\b", "US"),
    (r"\bgdpr\b", "GDPR"),
    (r"\bk8s\b", "Kubernetes"),
    (r"\brops?\b", "RoPA"),
]


def postprocess(s: str) -> str:
    t = s.lower()

    # 去 markdown/多余标点/空白
    t = re.sub(r"[\*\_`]+", " ", t)
    t = re.sub(r"[.,;:!?()\[\]]{2,}", ".", t)
    t = re.sub(r"\s+", " ", t).strip()

    # 去政策动词
    for p in STOP_PHRASES:
        t = re.sub(p, "", t)

    # 术语修正
    for pat, rep in REMAP:
        t = re.sub(pat, rep, t, flags=re.I)

    # 拆分为“片段”并去重
    parts = re.split(r"[.;]", t)
    parts = [w.strip(" ,.-") for w in parts if w.strip()]
    seen, out = set(), []
    for p in parts:
        if p and p not in seen and len(p) > 2:
            seen.add(p)
            out.append(p)

    t = "; ".join(out)
    # 太短则回退原文（保持安全）
    if len(t) < 8:
        t = s.strip()
    return t


# ---------------- 生成 ----------------
def generate(model, tok, text: str,
             max_new_tokens=64,
             min_new_tokens=8,
             repetition_penalty=1.6,
             no_repeat_ngram_size=6,
             length_penalty=0.8,
             num_beams=1,
             do_sample=False):
    x = tok(text, return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
    with torch.no_grad():
        y = model.generate(
            **x,
            do_sample=do_sample,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty,
            eos_token_id=tok.eos_token_id,
        )
    return tok.decode(y[0], skip_special_tokens=True)


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, default="artifacts/flan_t5_lora_5k_qkvo_merged",
                    help="合并后的完整模型目录；若为 LoRA 适配器目录需配合 --base_model")
    ap.add_argument("--base_model", type=str, default=None,
                    help="若 --model_dir 是 LoRA 适配器目录，提供底模名，如 google/flan-t5-small")
    ap.add_argument("--pairs_path", type=str, default="data/prompt-rewrite-law-tech-med-v3-5k/test.jsonl")
    ap.add_argument("--domains", type=str, default="law,tech,medicine")
    ap.add_argument("--n_per_domain", type=int, default=5)
    ap.add_argument("--out_path", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--instruction", type=str,
        default="Rewrite the user query into a concise, retrieval-optimized prompt avoiding questions or fluff.")
    ap.add_argument("--print_input", action="store_true")
    ap.add_argument("--no_postprocess", action="store_true", help="禁用输出轻清洗")
    # 可调解码参数
    ap.add_argument("--rep_penalty", type=float, default=1.6)
    ap.add_argument("--no_repeat_ngram", type=int, default=6)
    ap.add_argument("--len_penalty", type=float, default=0.8)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--min_new_tokens", type=int, default=8)
    args = ap.parse_args()

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    rows = read_jsonl(args.pairs_path)
    samples = pick_samples(rows, domains, args.n_per_domain, seed=args.seed)

    model, tok = load_model_and_tokenizer(args.model_dir, args.base_model)

    results = []
    print(f"\nRunning inference on {len(samples)} samples (domains={domains})\n")
    for i, r in enumerate(samples, 1):
        original = r["original"]
        ref = r.get("optimized", "")

        text = args.instruction + "\n" + original
        if args.print_input and i == 1:
            print(">>> FEED TO MODEL >>>")
            print(text)
            print("<<< END >>>")

        raw = generate(
            model, tok, text,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens,
            repetition_penalty=args.rep_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram,
            length_penalty=args.len_penalty,
            num_beams=1, do_sample=False
        )
        pred = raw if args.no_postprocess else postprocess(raw)

        item = {"domain": r.get("domain"), "original": original, "pred": pred, "ref": ref, "raw": raw}
        results.append(item)

        print(f"[{i}/{len(samples)}] domain={item['domain']}")
        print(f"  original: {original}")
        print(f"  pred    : {pred}")
        if ref:
            print(f"  ref     : {ref}")
        print("-" * 80)

    if args.out_path:
        with open(args.out_path, "w", encoding="utf-8") as f:
            for it in results:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"\nSaved {len(results)} predictions to {args.out_path}\n")


if __name__ == "__main__":
    main()
