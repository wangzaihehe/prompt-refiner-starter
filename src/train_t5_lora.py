from __future__ import annotations
import argparse, json, os, re, math, numpy as np, torch
from datasets import Dataset
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    set_seed
)
from peft import LoraConfig, get_peft_model

# -------------------- Data Cleaning Helpers --------------------
FILLER_TOKENS = re.compile(r"\b(help|pls|please|asap|quick|quickly|info|information|details?|tl;?dr)\b", re.I)
DIRECTIVE_VERBS = re.compile(r"^(retrieve|return|surface|find|fetch)\b", re.I)
WHITESPACE = re.compile(r"\s+")


def clean_optimized(text: str, max_len: int = 220) -> str:
    """Heuristic clean-up of target (optimized) prompt.
    Steps:
      1. Normalize whitespace
      2. Remove filler tokens
      3. Split into sentence-like chunks
      4. Drop duplicate / near-duplicate directive lines
      5. Keep first directive-style line, merge unique content lines
      6. Truncate to max_len characters (soft)
    """
    t = text.strip()
    if not t:
        return t
    t = WHITESPACE.sub(" ", t)
    # Remove obvious filler tokens (case-insensitive)
    t = FILLER_TOKENS.sub("", t)
    # Split by sentence delimiters / newlines
    parts = re.split(r"[\n;.]+", t)
    cleaned = []
    seen_sig = set()
    kept_directive = False
    for p in parts:
        p = p.strip(" -,:\t")
        if not p:
            continue
        # Normalize signature for dedupe
        sig = re.sub(r"[^a-z0-9]+", " ", p.lower()).strip()
        if not sig or sig in seen_sig:
            continue
        # Collapse multiple directive lines (Retrieve/Return/...)
        if DIRECTIVE_VERBS.match(p):
            if kept_directive:
                continue
            kept_directive = True
            # Unify wording
            p = DIRECTIVE_VERBS.sub("Rewrite", p, count=1)
        seen_sig.add(sig)
        cleaned.append(p)
    if not cleaned:
        return text.strip()
    out = ". ".join(cleaned)
    out = re.sub(r"\s+", " ", out).strip()
    if len(out) > max_len:
        # Soft truncate at last period before limit
        cut = out[:max_len]
        last_dot = cut.rfind('.')
        if last_dot > 50:
            out = cut[:last_dot+1]
        else:
            out = cut
    return out

# -------------------- Data Loading Helpers --------------------

def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def load_file(path: str, add_domain: bool, instruction: str):
    """Return list of {input_text, target_text} for a single JSONL file."""
    rows = []
    for row in read_jsonl(path):
        src = row["original"].strip()
        tgt = row["optimized"].strip()
        if add_domain and row.get("domain"):
            src = f"domain: {row['domain']} \nquery: {src}"
        if instruction:
            src = instruction + "\n" + src
        rows.append({"input_text": src, "target_text": tgt})
    return rows

# -------------------- Main --------------------

def main():
    parser = argparse.ArgumentParser()
    # Dataset sources
    parser.add_argument("--dataset_dir", type=str, default="data/prompt-rewrite-law-tech-med-v3-5k", help="目录下需包含 train.jsonl dev.jsonl test.jsonl")
    parser.add_argument("--train_file", type=str, default="", help="可显式指定训练文件 (覆盖 dataset_dir)；JSONL")
    parser.add_argument("--dev_file", type=str, default="", help="验证集文件 (可选)；若缺失使用 train 切分")
    parser.add_argument("--test_file", type=str, default="", help="测试集文件 (可选)")
    # Model / output
    parser.add_argument("--model", type=str, default="google/flan-t5-small")
    parser.add_argument("--output_dir", type=str, default="artifacts/t5_lora_5k")
    # Training hyperparams
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--save_total_limit", type=int, default=3)
    # Sequence lengths
    parser.add_argument("--max_source_len", type=int, default=128)
    parser.add_argument("--max_target_len", type=int, default=160)
    # Formatting
    parser.add_argument("--add_domain", action="store_true", help="在输入前面加 domain: ...")
    parser.add_argument("--instruction", type=str, default="Rewrite the user query into a concise, retrieval-optimized prompt avoiding questions or fluff.")
    # LoRA config
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", type=str, default="q,k,v,o", help="逗号分隔的模块名片段 (T5 常用 q,k,v,o)")
    # Metrics / smoothing
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--gen_max_new_tokens", type=int, default=64, help="验证/预测时生成的最大新 token 数")
    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--eval_steps", type=int, default=0, help=">0 时按 steps eval")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    # Cleaning
    parser.add_argument("--clean_targets", action="store_true", help="清洗 optimized 目标文本，去冗余模板/重复句")
    # Device
    parser.add_argument("--device", type=str, default="auto", choices=["auto","mps","cuda","cpu"], help="训练设备选择，auto 优先 mps>cuda>cpu")
    args = parser.parse_args()

    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    # -------------------- Build file paths --------------------
    if args.train_file:
        train_path = args.train_file
    else:
        train_path = os.path.join(args.dataset_dir, "train.jsonl")
    dev_path = args.dev_file or os.path.join(args.dataset_dir, "dev.jsonl")
    test_path = args.test_file or os.path.join(args.dataset_dir, "test.jsonl")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"找不到训练文件: {train_path}")

    # -------------------- Load data --------------------
    train_rows = load_file(train_path, args.add_domain, args.instruction)
    if os.path.exists(dev_path):
        dev_rows = load_file(dev_path, args.add_domain, args.instruction)
    else:
        dev_rows = []
    if os.path.exists(test_path):
        test_rows = load_file(test_path, args.add_domain, args.instruction)
    else:
        test_rows = []

    # 可选：清洗目标
    if args.clean_targets:
        def apply_clean(rows):
            for r in rows:
                r["target_text"] = clean_optimized(r["target_text"])
            return rows
        train_rows = apply_clean(train_rows)
        dev_rows = apply_clean(dev_rows)
        test_rows = apply_clean(test_rows)
        print("[clean] applied target text cleaning")

    # 若无 dev, 则从 train 切一部分
    if not dev_rows:
        split_ratio = 0.02 if len(train_rows) > 1000 else 0.1
        cut = max(1, int(len(train_rows) * split_ratio))
        dev_rows = train_rows[:cut]
        train_rows = train_rows[cut:]
        print(f"[info] 未提供 dev.jsonl, 从训练集中切 {cut} 条做验证")

    print(f"[data] train={len(train_rows)} dev={len(dev_rows)} test={len(test_rows)}")

    # -------------------- Device Select --------------------
    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    else:
        device = args.device
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    print(f"[device] using {device}")

    ds_dict = {"train": Dataset.from_list(train_rows), "dev": Dataset.from_list(dev_rows)}
    if test_rows:
        ds_dict["test"] = Dataset.from_list(test_rows)

    # -------------------- Tokenizer / Model --------------------
    tok = T5Tokenizer.from_pretrained(args.model)
    model = T5ForConditionalGeneration.from_pretrained(args.model)
    model.config.use_cache = False  # 为了 gradient checkpointing / 训练稳定性

    # -------------------- LoRA --------------------
    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    lconf = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules
    )
    model = get_peft_model(model, lconf)
    model.to(device)

    # -------------------- Tokenize function --------------------
    max_src = args.max_source_len
    max_tgt = args.max_target_len

    def tok_fn(batch):
        model_in = tok(batch["input_text"], max_length=max_src, truncation=True, padding=False)
        with tok.as_target_tokenizer():
            labels = tok(batch["target_text"], max_length=max_tgt, truncation=True, padding=False)
        model_in["labels"] = labels["input_ids"]
        return model_in

    remove_cols = ds_dict["train"].column_names
    ds_tok = {k: v.map(tok_fn, batched=True, remove_columns=remove_cols) for k, v in ds_dict.items()}

    collator = DataCollatorForSeq2Seq(tok, model=model)

    # 评估策略
    if args.eval_steps > 0:
        eval_strategy = "steps"
        eval_steps = args.eval_steps
        save_strategy = "steps"
        save_steps = args.eval_steps
    else:
        eval_strategy = "epoch"
        eval_steps = None
        save_strategy = "epoch"
        save_steps = None

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        eval_strategy=eval_strategy,
        save_strategy=save_strategy,
        logging_steps=args.logging_steps,
        save_total_limit=args.save_total_limit,
        fp16=False,
        report_to=[],
        eval_steps=eval_steps,
        save_steps=save_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        label_smoothing_factor=args.label_smoothing,
        predict_with_generate=True,
        generation_max_length=args.gen_max_new_tokens,
    )

    # -------------------- Metrics --------------------
    def lcs(a: list[int], b: list[int]) -> int:
        # Longest common subsequence length (for ROUGE-L)
        la, lb = len(a), len(b)
        dp = [0]*(lb+1)
        for i in range(1, la+1):
            prev = 0
            for j in range(1, lb+1):
                cur = dp[j]
                if a[i-1] == b[j-1]:
                    dp[j] = prev + 1
                else:
                    dp[j] = max(dp[j], dp[j-1])
                prev = cur
        return dp[-1]

    def distinct_ngram(tokens_list, n=2):
        total = 0
        uniq = set()
        for toks in tokens_list:
            for i in range(len(toks)-n+1):
                ngram = tuple(toks[i:i+n])
                uniq.add(ngram)
                total += 1
        return len(uniq)/total if total>0 else 0.0

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        # unwrap tuple
        if isinstance(preds, tuple):
            preds = preds[0]
        # convert to list for safe iteration
        preds_list = preds.tolist() if hasattr(preds, 'tolist') else preds
        cleaned_pred_ids = []
        for seq in preds_list:
            # unwrap nested beams [[...]] -> [...]
            while seq and isinstance(seq[0], (list, tuple)):
                seq = seq[0]
            cleaned_pred_ids.append(seq)
        # labels
        label_ids = labels
        if hasattr(label_ids, 'tolist'):
            label_ids = label_ids.tolist()
        cleaned_label_ids = []
        for seq in label_ids:
            while seq and isinstance(seq[0], (list, tuple)):
                seq = seq[0]
            cleaned_label_ids.append(seq)
        # decode
        # Filter invalid token IDs before decoding
        vocab_size = tok.vocab_size
        pred_texts = []
        for ids in cleaned_pred_ids:
            valid_ids = [id for id in ids if 0 <= id < vocab_size]
            if valid_ids:
                pred_texts.append(tok.decode(valid_ids, skip_special_tokens=True))
            else:
                pred_texts.append("")
                
        pad = tok.pad_token_id
        label_texts = []
        for ids in cleaned_label_ids:
            ids_clean = [pad if t == -100 else t for t in ids]
            valid_ids = [id for id in ids_clean if 0 <= id < vocab_size]
            if valid_ids:
                label_texts.append(tok.decode(valid_ids, skip_special_tokens=True))
            else:
                label_texts.append("")
        # tokenize again for metrics
        pred_tok = [tok.encode(t, add_special_tokens=False) for t in pred_texts]
        label_tok = [tok.encode(t, add_special_tokens=False) for t in label_texts]
        rouge_l_f, lengths_pred, lengths_label = [], [], []
        for p_ids, g_ids in zip(pred_tok, label_tok):
            if not g_ids:
                continue
            lcs_len = lcs(p_ids, g_ids)
            prec = lcs_len/len(p_ids) if p_ids else 0
            rec = lcs_len/len(g_ids) if g_ids else 0
            f = (2*prec*rec/(prec+rec)) if prec+rec>0 else 0
            rouge_l_f.append(f)
            lengths_pred.append(len(p_ids))
            lengths_label.append(len(g_ids))
        distinct2 = distinct_ngram(pred_tok, n=2)
        return {
            "rougeL_f": float(np.mean(rouge_l_f)) if rouge_l_f else 0.0,
            "pred_len_avg": float(np.mean(lengths_pred)) if lengths_pred else 0.0,
            "label_len_avg": float(np.mean(lengths_label)) if lengths_label else 0.0,
            "distinct2": distinct2,
        }

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok["train"],
        eval_dataset=ds_tok["dev"],
        data_collator=collator,
        tokenizer=tok,
        compute_metrics=compute_metrics,
    )

    print("[start] training...")
    # 尝试从最新checkpoint继续训练
    last_checkpoint = None
    if os.path.exists(args.output_dir):
        checkpoints = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
        if checkpoints:
            last_checkpoint = os.path.join(args.output_dir, sorted(checkpoints, key=lambda x: int(x.split("-")[1]))[-1])
            print(f"[resume] Found checkpoint {last_checkpoint}")
    
    trainer.train(resume_from_checkpoint=last_checkpoint)

    print("[save] saving adapter + tokenizer ...")
    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    print(f"Saved LoRA-tuned T5 to {args.output_dir}")

if __name__ == "__main__":
    main()
