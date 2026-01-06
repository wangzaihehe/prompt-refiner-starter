from transformers import T5ForConditionalGeneration, T5Tokenizer
from peft import PeftModel
import argparse
import os

# Merge LoRA adapter into base flan-t5-small (or other) model weights.
# Example:
# python src/merge_adapters.py --model_dir artifacts/flan_t5_lora_5k --base_model google/flan-t5-small --out_dir artifacts/flan_t5_lora_5k_merged

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True, help="LoRA adapter 模型路径")
    parser.add_argument("--base_model", type=str, required=True, help="原始基础模型，如 google/flan-t5-small")
    parser.add_argument("--out_dir", type=str, default="", help="合并后模型保存路径")
    args = parser.parse_args()

    # 默认输出目录
    if not args.out_dir:
        args.out_dir = args.model_dir + "_merged"
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[load] base model: {args.base_model}")
    base_model = T5ForConditionalGeneration.from_pretrained(args.base_model)

    print(f"[load] LoRA adapter from: {args.model_dir}")
    model = PeftModel.from_pretrained(base_model, args.model_dir)

    print("[merge] merging LoRA into base model weights...")
    model = model.merge_and_unload()

    print(f"[save] saving merged model to: {args.out_dir}")
    model.save_pretrained(args.out_dir)

    # 保存 tokenizer
    tokenizer = T5Tokenizer.from_pretrained(args.base_model)
    tokenizer.save_pretrained(args.out_dir)

    print("[done] merged model saved.")

if __name__ == "__main__":
    main()
