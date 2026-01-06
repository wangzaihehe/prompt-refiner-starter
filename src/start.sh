#!/usr/bin/env bash
set -euo pipefail

# 用当前激活的 venv
PY="${PYTHON:-$(which python)}"

# start.sh 所在目录（即 src）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 训练脚本的绝对路径
SCRIPT="${SCRIPT_DIR}/train_t5_lora.py"

# 数据与输出（按你的需求改）
DATA_DIR="${SCRIPT_DIR%/src}/data/prompt-rewrite-law-tech-med-v3-5k"
OUT_DIR="${SCRIPT_DIR%/src}/artifacts/flan_t5_lora_5k_clean"

# 其它超参
EPOCHS=3
BATCH=8
GRAD_ACCUM=2
LR=1e-4
WARMUP=0.03
WEIGHT_DECAY=0.0
MAX_SRC=128
MAX_TGT=160
LOG_STEPS=50

# 指令（和训练脚本参数一致）
INSTR="Rewrite the user query into a concise, retrieval-optimized prompt avoiding questions or fluff."

export PYTORCH_ENABLE_MPS_FALLBACK=1

echo "[info] python: $PY"
echo "[info] script: $SCRIPT"
echo "[info] data:   $DATA_DIR"
echo "[info] out:    $OUT_DIR"

"$PY" "$SCRIPT" \
  --dataset_dir "$DATA_DIR" \
  --model google/flan-t5-small \
  --output_dir "$OUT_DIR" \
  --epochs $EPOCHS \
  --batch $BATCH \
  --grad_accum $GRAD_ACCUM \
  --lr $LR \
  --warmup_ratio $WARMUP \
  --weight_decay $WEIGHT_DECAY \
  --max_source_len $MAX_SRC \
  --max_target_len $MAX_TGT \
  --logging_steps $LOG_STEPS \
  --add_domain \
  --clean_targets \
  --device mps \
  --instruction "$INSTR"
