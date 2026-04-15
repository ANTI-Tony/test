#!/bin/bash
# =============================================================
# run_all.sh
# 一键运行全部三步feasibility实验
# 在RunPod上：bash run_all.sh
# 总时间：约5小时  总成本：约$8
# =============================================================

set -e
cd "$(dirname "$0")"

RESULTS_DIR="./results"
mkdir -p "$RESULTS_DIR"

LOG="$RESULTS_DIR/run_all.log"

log() {
    echo "[$(date '+%H:%M:%S')] $1" | tee -a "$LOG"
}

# ── 检查环境 ──────────────────────────────────────────────
log "检查ALFWorld环境..."
python3 alfworld_env.py || {
    log "❌ ALFWorld环境有问题，请先运行 bash setup.sh"
    exit 1
}
log "✅ ALFWorld环境正常"

# ── Step 1 ──────────────────────────────────────────────
log "===== Step 1: GRPO without SFT (预期崩溃) ====="
python3 step1_grpo_no_sft.py \
    --model "Qwen/Qwen3-1.7B" \
    --num_episodes 50 \
    --max_turns 10 \
    --save_dir "$RESULTS_DIR/step1_grpo_nosft" \
    2>&1 | tee -a "$LOG"

log "Step 1 完成。查看结果："
cat "$RESULTS_DIR/step1_grpo_nosft/analysis.json"

# ── 决策点 ──────────────────────────────────────────────
log ""
log "⚠ 如果Step1已经有学习信号（outcome > 0.1），说明Qwen3-1.7B不崩溃"
log "  这时候需要换更难的设置或更多episode"
log ""

# ── Step 2 ──────────────────────────────────────────────
log "===== Step 2: SFT初始化 + GRPO ====="
python3 step2_sft_then_grpo.py \
    --model "Qwen/Qwen3-1.7B" \
    --sft_episodes 30 \
    --rl_episodes 50 \
    --save_dir "$RESULTS_DIR/step2_sft_grpo" \
    2>&1 | tee -a "$LOG"

log "Step 2 完成。查看结果："
cat "$RESULTS_DIR/step2_sft_grpo/analysis.json"

# ── Step 3 ──────────────────────────────────────────────
log "===== Step 3: SFT + Entropy Smoothing ====="
python3 step3_sft_entropy.py \
    --model "Qwen/Qwen3-1.7B" \
    --sft_episodes 30 \
    --rl_episodes 50 \
    --entropy_lambda 0.01 \
    --entropy_delta 0.1 \
    --save_dir "$RESULTS_DIR/step3_sft_entropy" \
    2>&1 | tee -a "$LOG"

log "Step 3 完成。查看结果："
cat "$RESULTS_DIR/step3_sft_entropy/analysis.json"

# ── 综合对比 ──────────────────────────────────────────────
log "===== 综合对比与决策 ====="
python3 compare_results.py 2>&1 | tee -a "$LOG"

log ""
log "======================================"
log "  所有实验完成！"
log "  完整日志：$LOG"
log "  综合结论：$RESULTS_DIR/feasibility_conclusion.json"
log "======================================"
