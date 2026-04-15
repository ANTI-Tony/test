#!/bin/bash
# =============================================================
# quick_test.sh
# 快速测试脚本 - 5分钟内验证整个流程能跑起来
# 在正式跑 run_all.sh 之前先跑这个
# =============================================================

set -e
cd "$(dirname "$0")"

echo "===== 快速环境测试 (5分钟) ====="

echo ""
echo "1. 测试ALFWorld环境..."
python3 alfworld_env.py
echo "   ✅ ALFWorld OK"

echo ""
echo "2. 测试LLM Agent（只跑1个episode，不训练）..."
python3 - <<'PYEOF'
from alfworld_env import ALFWorldEnv
from llm_agent import LLMAgent
import json

env   = ALFWorldEnv()
agent = LLMAgent(
    model_name="Qwen/Qwen3-1.7B",
    thinking_mode=True,
    max_new_tokens=200,  # 测试时少一点
)

print("  模型加载成功，开始rollout...")
traj = agent.rollout_episode(env, max_turns=3)

print(f"  Task: {traj['task'][:60]}...")
print(f"  Turns: {traj['total_turns']}")
print(f"  Outcome: {traj['outcome']}")
print(f"  Thinking tokens (avg): {sum(traj['thinking_tokens'])/max(1,len(traj['thinking_tokens'])):.0f}")
print(f"  Entropy (avg): {sum(traj['entropies'])/max(1,len(traj['entropies'])):.3f}")
print(f"  Actions: {traj['turns'][0]['action'] if traj['turns'] else 'none'}")

env.close()
print("  ✅ LLM Agent OK")
PYEOF

echo ""
echo "===== 测试通过，可以运行 bash run_all.sh ====="
echo ""
echo "预计时间和成本："
echo "  run_all.sh 总时间：约5小时"
echo "  A100 80GB成本：约 \$8"
echo ""
echo "建议在tmux里跑，防止断连："
echo "  tmux new -s terpo"
echo "  bash run_all.sh"
echo "  （Ctrl+B, D 分离session）"
