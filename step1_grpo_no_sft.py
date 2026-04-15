"""
step1_grpo_no_sft.py

Step 1：GRPO on Qwen3-1.7B (thinking ON)，不做任何SFT初始化
预期结果：崩溃，reward几乎不动，entropy震荡或collapse

运行：python step1_grpo_no_sft.py
时间：约1.5小时（50个episode × Qwen3-1.7B）
成本：约$2
"""

import os, json, time, logging, argparse
from pathlib import Path

import torch
import numpy as np
from torch.optim import AdamW

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── GRPO advantage (token-level, 整条轨迹共享一个advantage) ──
def compute_grpo_advantages(outcomes: list) -> list:
    """
    标准GRPO：用trajectory-level outcome计算advantage
    所有token共享同一个值（这是Turn-PPO指出的问题所在）
    """
    rewards = np.array(outcomes, dtype=float)
    mean, std = rewards.mean(), rewards.std() + 1e-8
    return ((rewards - mean) / std).tolist()


def run_step1(
    model_name: str = "Qwen/Qwen3-1.7B",
    num_episodes: int = 50,
    max_turns: int = 10,
    lr: float = 1e-6,
    save_dir: str = "./results/step1_grpo_nosft",
):
    from alfworld_env import ALFWorldEnv
    from llm_agent import LLMAgent

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    logger.info("=" * 60)
    logger.info("Step 1: GRPO on Qwen3-1.7B thinking=ON, no SFT")
    logger.info("预期：训练崩溃或reward无提升")
    logger.info("=" * 60)

    env   = ALFWorldEnv()
    agent = LLMAgent(model_name=model_name, thinking_mode=True)
    opt   = AdamW(agent.model.parameters(), lr=lr)

    records = []
    start   = time.time()

    for ep in range(num_episodes):
        agent.model.eval()

        # ── rollout ──
        traj = agent.rollout_episode(env, max_turns=max_turns)

        # ── GRPO: 用单条轨迹的outcome作为reward（简化版，实际GRPO需要G条） ──
        # 这里简化为单步policy gradient，足以观察训练动态
        outcome = traj["outcome"]

        # 只在有梯度时才更新（outcome>0 或 <0 才有信号）
        if traj["log_probs"]:
            agent.model.train()
            opt.zero_grad()

            # 把所有token的log_prob加起来，乘以advantage
            # 这是最简单的REINFORCE，等价于GRPO当G=1
            avg_lp = torch.tensor(
                float(np.mean(traj["log_probs"])),
                requires_grad=True, device="cuda"
            )

            # outcome 归一化（简化，没有group baseline）
            adv = outcome  # 直接用outcome，没有baseline（会造成高方差）
            loss = -avg_lp * adv
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 1.0)
            opt.step()

        record = {
            "episode":         ep,
            "outcome":         traj["outcome"],
            "done":            traj["done"],
            "total_turns":     traj["total_turns"],
            "mean_entropy":    float(np.mean(traj["entropies"])) if traj["entropies"] else 0,
            "mean_log_prob":   float(np.mean(traj["log_probs"])) if traj["log_probs"] else 0,
            "mean_thinking_tokens": float(np.mean(traj["thinking_tokens"])) if traj["thinking_tokens"] else 0,
            "elapsed_min":     (time.time() - start) / 60,
        }
        records.append(record)

        if ep % 5 == 0 or ep < 5:
            logger.info(
                f"EP {ep:3d} | outcome={record['outcome']:.2f} "
                f"| entropy={record['mean_entropy']:.3f} "
                f"| think_tok={record['mean_thinking_tokens']:.0f} "
                f"| turns={record['total_turns']} "
                f"| {record['elapsed_min']:.1f}min"
            )

        # 保存
        with open(f"{save_dir}/records.json", "w") as f:
            json.dump(records, f, indent=2)

    # ── 分析 ──
    analyze(records, save_dir, label="GRPO_no_SFT")
    env.close()
    return records


def analyze(records, save_dir, label):
    outcomes  = [r["outcome"] for r in records]
    entropies = [r["mean_entropy"] for r in records]
    think_tok = [r["mean_thinking_tokens"] for r in records]

    first10 = np.mean(outcomes[:10])
    last10  = np.mean(outcomes[-10:])
    ent_var = np.var(entropies)

    result = {
        "label":         label,
        "first10_outcome": first10,
        "last10_outcome":  last10,
        "outcome_delta":   last10 - first10,
        "entropy_variance": ent_var,
        "mean_thinking_tokens": np.mean(think_tok),
        "success_rate":  np.mean([r["done"] for r in records]),
    }

    print("\n" + "=" * 60)
    print(f"  {label} 分析结果")
    print("=" * 60)
    print(f"  初始outcome (前10ep):  {first10:.4f}")
    print(f"  最终outcome (后10ep):  {last10:.4f}")
    print(f"  变化:                  {last10-first10:+.4f}")
    print(f"  Entropy方差:           {ent_var:.4f}")
    print(f"  平均thinking tokens:   {np.mean(think_tok):.0f}")
    print(f"  整体success rate:      {result['success_rate']:.3f}")

    if last10 < 0.05 and abs(last10 - first10) < 0.02:
        verdict = "⚠ COLLAPSED: reward无变化，训练无效"
    elif ent_var > 0.3:
        verdict = "⚠ UNSTABLE: entropy剧烈震荡"
    elif last10 > first10 + 0.05:
        verdict = "✓ LEARNING: 有学习信号"
    else:
        verdict = "? 边界情况，需要更多episode"

    print(f"  判断: {verdict}")
    print("=" * 60)

    result["verdict"] = verdict
    with open(f"{save_dir}/analysis.json", "w") as f:
        json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",        default="Qwen/Qwen3-1.7B")
    parser.add_argument("--num_episodes", type=int, default=50)
    parser.add_argument("--max_turns",    type=int, default=10)
    parser.add_argument("--save_dir",     default="./results/step1_grpo_nosft")
    args = parser.parse_args()

    run_step1(
        model_name   = args.model,
        num_episodes = args.num_episodes,
        max_turns    = args.max_turns,
        save_dir     = args.save_dir,
    )
