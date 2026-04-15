"""
step3_sft_entropy.py

Step 3：SFT初始化 + Entropy Smoothing正则化（EPO风格）
目的：在Step2的基础上加entropy regulation，看是否进一步稳定

如果Step3 > Step2 → entropy smoothing有价值，TERPO方向可行
如果Step3 ≈ Step2 → entropy不是关键变量，需要换思路

运行：python step3_sft_entropy.py
时间：约2小时
成本：约$3
"""

import os, json, time, logging, argparse
from pathlib import Path
from collections import deque

import torch
import numpy as np
from torch.optim import AdamW
import torch.nn.functional as F

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


class EntropyTracker:
    """
    Per-turn entropy EMA tracker
    检测entropy collapse并返回正则化loss
    """

    def __init__(self, alpha: float = 0.9, delta: float = 0.1,
                 lam: float = 0.01, max_turns: int = 15):
        self.alpha  = alpha
        self.delta  = delta
        self.lam    = lam
        self.ema    = [None] * max_turns   # per-turn EMA
        self.history = [[] for _ in range(max_turns)]

    def update_and_penalize(self, turn_entropies: list) -> float:
        """
        turn_entropies: [H_0, H_1, ..., H_{T-1}]
        返回: scalar entropy regularization penalty
        """
        penalty = 0.0
        count   = 0

        for t, h in enumerate(turn_entropies):
            if t >= len(self.ema):
                break
            self.history[t].append(h)

            if self.ema[t] is None:
                self.ema[t] = h
                continue

            self.ema[t] = self.alpha * self.ema[t] + (1 - self.alpha) * h

            drop = self.ema[t] - h
            if drop > self.delta:
                penalty += drop
                count   += 1

        if count > 0:
            penalty = self.lam * penalty / count

        return penalty

    def get_stats(self) -> dict:
        return {
            f"ema_turn{t}": v
            for t, v in enumerate(self.ema)
            if v is not None
        }


def run_step3(
    model_name:   str   = "Qwen/Qwen3-1.7B",
    sft_episodes: int   = 30,
    rl_episodes:  int   = 50,
    entropy_lambda: float = 0.01,
    entropy_delta:  float = 0.1,
    save_dir:     str   = "./results/step3_sft_entropy",
):
    from alfworld_env import ALFWorldEnv
    from llm_agent import LLMAgent
    from step2_sft_then_grpo import run_sft
    from step1_grpo_no_sft import analyze

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    logger.info("=" * 60)
    logger.info("Step 3: SFT → GRPO + Entropy Smoothing")
    logger.info(f"  entropy_lambda={entropy_lambda}  delta={entropy_delta}")
    logger.info("=" * 60)

    env     = ALFWorldEnv()
    agent   = LLMAgent(model_name=model_name, thinking_mode=True)
    tracker = EntropyTracker(lam=entropy_lambda, delta=entropy_delta)

    # ── Phase 1: SFT ──
    logger.info("Phase 1: SFT warmup")
    sft_losses = run_sft(agent.model, agent.tokenizer, env, agent,
                         n_episodes=sft_episodes)
    with open(f"{save_dir}/sft_losses.json", "w") as f:
        json.dump(sft_losses, f)

    # ── Phase 2: GRPO + entropy reg ──
    logger.info("Phase 2: GRPO + entropy smoothing")
    opt     = AdamW(agent.model.parameters(), lr=1e-6)
    records = []
    start   = time.time()

    for ep in range(rl_episodes):
        agent.model.eval()
        traj = agent.rollout_episode(env, max_turns=10)

        outcome        = traj["outcome"]
        turn_entropies = traj["entropies"]

        # ── GRPO policy loss + entropy regularization ──
        if traj["log_probs"]:
            agent.model.train()
            opt.zero_grad()

            avg_lp = torch.tensor(
                float(np.mean(traj["log_probs"])),
                requires_grad=True, device="cuda"
            )
            policy_loss = -avg_lp * outcome

            # Entropy smoothing penalty
            entropy_penalty = tracker.update_and_penalize(turn_entropies)
            entropy_penalty_t = torch.tensor(
                entropy_penalty, dtype=torch.float32, device="cuda"
            )

            loss = policy_loss + entropy_penalty_t
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 1.0)
            opt.step()

        else:
            entropy_penalty = 0.0

        record = {
            "episode":         ep,
            "outcome":         traj["outcome"],
            "done":            traj["done"],
            "total_turns":     traj["total_turns"],
            "mean_entropy":    float(np.mean(traj["entropies"])) if traj["entropies"] else 0,
            "mean_log_prob":   float(np.mean(traj["log_probs"])) if traj["log_probs"] else 0,
            "mean_thinking_tokens": float(np.mean(traj["thinking_tokens"])) if traj["thinking_tokens"] else 0,
            "entropy_penalty": float(entropy_penalty),
            "elapsed_min":     (time.time() - start) / 60,
        }
        records.append(record)

        if ep % 5 == 0 or ep < 5:
            logger.info(
                f"EP {ep:3d} | outcome={record['outcome']:.2f} "
                f"| entropy={record['mean_entropy']:.3f} "
                f"| ent_penalty={record['entropy_penalty']:.4f} "
                f"| think_tok={record['mean_thinking_tokens']:.0f}"
            )

        with open(f"{save_dir}/records.json", "w") as f:
            json.dump(records, f, indent=2)

    analyze(records, save_dir, label="SFT_entropy_smoothing")
    env.close()
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",          default="Qwen/Qwen3-1.7B")
    parser.add_argument("--sft_episodes",   type=int,   default=30)
    parser.add_argument("--rl_episodes",    type=int,   default=50)
    parser.add_argument("--entropy_lambda", type=float, default=0.01)
    parser.add_argument("--entropy_delta",  type=float, default=0.1)
    parser.add_argument("--save_dir",       default="./results/step3_sft_entropy")
    args = parser.parse_args()

    run_step3(
        model_name      = args.model,
        sft_episodes    = args.sft_episodes,
        rl_episodes     = args.rl_episodes,
        entropy_lambda  = args.entropy_lambda,
        entropy_delta   = args.entropy_delta,
        save_dir        = args.save_dir,
    )
