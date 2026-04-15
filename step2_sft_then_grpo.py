"""
step2_sft_then_grpo.py

Step 2：先做SFT warmup（用随机成功轨迹的行为克隆），再跑GRPO
目的：检验崩溃是否主要由初始化缺失引起

如果Step2明显好于Step1 → SFT初始化是关键，TERPO的entropy路线价值存疑
如果Step2仍然崩溃 → 算法本身有问题，entropy smoothing有用武之地

运行：python step2_sft_then_grpo.py
时间：约2小时（SFT 0.5h + GRPO 1.5h）
成本：约$3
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


# ─────────────────────────────────────────────
# SFT: 用随机成功轨迹做行为克隆
# ─────────────────────────────────────────────

def collect_sft_data(env, agent, n_episodes: int = 50) -> list:
    """
    收集n个episode，只保留成功的，用作SFT数据
    如果成功轨迹太少，也保留turn reward > 0的轨迹
    """
    logger.info(f"收集SFT数据（最多{n_episodes}个episode）...")
    data = []
    success = 0

    for ep in range(n_episodes):
        traj = agent.rollout_episode(env, max_turns=10)
        if traj["done"] and traj["outcome"] > 0:
            data.append(traj)
            success += 1
        elif ep < 20:  # 前20个episode无论成功与否都加进去（保证有数据）
            data.append(traj)

    logger.info(f"SFT数据：{len(data)}条轨迹，其中成功{success}条")
    return data


def sft_step(model, tokenizer, traj: dict, opt: AdamW, device: str = "cuda") -> float:
    """
    对单条轨迹做行为克隆（SFT）
    训练模型预测expert action
    """
    from llm_agent import build_messages

    model.train()
    total_loss = 0.0
    count = 0

    task    = traj["task"]
    history = []
    obs     = traj["turns"][0]["obs"] if traj["turns"] else ""
    # 重建cmds（从轨迹中无法恢复完整cmds，用action作为单个cmd）

    for turn in traj["turns"]:
        action = turn["action"]
        # 构建messages
        fake_cmds = [action, "look", "go north", "go south"]  # 简化
        messages = build_messages(task, history, obs, fake_cmds)

        # 把action当作target
        target_text = f"Action: {action}"

        # Tokenize整个对话+target
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        full_text = input_text + target_text

        inputs = tokenizer(full_text, return_tensors="pt", truncation=True,
                           max_length=1024).to(device)
        input_only = tokenizer(input_text, return_tensors="pt",
                               truncation=True, max_length=1024).to(device)
        prompt_len = input_only.input_ids.shape[1]

        # 计算NLL loss，只在target部分
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**inputs, labels=inputs.input_ids.clone())
            logits = out.logits[:, prompt_len-1:-1, :]
            labels = inputs.input_ids[:, prompt_len:]
            if labels.shape[1] == 0:
                continue
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=tokenizer.pad_token_id or -100,
            )

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        total_loss += loss.item()
        count += 1

        # 更新history
        history.append({"action": action, "obs": turn["obs"],
                         "cmds": fake_cmds})
        obs = turn["obs"]

    return total_loss / count if count > 0 else 0.0


def run_sft(model, tokenizer, env, agent, n_episodes: int = 30, lr: float = 5e-6):
    """SFT阶段"""
    logger.info("=" * 40)
    logger.info("SFT阶段开始")
    logger.info("=" * 40)

    sft_data = collect_sft_data(env, agent, n_episodes)
    opt = AdamW(model.parameters(), lr=lr)

    losses = []
    for i, traj in enumerate(sft_data):
        loss = sft_step(model, tokenizer, traj, opt)
        losses.append(loss)
        if i % 10 == 0:
            logger.info(f"  SFT {i}/{len(sft_data)}: loss={loss:.4f}")

    logger.info(f"SFT完成，平均loss={np.mean(losses):.4f}")
    return losses


# ─────────────────────────────────────────────
# GRPO阶段（和Step1相同）
# ─────────────────────────────────────────────

def run_grpo(agent, env, num_episodes: int, lr: float, save_dir: str) -> list:
    """GRPO训练，和Step1相同的算法"""
    opt = AdamW(agent.model.parameters(), lr=lr)
    records = []
    start = time.time()

    for ep in range(num_episodes):
        agent.model.eval()
        traj = agent.rollout_episode(env, max_turns=10)

        outcome = traj["outcome"]
        if traj["log_probs"]:
            agent.model.train()
            opt.zero_grad()
            avg_lp = torch.tensor(
                float(np.mean(traj["log_probs"])),
                requires_grad=True, device="cuda"
            )
            loss = -avg_lp * outcome
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 1.0)
            opt.step()

        record = {
            "episode":       ep,
            "outcome":       traj["outcome"],
            "done":          traj["done"],
            "total_turns":   traj["total_turns"],
            "mean_entropy":  float(np.mean(traj["entropies"])) if traj["entropies"] else 0,
            "mean_log_prob": float(np.mean(traj["log_probs"])) if traj["log_probs"] else 0,
            "mean_thinking_tokens": float(np.mean(traj["thinking_tokens"])) if traj["thinking_tokens"] else 0,
            "elapsed_min":   (time.time() - start) / 60,
        }
        records.append(record)

        if ep % 5 == 0 or ep < 5:
            logger.info(
                f"GRPO EP {ep:3d} | outcome={record['outcome']:.2f} "
                f"| entropy={record['mean_entropy']:.3f} "
                f"| think_tok={record['mean_thinking_tokens']:.0f} "
                f"| turns={record['total_turns']}"
            )

        with open(f"{save_dir}/records.json", "w") as f:
            json.dump(records, f, indent=2)

    return records


def analyze(records, save_dir, label):
    from step1_grpo_no_sft import analyze as _analyze
    return _analyze(records, save_dir, label)


def run_step2(
    model_name:   str = "Qwen/Qwen3-1.7B",
    sft_episodes: int = 30,
    rl_episodes:  int = 50,
    save_dir:     str = "./results/step2_sft_grpo",
):
    from alfworld_env import ALFWorldEnv
    from llm_agent import LLMAgent

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    logger.info("=" * 60)
    logger.info("Step 2: SFT warmup → GRPO on Qwen3-1.7B thinking=ON")
    logger.info(f"  SFT episodes: {sft_episodes}")
    logger.info(f"  RL  episodes: {rl_episodes}")
    logger.info("=" * 60)

    env   = ALFWorldEnv()
    agent = LLMAgent(model_name=model_name, thinking_mode=True)

    # ── Phase 1: SFT ──
    sft_losses = run_sft(agent.model, agent.tokenizer, env, agent,
                         n_episodes=sft_episodes)
    with open(f"{save_dir}/sft_losses.json", "w") as f:
        json.dump(sft_losses, f)

    # ── Phase 2: GRPO (从SFT checkpoint继续) ──
    records = run_grpo(agent, env, num_episodes=rl_episodes,
                       lr=1e-6, save_dir=save_dir)

    analyze(records, save_dir, label="SFT_then_GRPO")
    env.close()
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",        default="Qwen/Qwen3-1.7B")
    parser.add_argument("--sft_episodes", type=int, default=30)
    parser.add_argument("--rl_episodes",  type=int, default=50)
    parser.add_argument("--save_dir",     default="./results/step2_sft_grpo")
    args = parser.parse_args()

    run_step2(
        model_name   = args.model,
        sft_episodes = args.sft_episodes,
        rl_episodes  = args.rl_episodes,
        save_dir     = args.save_dir,
    )
