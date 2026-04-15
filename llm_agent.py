"""
llm_agent.py

用Qwen3-1.7B（或其他模型）在ALFWorld里生成action。
支持：thinking mode开关，返回log_probs和entropy用于分析
"""

import re
import math
import random
import logging
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an AI agent completing household tasks in a text-based environment.
At each step, read the observation and choose ONE action from the admissible commands.
Respond with exactly: Action: <your chosen action>
Keep your response concise."""


def build_messages(task: str, history: List[Dict], obs: str, cmds: List[str]) -> List[Dict]:
    """构建对话历史"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    cmd_text = "\n".join(f"- {c}" for c in cmds[:15])  # 最多显示15个命令
    first_msg = f"Task: {task}\n\nObservation: {obs}\n\nAvailable actions:\n{cmd_text}"
    messages.append({"role": "user", "content": first_msg})

    for turn in history:
        messages.append({"role": "assistant", "content": f"Action: {turn['action']}"})
        cmd_text = "\n".join(f"- {c}" for c in turn["cmds"][:15])
        messages.append({
            "role": "user",
            "content": f"Observation: {turn['obs']}\n\nAvailable actions:\n{cmd_text}"
        })

    return messages


def parse_action(text: str, cmds: List[str]) -> str:
    """从生成文本中提取action，匹配admissible commands"""
    # 移除thinking标签
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # 提取Action:后面的内容
    for line in text.split("\n"):
        line = line.strip()
        if line.lower().startswith("action:"):
            candidate = line[7:].strip()
            # 精确匹配
            if candidate in cmds:
                return candidate
            # 模糊匹配
            for cmd in cmds:
                if candidate.lower() in cmd.lower() or cmd.lower() in candidate.lower():
                    return cmd

    # fallback：随机选
    logger.debug(f"Action解析失败，随机选择。原文: {text[:80]}")
    return random.choice(cmds) if cmds else "look"


class LLMAgent:
    """
    基于transformers的LLM agent
    支持thinking mode，记录entropy
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-1.7B",
        thinking_mode: bool = False,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        cache_dir: str = "/workspace/models",
        device: str = "cuda",
    ):
        self.model_name   = model_name
        self.thinking_mode = thinking_mode
        self.max_new_tokens = max_new_tokens
        self.temperature  = temperature
        self.device       = device

        logger.info(f"加载模型: {model_name}  thinking={thinking_mode}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, cache_dir=cache_dir
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            cache_dir=cache_dir,
        )
        self.model.eval()
        logger.info("模型加载完成")

    @torch.no_grad()
    def act(
        self,
        messages: List[Dict],
        cmds: List[str],
    ) -> Tuple[str, float, float, int]:
        """
        生成action
        返回: (action, mean_log_prob, mean_entropy, thinking_token_count)
        """
        # 构建prompt
        try:
            if self.thinking_mode:
                text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
            else:
                text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
        except TypeError:
            # 旧版transformers不支持enable_thinking参数
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            if self.thinking_mode:
                text += "<think>\n"

        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        input_len = inputs.input_ids.shape[1]

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=(self.temperature > 0),
            temperature=self.temperature if self.temperature > 0 else 1.0,
            top_p=0.9,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        generated_ids = outputs.sequences[0][input_len:]
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)

        # 计算log_prob 和 entropy
        log_probs_list = []
        entropies_list = []
        for i, score in enumerate(outputs.scores):
            if i >= len(generated_ids):
                break
            probs    = F.softmax(score[0], dim=-1)
            log_prob = F.log_softmax(score[0], dim=-1)
            tok_id   = generated_ids[i].item()

            log_probs_list.append(log_prob[tok_id].item())
            entropy = -(probs * log_prob).sum().item()
            entropies_list.append(entropy)

        mean_log_prob = sum(log_probs_list) / len(log_probs_list) if log_probs_list else 0.0
        mean_entropy  = sum(entropies_list) / len(entropies_list) if entropies_list else 0.0

        # 统计thinking tokens
        thinking_count = 0
        if "<think>" in generated_text and "</think>" in generated_text:
            m = re.search(r"<think>(.*?)</think>", generated_text, re.DOTALL)
            if m:
                thinking_count = len(self.tokenizer.encode(m.group(1)))

        action = parse_action(generated_text, cmds)
        return action, mean_log_prob, mean_entropy, thinking_count

    def rollout_episode(
        self,
        env,                # ALFWorldEnv
        max_turns: int = 10,
    ) -> Dict:
        """
        完整的一个episode rollout
        返回包含所有turn数据的字典
        """
        obs, cmds = env.reset()
        task = obs.split("\n")[0]  # 第一行通常是任务描述
        history = []

        trajectory = {
            "task":          task,
            "turns":         [],
            "outcome":       0.0,
            "done":          False,
            "total_turns":   0,
            "thinking_tokens": [],
            "entropies":     [],
            "log_probs":     [],
        }

        for t in range(max_turns):
            messages = build_messages(task, history, obs, cmds)
            action, lp, ent, think_tok = self.act(messages, cmds)

            next_obs, reward, done, next_cmds = env.step(action)

            trajectory["turns"].append({
                "obs": obs, "action": action,
                "reward": reward, "done": done,
            })
            trajectory["entropies"].append(ent)
            trajectory["log_probs"].append(lp)
            trajectory["thinking_tokens"].append(think_tok)

            history.append({"action": action, "obs": next_obs, "cmds": next_cmds})
            obs, cmds = next_obs, next_cmds

            if done:
                trajectory["outcome"] = max(reward, 0.0)
                trajectory["done"] = True
                break

        trajectory["total_turns"] = len(trajectory["turns"])
        return trajectory
