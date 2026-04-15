"""
compare_results.py

对比三步实验结果，给出论文方向的明确建议

运行：python compare_results.py
"""

import json
import numpy as np
from pathlib import Path


def load(path: str) -> list:
    p = Path(path)
    if not p.exists():
        return []
    with open(p) as f:
        return json.load(f)


def summarize(records: list, label: str) -> dict:
    if not records:
        return {"label": label, "available": False}

    outcomes  = [r["outcome"] for r in records]
    entropies = [r.get("mean_entropy", 0) for r in records]
    think_tok = [r.get("mean_thinking_tokens", 0) for r in records]

    n = len(records)
    split = max(1, n // 5)  # 用后1/5的数据算"最终"性能

    return {
        "label":             label,
        "available":         True,
        "n_episodes":        n,
        "first_outcome":     float(np.mean(outcomes[:split])),
        "last_outcome":      float(np.mean(outcomes[-split:])),
        "delta":             float(np.mean(outcomes[-split:]) - np.mean(outcomes[:split])),
        "success_rate":      float(np.mean([r["done"] for r in records])),
        "entropy_variance":  float(np.var(entropies)),
        "mean_entropy":      float(np.mean(entropies)),
        "mean_think_tokens": float(np.mean(think_tok)),
    }


def decide(s1: dict, s2: dict, s3: dict) -> str:
    """
    根据三步结果给出决策

    决策逻辑：
    - s1: GRPO no SFT  （基准，预期崩溃）
    - s2: SFT + GRPO   （检验SFT的作用）
    - s3: SFT + entropy（检验entropy smoothing的价值）
    """
    if not all(s["available"] for s in [s1, s2, s3]):
        return "数据不完整，请先运行所有三步实验"

    s1_ok = s1["last_outcome"] > 0.05 or s1["delta"] > 0.02
    s2_ok = s2["last_outcome"] > 0.05 or s2["delta"] > 0.02
    s3_ok = s3["last_outcome"] > 0.05 or s3["delta"] > 0.02

    sft_helps     = s2["last_outcome"] - s1["last_outcome"] > 0.03
    entropy_helps = s3["last_outcome"] - s2["last_outcome"] > 0.02

    lines = []

    lines.append("=" * 65)
    lines.append("  TERPO Feasibility 实验结论")
    lines.append("=" * 65)
    lines.append(f"  Step1 GRPO_no_SFT:    outcome={s1['last_outcome']:.3f}  Δ={s1['delta']:+.3f}")
    lines.append(f"  Step2 SFT+GRPO:       outcome={s2['last_outcome']:.3f}  Δ={s2['delta']:+.3f}")
    lines.append(f"  Step3 SFT+Entropy:    outcome={s3['last_outcome']:.3f}  Δ={s3['delta']:+.3f}")
    lines.append("")
    lines.append(f"  SFT初始化的作用:      {'显著 ✓' if sft_helps else '不显著 ✗'}")
    lines.append(f"  Entropy smoothing作用:{'显著 ✓' if entropy_helps else '不显著 ✗'}")
    lines.append("")

    if not s1_ok and s2_ok and entropy_helps:
        verdict = "🟢 路线A可行：SFT+TERPO有效"
        detail  = (
            "  GRPO单独崩溃，SFT初始化改善了训练，entropy smoothing进一步提升。\n"
            "  建议：继续TERPO方向，重点是SFT初始化+entropy smoothing的组合效果。\n"
            "  论文贡献：系统证明Qwen3-thinking需要SFT初始化，并提出entropy regulation\n"
            "  作为进一步稳定的方法。这个发现本身就值得发表。"
        )

    elif not s1_ok and s2_ok and not entropy_helps:
        verdict = "🟡 方向调整：SFT是关键，entropy次要"
        detail  = (
            "  SFT初始化解决了主要问题，entropy smoothing没有额外帮助。\n"
            "  建议路线B：论文聚焦在'Qwen3-thinking在agentic RL中需要SFT初始化'\n"
            "  这个发现，提供系统实验证明，不需要提出新算法。\n"
            "  这类分析论文在ACL Findings/EMNLP是可以发表的。"
        )

    elif not s1_ok and not s2_ok and s3_ok:
        verdict = "🟢 路线A强支持：Entropy smoothing关键"
        detail  = (
            "  GRPO崩溃，SFT帮助有限，但加了entropy smoothing之后显著改善。\n"
            "  这直接支持TERPO的核心机制。\n"
            "  建议：全力推进TERPO，这是最理想的实验结果。"
        )

    elif not s1_ok and not s2_ok and not s3_ok:
        verdict = "🔴 方向失效：所有方法都崩溃"
        detail  = (
            "  三步实验全部失败，说明问题比entropy smoothing更深层。\n"
            "  建议路线C：转为诊断性论文，分析Qwen3-thinking崩溃的根本原因，\n"
            "  参考RAGEN-2的template collapse视角，提出诊断框架而非新算法。\n"
            "  或者换模型：用Qwen2.5-7B作为主要模型，把Qwen3-thinking作为扩展实验。"
        )

    elif s1_ok:
        verdict = "🟡 基准意外有效：GRPO本身就work"
        detail  = (
            "  Qwen3-thinking + GRPO没有崩溃，Turn-PPO论文的结果可能无法复现。\n"
            "  这改变了论文的motivation。建议：测试更难的任务（ScienceWorld），\n"
            "  或者测试更多episode（200+），在更难的设置下找到差异。"
        )

    else:
        verdict = "? 结果不明确"
        detail  = "需要更多episode（建议增加到100+）才能得出结论"

    lines.append(f"  结论：{verdict}")
    lines.append("")
    lines.append(detail)
    lines.append("=" * 65)

    return "\n".join(lines)


if __name__ == "__main__":
    s1 = summarize(load("./results/step1_grpo_nosft/records.json"), "GRPO_no_SFT")
    s2 = summarize(load("./results/step2_sft_grpo/records.json"),  "SFT_GRPO")
    s3 = summarize(load("./results/step3_sft_entropy/records.json"),"SFT_Entropy")

    print(decide(s1, s2, s3))

    # 保存结论
    with open("./results/feasibility_conclusion.json", "w") as f:
        json.dump({"s1": s1, "s2": s2, "s3": s3}, f, indent=2)
