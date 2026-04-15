"""
alfworld_env.py

ALFWorld环境封装。
支持：rollout单条轨迹，收集(obs, action, reward)序列
"""

import os
import json
import random
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional

logger = logging.getLogger(__name__)


def find_alfworld_data() -> str:
    candidates = [
        os.path.expanduser("~/alfworld_data/json_2.1.1"),
        "/workspace/alfworld_data/json_2.1.1",
        "/root/alfworld_data/json_2.1.1",
    ]
    for p in candidates:
        if os.path.isdir(p):
            return p
    raise FileNotFoundError(
        "找不到ALFWorld数据目录。请先运行setup.sh"
    )


def find_grammar() -> str:
    import alfworld
    base = Path(alfworld.__file__).parent
    g = base / "agents" / "environment" / "alfred.twl2"
    if g.exists():
        return str(g)
    # fallback
    for p in base.rglob("*.twl2"):
        return str(p)
    raise FileNotFoundError("找不到ALFWorld grammar文件")


class ALFWorldEnv:
    """
    单个ALFWorld环境实例。
    每次reset()返回新任务。
    """

    def __init__(self, split: str = "train", seed: int = 42):
        self.split = split
        self.seed = seed
        self._env = None
        self._setup()

    def _setup(self):
        import alfworld.agents.environment as environment

        data_path = find_alfworld_data()
        grammar   = find_grammar()

        cfg = {
            "env": {
                "type": "AlfredTWEnv",
                "regen_game_files": False,
                "domain_randomization": False,
                "task_types": [1, 2, 3, 4, 5, 6],
                "eval_id_train_games": True,
                "num_games": None,
            },
            "dataset": {
                "data_path": data_path,
                "train_split": "train",
                "eval_split": "eval_out_of_distribution",
            },
            "logic": {"grammar": grammar},
        }

        env = environment.AlfredTWEnv(cfg, train_eval=self.split)
        self._env = env.init_env(batch_size=1)
        logger.info(f"ALFWorld环境初始化完成 (split={self.split})")

    def reset(self) -> Tuple[str, List[str]]:
        """返回 (observation, admissible_commands)"""
        obs_list, info = self._env.reset()
        obs = obs_list[0]
        cmds = info["admissible_commands"][0]
        return obs, cmds

    def step(self, action: str) -> Tuple[str, float, bool, List[str]]:
        """返回 (next_obs, reward, done, admissible_commands)"""
        obs_list, rew_list, done_list, info = self._env.step([action])
        return (
            obs_list[0],
            float(rew_list[0]),
            bool(done_list[0]),
            info["admissible_commands"][0],
        )

    def close(self):
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass


def rollout_random(env: ALFWorldEnv, max_turns: int = 10) -> Dict:
    """随机策略rollout，用于验证环境"""
    obs, cmds = env.reset()
    traj = {"obs": [obs], "actions": [], "rewards": [], "done": False}

    for _ in range(max_turns):
        action = random.choice(cmds) if cmds else "look"
        next_obs, rew, done, cmds = env.step(action)
        traj["obs"].append(next_obs)
        traj["actions"].append(action)
        traj["rewards"].append(rew)
        if done:
            traj["done"] = True
            traj["outcome"] = rew
            break

    traj.setdefault("outcome", 0.0)
    return traj


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("测试ALFWorld环境...")
    env = ALFWorldEnv()
    for i in range(3):
        traj = rollout_random(env, max_turns=5)
        print(f"Episode {i+1}: done={traj['done']}, "
              f"turns={len(traj['actions'])}, outcome={traj['outcome']}")
    env.close()
    print("ALFWorld环境测试通过")
