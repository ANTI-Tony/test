#!/bin/bash
# =============================================================
# TERPO Feasibility 环境安装脚本
# 在RunPod A100上运行：bash setup.sh
# 大约10-15分钟
# =============================================================
set -e

echo "===== [1/5] 系统工具 ====="
apt-get update -qq && apt-get install -y -qq git wget tmux tree 2>/dev/null || true

echo "===== [2/5] Python包 ====="
pip install -q --upgrade pip
pip install -q \
    "torch>=2.3.0" \
    "transformers>=4.51.0" \
    "accelerate>=0.30.0" \
    "datasets" \
    "tqdm" \
    "numpy" \
    "wandb" \
    "scipy" \
    "sentencepiece" \
    "protobuf"

echo "===== [3/5] ALFWorld ====="
pip install -q alfworld

# 下载ALFWorld数据
python3 - <<'PYEOF'
import subprocess, os, sys

data_dir = os.path.expanduser("~/alfworld_data")
os.makedirs(data_dir, exist_ok=True)

if os.path.exists(os.path.join(data_dir, "json_2.1.1")):
    print("ALFWorld数据已存在，跳过下载")
    sys.exit(0)

print("下载ALFWorld数据（约500MB）...")
result = subprocess.run(
    ["python3", "-m", "alfworld.scripts.download_data",
     "--save_path", data_dir, "--split", "train"],
    capture_output=False, text=True
)
if result.returncode != 0:
    print("警告：自动下载失败，尝试手动下载")
    subprocess.run([
        "wget", "-q",
        "https://github.com/alfworld/alfworld/releases/download/0.3.3/alfworld_data.zip",
        "-O", "/tmp/alfworld_data.zip"
    ])
    subprocess.run(["unzip", "-q", "/tmp/alfworld_data.zip", "-d", data_dir])
PYEOF

echo "===== [4/5] 下载Qwen3-1.7B模型 ====="
python3 - <<'PYEOF'
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "Qwen/Qwen3-1.7B"
cache_dir = "/workspace/models"

print(f"下载 {model_name} ...")
tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, cache_dir=cache_dir)
print("Tokenizer OK")

# 只下载权重，不加载到GPU（节省时间）
model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype=torch.bfloat16,
    trust_remote_code=True, cache_dir=cache_dir
)
print(f"模型参数量: {sum(p.numel() for p in model.parameters())/1e9:.1f}B")
del model
print("Qwen3-1.7B 下载完成")
PYEOF

echo "===== [5/5] 验证 ====="
python3 - <<'PYEOF'
import torch, alfworld, transformers
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
print(f"Transformers: {transformers.__version__}")
print(f"ALFWorld: {alfworld.__version__}")
print("====== 环境OK ======")
PYEOF

echo ""
echo "✅ 安装完成！运行实验："
echo "   bash run_all.sh"
