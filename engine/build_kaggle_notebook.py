"""Build an importable private notebook. Never embed any task records or credentials."""

import json
from pathlib import Path

root = Path(__file__).resolve().parent
cells = []


def add(kind, body):
    cell = dict(
        cell_type=kind, id=f"acon-{len(cells)}", metadata={}, source=body.strip().splitlines(keepends=True)
    )
    if kind == "code":
        compile(body, "notebook-cell", "exec")
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add(
    "markdown",
    """# ACON · 在 Kaggle T4 上训练 Qwen3 压缩器

在私有 Notebook 中选择 GPU T4 ×2，开启 Internet 并添加一个只含 acon_*.json 的私有输入。程序仅用第 1 张卡。无需登录 OpenAI。首次运行保持 TRIAL=True，验证通过后改为 False 并重新运行全部单元。输出的验证损失仅衡量对教师文本的拟合程度。""",
)
add(
    "code",
    """from pathlib import Path
import json, os, subprocess, sys
TRIAL = True
MODEL = "Qwen/Qwen3-8B"
MAX_LEN = 2048
DATA_NAME = ""  # 同时挂载多个包时填写精确文件名，例如 acon_0123456789abcdef.json
files = [p for p in Path("/kaggle/input").rglob("acon_*.json") if (not DATA_NAME or p.name == DATA_NAME) and p.name != "acon_metrics.json"]
if len(files) != 1:
    raise ValueError(f"需要恰好一个数据包，当前候选有 {[p.name for p in files]}，请检查 Add Input 或 DATA_NAME")
data = files[0]
print(data.name, json.loads(data.read_text(encoding="utf8"))["meta"])
import torch, shutil
print("Torch",torch.__version__,"CUDA",torch.version.cuda,"cards",torch.cuda.device_count(),flush=True)
if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU assigned by Kaggle. Check accelerator eligibility and quota.")
print("GPU",torch.cuda.get_device_name(0),flush=True)
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv"],check=False)
""",
)
add(
    "markdown",
    """## 安装训练依赖

保留 Kaggle 自带 CUDA 版 PyTorch。在独立子进程中训练，基础模型下载缓存位于临时目录。""",
)
add(
    "code",
    """subprocess.run([sys.executable,"-m","pip","install","--quiet","transformers==4.55.4",
                "peft==0.17.1","accelerate>=1.0,<2","bitsandbytes>=0.46,<0.50",
                "huggingface_hub<1","safetensors"], check=True)
""",
)
add(
    "markdown",
    """## 生成训练脚本

下方包含完整 Python 实现，无需从电脑上传额外代码文件。""",
)
src = (root / "kaggle_qlora.py").read_text(encoding="utf8")
assert "'''" not in src
add(
    "code",
    "script = Path('/kaggle/working/acon_train.py')\nscript.write_text(r'''"
    + src
    + "''',encoding='utf8')\nprint(script)",
)
add(
    "markdown",
    """## 训练并保存

每次只训练一个压缩器或一个智能体。观察峰值显存、用时和同一批验证样本的训练前后平均损失。下载命令输出中指明的 ZIP。""",
)
add(
    "code",
    """env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", HF_HOME="/kaggle/temp/acon-hf",
           HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false", WANDB_DISABLED="true")
args=[sys.executable,"-u",str(script),str(data),"--model",MODEL,"--max-len",str(MAX_LEN)]
if TRIAL:
    args.append("--trial")
subprocess.run(args, env=env, check=True)
for fp in sorted(Path("/kaggle/working").glob("*/acon_metrics.json")):
    row=json.loads(fp.read_text())
    print(fp.parent.name, {k:row[k] for k in ("trial","train_n","valid_n","loss_before","loss_after","peak_GiB","train_seconds","truncated","skipped")})
""",
)
out = dict(
    cells=cells,
    nbformat=4,
    nbformat_minor=5,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
)
(root / "ACON_Kaggle_T4.ipynb").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")
print("Notebook cells", len(cells))
