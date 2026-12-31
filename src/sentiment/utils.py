from __future__ import annotations
import json, os, platform, random, sys, time
from pathlib import Path
from typing import Any
import numpy as np

def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))

def collect_environment() -> dict:
    env = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count()}
    versions = {}
    for name in ["numpy", "pandas", "sklearn", "scipy", "joblib", "matplotlib", "seaborn", "torch", "jieba", "streamlit"]:
        try:
            mod = __import__(name); versions[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[name] = None
    env["versions"] = versions
    try:
        import torch
        env["torch_num_threads"] = torch.get_num_threads(); env["cuda_available"] = torch.cuda.is_available()
    except Exception:
        pass
    return env

