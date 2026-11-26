import json, hashlib, subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "phase2.json"

def load_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text())

def config_hash(path=CONFIG_PATH):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def time_grid(cfg):
    t = cfg["time"]
    return np.linspace(0.0, t["t_max"], t["n_points"])

def simulator_version():
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"
