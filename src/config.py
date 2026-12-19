"""Read setting.yaml into one nested dict

    cfg = load_config()
    cfg["sma"]                                      # {"fast": 20, "slow": 50}
    cfg = load_config(overrides=["engine.shift=0"])
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT/"setting.yaml"


def load_config(path=CONFIG_PATH, overrides=()):
    with open(path, encoding="utf-8") as f:         #with: close automatically
        cfg = yaml.safe_load(f)                     #safe_load: only build plain types
    for item in overrides:
        apply_override(cfg, item)
    return cfg


def apply_override(cfg, item):
    if "=" not in item:
        raise ValueError(f"override must look like 'section.key=value', got {item!r}")
    key, raw = item.split("=", 1)                   #split by first =
    *parents, last = key.split(".")                 #split by .
    node = cfg
    for name in parents:
        node = node[name]
    node[last] = yaml.safe_load(raw)

