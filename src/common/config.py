# config.py
# Purpose: Loads and provides global configuration from configs/deploy.yaml.

import yaml
import os

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "../../../configs/deploy.yaml")


def load_config(path=CONFIG_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"[ERROR] Config file not found: {path}")
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    return config
