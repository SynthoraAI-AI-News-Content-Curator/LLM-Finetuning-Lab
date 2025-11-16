"""Configuration utilities."""

import yaml
import json
from pathlib import Path
from typing import Dict, Any


def load_config(path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML or JSON file.

    Args:
        path: Path to configuration file

    Returns:
        Configuration dictionary
    """
    path_obj = Path(path)

    if not path_obj.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path) as f:
        if path.endswith((".yaml", ".yml")):
            return yaml.safe_load(f)
        elif path.endswith(".json"):
            return json.load(f)
        else:
            raise ValueError(f"Unsupported config format: {path}")


def save_config(config: Dict[str, Any], path: str):
    """
    Save configuration to YAML or JSON file.

    Args:
        config: Configuration dictionary
        path: Output path
    """
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        if path.endswith((".yaml", ".yml")):
            yaml.dump(config, f, default_flow_style=False)
        elif path.endswith(".json"):
            json.dump(config, f, indent=2)
        else:
            raise ValueError(f"Unsupported config format: {path}")
