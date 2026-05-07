"""Config loading: merge base.yaml with an experiment-specific config.

Keys in the experiment config take precedence; nested dicts are merged
recursively rather than replaced wholesale.
"""

import copy
from pathlib import Path
from typing import Any, Dict

import yaml


def _deep_merge(base: Dict, override: Dict) -> Dict:
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_config(
    experiment_config_path: str,
    base_config_path: str = "configs/base.yaml",
) -> Dict[str, Any]:
    with open(base_config_path) as f:
        base_cfg = yaml.safe_load(f)
    with open(experiment_config_path) as f:
        exp_cfg = yaml.safe_load(f)
    return _deep_merge(base_cfg, exp_cfg)


def apply_overrides(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Apply flat key=value overrides; dot-separated keys descend into nested dicts."""
    result = copy.deepcopy(cfg)
    for key, val in overrides.items():
        parts = key.split(".")
        d = result
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = val
    return result
