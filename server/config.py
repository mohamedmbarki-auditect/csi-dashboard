"""Configuration loader for CSI Server Dashboard v2."""

import yaml
from pathlib import Path
from typing import Any, Dict, Optional
import copy


_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "default.yaml"

_config_cache: Optional[Dict] = None


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from YAML file with defaults."""
    global _config_cache

    # Load defaults first
    defaults = {}
    if _DEFAULT_CONFIG_PATH.exists():
        with open(_DEFAULT_CONFIG_PATH) as f:
            defaults = yaml.safe_load(f) or {}

    # Load user config and deep-merge
    if config_path:
        p = Path(config_path)
        if p.exists():
            with open(p) as f:
                user_config = yaml.safe_load(f) or {}
            defaults = _deep_merge(defaults, user_config)

    _config_cache = defaults
    return defaults


def get_config() -> Dict[str, Any]:
    """Get cached config or load defaults."""
    global _config_cache
    if _config_cache is None:
        _config_cache = load_config()
    return _config_cache


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Deep merge override into base dict."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
