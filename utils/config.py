"""
YAML Configuration Loader
Uses PyYAML when installed; falls back to a lightweight pure-Python subset YAML
parser for environments without PyYAML.
"""

import ast
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _parse_scalar(val: str) -> Any:
    v = val.strip()
    if v in {"null", "Null", "NULL", "~", ""}:
        return None
    if v in {"true", "True", "TRUE"}:
        return True
    if v in {"false", "False", "FALSE"}:
        return False
    if (v.startswith("[") and v.endswith("]")) or (v.startswith("(") and v.endswith(")")):
        try:
            return ast.literal_eval(v)
        except Exception:
            inner = v[1:-1].strip()
            if not inner:
                return []
            return [_parse_scalar(x) for x in inner.split(",")]
    if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
        return v[1:-1]
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def _strip_inline_comment(line: str) -> str:
    in_quote = None
    for i, ch in enumerate(line):
        if ch in {"'", '"'}:
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
        elif ch == "#" and in_quote is None:
            return line[:i]
    return line


def _fallback_yaml_load(text: str) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Dict[str, Any]]] = [(-1, root)]

    for raw_line in text.splitlines():
        cleaned = _strip_inline_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.lstrip(" ")

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()

        if ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        if rest == "":
            new_dict: Dict[str, Any] = {}
            stack[-1][1][key] = new_dict
            stack.append((indent, new_dict))
        else:
            stack[-1][1][key] = _parse_scalar(rest)

    return root


def load_config(config_path: str) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    text = path.read_text(encoding="utf-8")
    try:
        import yaml
        cfg = yaml.safe_load(text)
    except ImportError:
        cfg = _fallback_yaml_load(text)
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration file '{config_path}' did not parse to a dictionary.")
    return cfg
