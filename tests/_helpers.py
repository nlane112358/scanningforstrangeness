from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


HAS_TORCH = _has_module("torch")
HAS_UPROOT = _has_module("uproot")
HAS_ME = _has_module("MinkowskiEngine")


def load_module_with_stubs(module_alias: str, filename: str, stubs: Dict[str, types.ModuleType]):
    """Load a repo module from disk while temporarily injecting missing dependencies."""
    saved = {name: sys.modules.get(name) for name in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location(module_alias, REPO_ROOT / filename)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"could not create spec for {filename}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def make_torch_stub() -> types.ModuleType:
    torch_mod = types.ModuleType("torch")
    torch_mod.from_numpy = lambda arr: arr
    torch_mod.save = lambda obj, path: None
    torch_mod.load = lambda *args, **kwargs: None
    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = object
    torch_mod.nn = nn_mod
    return torch_mod
