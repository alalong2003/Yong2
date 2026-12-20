"""Loads the V5 engine file (bot_optimized_v5.py) as a module. Re-loading with different env gives an independent
engine instance (the V5 file reads FILTER_MODE / OPT_PRESET at import time)."""
import hashlib, importlib.util, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CACHE = {}


def engine_path():
    return os.environ.get("V5_ENGINE_PATH", os.path.join(ROOT, "bot_optimized_v5.py"))


def engine_sha256():
    return hashlib.sha256(open(engine_path(), "rb").read()).hexdigest()


def load_engine(filter_mode=None, opt_preset=None, floor=None, fresh=False):
    key = (filter_mode, opt_preset, floor)
    if not fresh and key in _CACHE:
        return _CACHE[key]
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)                 # indicators.py / regime.py live next to the project
    saved = {k: os.environ.get(k) for k in ("FILTER_MODE", "OPT_PRESET")}
    if filter_mode:
        os.environ["FILTER_MODE"] = filter_mode
    if opt_preset:
        os.environ["OPT_PRESET"] = opt_preset
    try:
        spec = importlib.util.spec_from_file_location(f"bot_v5_engine_{len(_CACHE)}", engine_path())
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    if floor is not None:
        mod.SCORE_FLOOR = int(floor)
        mod.PROFILES["spot"]["min_score"] = int(floor)
    _CACHE[key] = mod
    return mod
