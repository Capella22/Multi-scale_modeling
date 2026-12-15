"""Paths and helpers shared by the SST and GNSS code.

Outputs go to outputs/<experiment>/ (tables and numbers), with figures/ and runs/ (one folder per training run) below it.
"""
import hashlib
import json
import random
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
REFERENCE = ROOT / "reference"
MSMETRICS = ROOT / "synthetic" / "msmetrics.py"


def use_reference():
    """Make reference/ importable and load synthetic/msmetrics.py as `msmetrics`."""
    if str(REFERENCE) not in sys.path:
        sys.path.insert(1, str(REFERENCE))
    if "msmetrics" not in sys.modules:
        import importlib.util
        spec = importlib.util.spec_from_file_location("msmetrics", MSMETRICS)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["msmetrics"] = mod
        spec.loader.exec_module(mod)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return jsonable(o.item())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(jsonable(obj), f, indent=2)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def sha256_json(obj):
    return hashlib.sha256(json.dumps(jsonable(obj), sort_keys=True).encode()).hexdigest()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RunDir:
    """Run folder <root>/<name>_<YYYYmmdd-HHMMSS>/; status.json is written at the end."""

    def __init__(self, name, root):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = Path(root)
        path = base / ("%s_%s" % (name, stamp))
        k = 2
        while path.exists():
            path = base / ("%s_%s_%d" % (name, stamp, k))
            k += 1
        path.mkdir(parents=True)
        self.path = path
        self.t0 = time.time()
        print("run folder: %s" % path, flush=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            status = "ok"
        else:
            status = "FAILED: %s: %s" % (exc_type.__name__, exc)
            traceback.print_exception(exc_type, exc, tb)
        write_json(self.path / "status.json", {"status": status, "wall_seconds": time.time() - self.t0})
        print("status: %s   (%.0f s)\nrun folder: %s" % (status, time.time() - self.t0, self.path), flush=True)
        return False


def finished_runs(root, prefix):
    """Run folders <prefix>_<YYYYmmdd-HHMMSS>[_k] under root that finished with status ok, oldest first."""
    import re
    pat = re.compile(r"^%s_\d{8}-\d{6}(_\d+)?$" % re.escape(prefix))
    out = []
    for p in Path(root).glob("%s_*" % prefix):
        st = p / "status.json"
        if p.is_dir() and pat.match(p.name) and st.exists() and read_json(st).get("status") == "ok":
            out.append(p)
    return sorted(out, key=lambda p: p.name)


def latest_run(prefix, root):
    """Newest finished run folder <prefix>_<YYYYmmdd-HHMMSS>."""
    runs = finished_runs(root, prefix)
    if not runs:
        raise FileNotFoundError("no finished run %s_<time stamp> in %s" % (prefix, root))
    return runs[-1]
