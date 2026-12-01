"""Runtime: create the SEPARATE vLLM environment (vLLM pins its own torch; the HF stack keeps the
system torch for readouts and activations). Run after setup.py (code + token in place).

    python artifacts/expab/ops/setup_vllm.py      # prints and writes /content/vllm_env_versions.json

LOCKED (2026-12-01, after the A1_qt10 engine-start failure): when the lock file is present the
environment is installed EXACTLY from it with ``uv pip sync`` (every package pinned, hashes checked, no
resolution, no fallback). The lock reproduces launch 4b's environment: vllm 0.33.0 and its
dependencies resolved as of 2026-11-22T00:10Z (``uv pip compile --exclude-newer``) for Python 3.13 on
manylinux x86_64; the runtime's Python must be 3.13. The installed set is checked against the lock and
the freeze is written to /content/vllm_env_freeze.txt.

Without the lock (older checkouts): vllm 0.33.0 resolved fresh, falling back to 0.32.0. Never touches
the system environment.
"""
import json
import os
import shutil
import subprocess
import sys

ENV = "/content/vllm_env"
PY = f"{ENV}/bin/python"
VERSIONS = ["0.33.0", "0.32.0"]


def sh(*a, timeout=1800):
    return subprocess.run(list(a), capture_output=True, text=True, timeout=timeout)


# uv creates the environment and installs into it (Colab's Python has no ensurepip, so `python -m
# venv` cannot bootstrap pip there)
r = sh(sys.executable, "-m", "pip", "install", "-q", "uv")
UV = shutil.which("uv") or os.path.join(os.path.dirname(sys.executable), "uv")
if not os.path.exists(PY):
    r = sh(UV, "venv", ENV, "--python", sys.executable)
    if r.returncode:
        raise SystemExit(f"venv failed: {(r.stderr or r.stdout)[-1000:]}")
probe = ("import json, torch, vllm, transformers, pandas, pyarrow; print(json.dumps({'vllm': vllm.__version__, "
         "'torch': torch.__version__, 'cuda': torch.version.cuda, 'cuda_available': torch.cuda.is_available(), "
         "'transformers': transformers.__version__, 'pandas': pandas.__version__}))")
LOCK = "/content/mas-research-project/artifacts/expab/ops/vllm_env/vllm-0.33.0-launch4b.lock.txt"
info = None
if os.path.exists(LOCK):
    if sys.version_info[:2] != (3, 13):
        raise SystemExit(f"the lock is for Python 3.13; the runtime has {sys.version.split()[0]}; nothing installed")
    r = sh(UV, "pip", "sync", "--python", PY, LOCK)
    if r.returncode:
        raise SystemExit(f"locked install failed (no fallback): {(r.stderr or r.stdout)[-2000:]}")
    p = sh(PY, "-c", probe, timeout=600)
    if p.returncode or '"cuda_available": true' not in p.stdout:
        raise SystemExit(f"locked environment does not import with CUDA: {(p.stderr or p.stdout)[-2000:]}")
    info = json.loads(p.stdout.strip().splitlines()[-1])
    freeze = sh(UV, "pip", "freeze", "--python", PY).stdout
    open("/content/vllm_env_freeze.txt", "w").write(freeze)
    import re

    def norm(name):  # PEP 503
        return re.sub(r"[-_.]+", "-", name.strip().lower())

    want = {norm(line.split("==")[0]): line.split("==")[1].split()[0].strip(" \\")
            for line in open(LOCK) if "==" in line and not line.lstrip().startswith("#")}
    have = {norm(x.split("==")[0]): x.split("==")[1].strip() for x in freeze.splitlines() if "==" in x}
    info["lock"] = os.path.basename(LOCK)
    info["lock_mismatches"] = {k: [v, have.get(k)] for k, v in want.items() if have.get(k) != v}
    if info["lock_mismatches"]:
        raise SystemExit(f"installed packages differ from the lock: {info['lock_mismatches']}")
for v in ([] if info else VERSIONS):
    r = sh(UV, "pip", "install", "--python", PY, "-q", f"vllm=={v}", "pandas", "pyarrow")
    if r.returncode:
        print(f"vllm {v}: install failed: {r.stderr[-800:]}")
        continue
    p = sh(PY, "-c", probe, timeout=600)
    if p.returncode == 0 and '"cuda_available": true' in p.stdout:
        info = json.loads(p.stdout.strip().splitlines()[-1])
        break
    print(f"vllm {v}: import/CUDA check failed: {(p.stderr or p.stdout)[-800:]}")
if info is None:
    raise SystemExit("no pinned vLLM version imports with CUDA; nothing launched")
info["python"] = sys.version.split()[0]
# best effort: vLLM's prebuilt FlashInfer kernels (sampling and attention); recorded, never required
try:
    k = sh(f"{ENV}/bin/vllm", "download-kernels", timeout=600)
    info["flashinfer_kernels"] = "installed" if k.returncode == 0 else f"not installed: {(k.stderr or k.stdout)[-300:]}"
except (OSError, subprocess.TimeoutExpired) as exc:
    info["flashinfer_kernels"] = f"not installed: {exc}"
sysinfo = sh(sys.executable, "-c", "import torch, transformers; print(torch.__version__, transformers.__version__)").stdout.strip()
info["system_env_torch_transformers"] = sysinfo
json.dump(info, open("/content/vllm_env_versions.json", "w"), indent=1)
print(json.dumps(info))
