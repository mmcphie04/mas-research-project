"""Runtime: start the vLLM engine ONCE with Qwen3-8B, exactly as a chooser run would (the project's
VLLMEngine: bf16, max_model_len 32768, gpu_memory_utilization 0.85, max_num_seqs 128, prefix
caching), and generate a few tokens. Run after setup_vllm.py and BEFORE staging or launching
(added 2026-12-01 after the A1_qt10 engine-start failure).

    python artifacts/expab/ops/check_vllm.py

Writes the full combined output, plus nvidia-smi, to /content/vllm_check.log. Prints
VLLM_CHECK_PASS or VLLM_CHECK_FAIL; on failure the whole log is printed so the caller keeps it.
"""
import os
import subprocess
import sys

CODE = "/content/mas-research-project"
PY = "/content/vllm_env/bin/python"
LOG = "/content/vllm_check.log"
BODY = r'''
import sys, time
t0 = time.time()
from mad.gen import engine as E
eng = E.VLLMEngine(E.MODES["qwen_t"], max_model_len=32768)
from vllm import SamplingParams
out = eng.llm.generate(["The capital of France is"], SamplingParams(max_tokens=8, temperature=0.0))
print("GENERATED:", repr(out[0].outputs[0].text), "in", round(time.time() - t0, 1), "s", flush=True)
'''

smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv"],
                     capture_output=True, text=True)
env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTORCH_CUDA_ALLOC_CONF")}
env.update({"PYTHONPATH": f"{CODE}/src", "PYTHONUNBUFFERED": "1"})
try:
    r = subprocess.run([PY, "-c", BODY], cwd=CODE, env=env, capture_output=True, text=True, timeout=1200)
    rc, text = r.returncode, (r.stdout or "") + (r.stderr or "")
except subprocess.TimeoutExpired as exc:
    rc, text = -1, f"TIMEOUT after 1200 s\n{exc.stdout or ''}{exc.stderr or ''}"
log = f"python {sys.version.split()[0]}\n{smi.stdout}\nreturn code {rc}\n{text}"
open(LOG, "w").write(log)
ok = rc == 0 and "GENERATED:" in text
print(smi.stdout.strip())
if ok:
    print("\n".join(text.splitlines()[-40:]))
    print("VLLM_CHECK_PASS")
else:
    print(log)
    print("VLLM_CHECK_FAIL")
