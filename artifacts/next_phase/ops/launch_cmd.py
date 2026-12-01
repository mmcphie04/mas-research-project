"""Runtime: start one command detached in the pinned checkout (log -> /content/<NAME>.log,
pid -> /content/<NAME>.pid). Parameters from /content/session_env.json: NAME, CMD (JSON list,
run with this Python from the checkout), optional REQUIRE {path: sha256} checked first, optional
EXTRACT {tarball: destination directory} unpacked after the checks, optional ENV {name: value}
for the command, optional PIDFILE / LOGFILE paths (default /content/<NAME>.pid / .log)."""
import hashlib
import json
import os
import subprocess
import sys
import tarfile

env = json.load(open("/content/session_env.json"))
code, name = "/content/mas-research-project", env["NAME"]
for path, want in env.get("REQUIRE", {}).items():
    got = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if got != want:
        raise SystemExit(f"{path}: sha256 {got} != {want}; refusing to start")
for tgz, dest in env.get("EXTRACT", {}).items():
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(tgz) as t:
        t.extractall(dest, filter="data")
pidfile, logfile = env.get("PIDFILE", f"/content/{name}.pid"), env.get("LOGFILE", f"/content/{name}.log")
os.makedirs(os.path.dirname(pidfile), exist_ok=True)
# idempotent (2026-12-01): a retried launch call -- e.g. after the CLI lost its connection mid-call --
# must never start a second job. A live (non-zombie) process in the pid file means it already started.
if os.path.exists(pidfile):
    old = open(pidfile).read().strip()
    st = subprocess.run(["ps", "-p", old, "-o", "stat="], capture_output=True, text=True).stdout.strip()
    if st and not st.startswith("Z"):
        print("launched", name, "pid", old, "(already running; not started again)")
        raise SystemExit(0)
log = open(logfile, "a")
p = subprocess.Popen([sys.executable, *env["CMD"]], cwd=code, stdout=log, stderr=subprocess.STDOUT,
                     start_new_session=True,
                     env={**os.environ, **env.get("ENV", {}), "PYTHONPATH": f"{code}/src", "PYTHONUNBUFFERED": "1"})
open(pidfile, "w").write(str(p.pid))
print("launched", name, "pid", p.pid, " ".join(env["CMD"]))
