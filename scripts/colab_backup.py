"""Acknowledged backup of a job from a Colab CLI runtime to the laptop (see mad.cli_backup).

    # one prepare -> transfer -> verify -> acknowledge cycle
    python scripts/colab_backup.py sync  --session mas --job main12b --dest runs/colab
    # watch a running job: back up after every completed item; when its process exits, sync
    # until nothing is pending, verify the COMPLETE local archive, and only then stop the runtime
    python scripts/colab_backup.py watch --session mas --job main12b --dest runs/colab

Batches hold one chunk each by default (``per_chunk``): a backlog is never sent as one large tar
(a 7.4 GB one took WSL down during G4). Conventions on the runtime: code at --code-dir (a checkout of the pinned commit), outputs in
--remote-root, the job's process id in <remote-root>/<job>.pid, backup state in --state-dir.
Run ``watch`` as a long-lived background process (it does not expire). Mounted Drive (the
notebook) remains the recommended destination for main collection; this is the CLI route.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mad import cli_backup as B  # noqa: E402

MARK = "<<<BACKUP_JSON>>>"


class ColabRemote(B.Remote):
    def __init__(self, session, code_dir, remote_root, state_dir, job, per_chunk=True, max_mb=None):
        self.session, self.code_dir, self.root, self.state_dir, self.job = session, code_dir, remote_root, state_dir, job
        self.per_chunk, self.max_mb = per_chunk, max_mb

    def _colab(self, *args, timeout=600) -> str:
        """One CLI call. A hung call (seen live: the CLI waited on output indefinitely) becomes
        a RuntimeError, which every caller treats as retryable; exec also gets the CLI's own
        execution timeout."""
        cmd = ["colab", "--auth=adc", *args]
        if args and args[0] == "exec":
            cmd += ["--timeout", str(max(30, timeout - 60))]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"colab {args[0]} timed out after {timeout}s") from exc
        if r.returncode != 0:
            raise RuntimeError(f"colab {args[0]} failed: {(r.stderr or r.stdout)[-400:]}")
        return r.stdout

    def _exec(self, body: str, timeout=900, retries=3):
        """Run code on the runtime and return its JSON result. Retried on failure: use only for
        idempotent bodies (prepare and status reads are; acknowledge is handled separately)."""
        # loaded by path on every call: the runtime's kernel persists between calls and may hold a
        # different ``mad`` (e.g. the job's checkout) in sys.modules already
        code = (f"import sys, json, importlib.util\nsys.path.insert(0, {self.code_dir + '/src'!r})\n"
                f"_s = importlib.util.spec_from_file_location('mad_cli_backup_live', "
                f"{self.code_dir + '/src/mad/cli_backup.py'!r})\n"
                f"B = importlib.util.module_from_spec(_s)\n_s.loader.exec_module(B)\n{body}\n")
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
            fh.write(code)
        last = None
        try:
            for attempt in range(retries):
                try:
                    out = self._colab("exec", "-s", self.session, "-f", fh.name, timeout=timeout)
                    if MARK not in out:
                        raise RuntimeError(f"no result from the runtime: {out[-400:]}")
                    return json.loads(out.split(MARK, 1)[1].strip().splitlines()[0])
                except RuntimeError as exc:
                    last = exc
                    if attempt + 1 < retries:
                        time.sleep(10)
            raise last
        finally:
            Path(fh.name).unlink(missing_ok=True)

    def download(self, remote_path, local_path):
        self._colab("download", "-s", self.session, remote_path, str(local_path), timeout=3600)

    def acknowledge(self, batch_id):
        """Not idempotent on the runtime, so not blindly retried. If the reply is lost, read the
        runtime's backup state: the batch is acknowledged iff it is no longer the pending one."""
        try:
            self._exec(f"print({MARK!r} + json.dumps(B.acknowledge({self.state_dir!r}, {batch_id!r})))",
                       timeout=300, retries=1)
        except RuntimeError:
            if self.pending_batch() == batch_id:
                raise
            # the runtime recorded it; only the reply was lost

    def pending_batch(self):
        """Read-only: the id of the runtime's pending (unacknowledged) batch, or None."""
        body = (f"import os\np = os.path.join({self.state_dir!r}, 'pending.json')\n"
                f"print({MARK!r} + json.dumps(json.load(open(p))['batch_id'] if os.path.exists(p) else None))")
        return self._exec(body, timeout=150)

    def process_alive(self):
        # a zombie (exited, not yet reaped by the kernel that started it) counts as exited: launch 3's
        # job process sat as <defunct> for ~9 minutes after finishing and kept the runtime running
        body = (f"import subprocess\npid = int(open({self.root + '/' + self.job + '.pid'!r}).read())\n"
                f"st = subprocess.run(['ps', '-p', str(pid), '-o', 'stat='], capture_output=True, text=True).stdout.strip()\n"
                f"print({MARK!r} + json.dumps(bool(st) and not st.startswith('Z')))")
        return bool(self._exec(body, timeout=150))

    def prepare(self, prefix):
        call = f"B.prepare({self.root!r}, {prefix!r}, {self.state_dir!r}" + (
            ", per_chunk=True)" if self.per_chunk else (f", max_mb={self.max_mb!r})" if self.max_mb else ")"))
        return self._exec(f"print({MARK!r} + json.dumps({call}))",
                          timeout=900)

    def kill_job(self):
        """Stop the job on the runtime (its whole process group: gen_session and every step's
        children), so a compute stop line frees the margin for fetching. Idempotent."""
        body = (f"import os, signal, time\npid = int(open({self.root + '/' + self.job + '.pid'!r}).read())\n"
                f"try:\n    os.killpg(pid, signal.SIGTERM)\n    time.sleep(20)\n    os.killpg(pid, signal.SIGKILL)\n"
                f"except ProcessLookupError:\n    pass\nprint({MARK!r} + json.dumps(True))")
        return self._exec(body, timeout=200)

    def stop(self):
        self._colab("stop", "-s", self.session, timeout=300)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["sync", "watch", "final"])
    ap.add_argument("--session", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--dest", required=True, help="the local archive root")
    ap.add_argument("--code-dir", default="/content/mas-research-project")
    ap.add_argument("--remote-root", default="/content/mas_runs")
    ap.add_argument("--state-dir", default="/content/backup_state")
    ap.add_argument("--work", default=None, help="local scratch for downloads (default: <dest>/.backup-work)")
    ap.add_argument("--poll", type=int, default=150)
    ap.add_argument("--no-stop", action="store_true", help="final: never stop the runtime")
    args = ap.parse_args(argv)
    remote = ColabRemote(args.session, args.code_dir, args.remote_root, args.state_dir, args.job)
    dest = Path(args.dest)
    work = Path(args.work or dest / ".backup-work")

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    if args.command == "sync":
        log(f"installed: {B.sync_once(remote, args.job, dest, work)}")
        return 0
    if args.command == "final":
        return 0 if B.final(remote, args.job, dest, work, stop=not args.no_stop, log=log) else 4
    failures = 0
    while True:  # watch
        try:
            alive = remote.process_alive()
            names = B.sync_once(remote, args.job, dest, work)
            if names:
                log(f"backed up and acknowledged: {names}")
            failures = 0
        except Exception as exc:  # transient CLI errors: retry; the batch stays unacknowledged
            failures += 1
            log(f"cycle failed ({failures}): {str(exc)[:200]}")
            if failures >= 20:
                log("giving up after 20 failed cycles; the runtime is left running")
                return 3
            time.sleep(60)
            continue
        if not alive:
            log("job process exited")
            return 0 if B.final(remote, args.job, dest, work, stop=not args.no_stop, log=log) else 4
        time.sleep(args.poll)


if __name__ == "__main__":
    raise SystemExit(main())
