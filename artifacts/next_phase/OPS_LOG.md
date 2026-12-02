# Next phase: GPU operations log (times EDT)

## 2026-10-29: Stage 1 curve smoke (approved: "run smoke")

| time | event |
|---|---|
| 16:35 | balance 258.86 units, no active assignments; hard stop set at 253.56 (1.0 A100-h at the planned 5.30/h) |
| 16:36 | `repo.bundle` at `d7a251b`; `build_core.tgz` SHA-256 `4fb26825…`; `curves_env.json`; HF token uploaded (never printed) |
| 16:36 | session `curves` created (A100) |
| 16:36–16:37 | `ops/setup.py`: code at `d7a251b`; torch 2.11.0+cu130, transformers 5.17.0 (as the archives); NVIDIA A100-SXM4-40GB |
| 16:37 | `ops/curves_launch.py`: build hash verified; smoke launched detached (`--batch-sizes 4 8 16 --max-minutes 25`) |
| 16:40 | one status call lost its connection (CLI `RuntimeError: Connection was lost`); next poll fine. Attached rate **6.73 units/h** (not 5.30) |
| ~16:44 | smoke finished: 4 modes x 392 items complete in 207 s; model files fetched in 69 s |
| 16:47 | report: **FAIL**. Per the stop rule, no core run |
| 16:47 | outputs packed (`smoke_out.tgz`, SHA-256 `ff6a9fa7…`), downloaded, hash matched, copied to `mas_backup/next_commit/` |
| 16:48 | session stopped; balance **257.75** (this session: **1.11 units**, ~12 min) |

## 2026-10-29: core curve run, batch size 1 (approved: "go ahead")

| time | event |
|---|---|
| 16:53 | balance 257.75; hard stop at 251.75 (6 units); session `core` (A100) created; code at `0f4e29e` (no code change since `d7a251b`) |
| 16:53 | setup verified (torch 2.11.0+cu130, transformers 5.17.0, A100-SXM4-40GB); build hash verified; `run --expect-sources core --batch-size 1 --max-minutes 45` launched detached |
| 16:56–17:26 | polled every 4 min with balance checks (cap never approached). The runtime's code wrote status only at the end; fixed since (status at every flush) |
| ~17:26 | complete: 13,851 / 13,851 items, 1,778 s of reading (**measured 29.6 min**, smoke projection 30.3) |
| 17:30 | `core_out.tgz` (SHA-256 `4093f163…`) downloaded, hash matched, copied to `mas_backup/next_commit/`; session stopped; balance **254.05** (this session **3.70 units**, ~37 min) |

Readout path: the model's bf16 logits (`bf16_logits`). Quantized to 0.0625–0.125 logit steps,
deterministic at batch size 1 (§11 of the results). The default is now `fp32_head` (G3).

## 2026-10-29: G1 readout diagnostic (approved; cap 4 units)

| time | event |
|---|---|
| 19:49 | balance 254.05; hard stop at 250.05; session `diag` (A100); code `18969e0` (verdict logic committed before the run) |
| 19:51 | setup verified; build hash verified and unpacked; `readout_diagnostic.py run --max-minutes 20` launched detached |
| 19:58 | one status call returned no output (CLI connection); later calls fine |
| ~20:02 | complete: 680 reads (default and eager attention, both heads), 378 s of reading |
| 20:04 | `diag_out.tgz` (SHA-256 `ae771979…`) downloaded, hash matched, copied to `mas_backup/next_commit/`; session stopped; balance **252.71** (this session **1.34 units**, ~15 min) |

## 2026-10-29: G2 development timing pilot, attempt 1 (approved; cap 13 units)

| time | event |
|---|---|
| 21:41 | balance 252.71 (job stop at 241.21, hard cap 239.71); off-device copy ALL VERIFIED beforehand; session `pilot` (A100); code `856b314` |
| 21:42 | setup verified; `scripts/pilot_g2.py` launched detached |
| 21:44 | dataset loaded, model loaded in 97 s; **stress FAILED**: generation batch 8 at the worst 5-agent length (7,119 prompt + 1,280 new tokens) ran out of memory (peak 37.6 GB allocated / 41.0 reserved); readout batch 1 at 8,402 tokens passed (29.8 GB). The driver stopped before generating anything (as designed). `pilot_g2.py` then crashed on the missing status file (fixed since) |
| 21:53 | records downloaded (`pilot_attempt1.tgz`, SHA-256 `cbb80000…`); session stopped; balance **251.65** (attempt 1: **1.06 units**; 11.94 left under the G2 cap) |

Fix (CPU, before any relaunch): token-budget generation batching (`model.gen_batch_tokens: 24000`
in `configs/main_250.yaml`; worst case 2 per batch, round-0 8 per batch); the stress test now
checks the budget-derived worst-case batch.

## 2026-10-29: G2 development timing pilot, attempt 2 (approved; remaining cap 11.94 units)

| time | event |
|---|---|
| 22:14 | balance 251.65 (cumulative G2 job stop at 241.21, hard cap 239.71); session `pilot2` (A100); code `671f438` |
| 22:15 | setup verified; `scripts/pilot_g2.py` launched detached |
| ~22:24 | model loaded; stress PASSED: generation worst-length batch 2 (7,119 + 1,280 tokens; 33.7 GB reserved), budget-filling 3 × 6,720 (37.7 GB) and 8 × 1,720 (33.3 GB), readout batch 1 at 8,402 tokens (29.6 GB) |
| 22:24–23:15 | parent: 3 / 3 chunks finished (chunk seconds 491 / 906 / 1,285; peak reserved 37.3 / **41.3** / 36.0 GB) |
| 23:15–23:32 | child (second rounds + no-peer control on all 4 prespecified subset questions): 3 / 3 chunks finished; its stress at the round-2 worst case (9,813 readout tokens) passed |
| 23:33 | `pilot_attempt2.tar` (823 MB, SHA-256 `f85c7f77…`) downloaded in ~2 min, hash matched; session stopped; balance **242.98** (attempt 2: **8.67 units**; G2 total **9.73** of 13) |
| 23:37 | both archives verified (15 chunk directories each); copies to `mas_backup/pilot250` and Google Drive started |
| 23:42 | pilot backups verified: `mas_backup/pilot250` (both jobs, 15 chunk directories each, `verify_archive`) and Google Drive `mas_research_backup/pilot250` (313 files, 0 differences, `rclone check`); ALL VERIFIED |

## 2026-10-30: G4 main collection (approved; hard cap 113 units, stop line 129.98)

Settings: `configs/main_250.yaml` with `gen_batch_tokens: 20000` (was 24,000; G2 chunk 2 reached
41.3 of 42.4 GB reserved) and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the job's
environment (recorded in the job's execution record). Conditions pool, debate3, structured3,
debate5, structured5; chunks of 8; `--max-hours 13.5` as a backstop. The job refuses to start
unless its question ids hash to the split manifest's `question_ids_sha256` (`9a33c0ea…`) and the
manifest's dataset revision equals the job's (`b189ec76…`); a CPU check of the real selection
(no model) gives `9a33c0ea…`. Pre-launch: pilot250 laptop archive verified and Google Drive copy
ALL VERIFIED (23:42 on 10-29). Supervisor: `scripts/g4_supervisor.py` on the laptop (per-chunk
backup to `runs/main250` + Google Drive `mas_research_backup/main250`; stops the runtime at
balance ≤ 129.98, after a final backup from ≤ 130.98, and whenever the job process exits).

| time | event |
|---|---|
| 23:57 | balance 242.42 (the brief's 242.98 less a late-posted 0.56 from G2; stop line kept at 129.98 = 242.98 − 113, so G4 can use at most 112.44); session `main` (A100); code `b33b916` |
| 23:58 | setup verified (code `b33b916`, torch 2.11.0+cu130, A100 40 GB, token present); `run_experiment.py` launched detached (pid 1526); supervisor started on the laptop |
| 23:58 (03:58 UTC) | question ids verified on the runtime: sha256 `9a33c0ea…`, 200 questions; model loaded in 96 s; worst-case round-1 prompt 7,779 tokens (G2's pilot set: 7,119), readout 9,064 |
| 00:06 | stress PASSED (396 s) at gen_batch_tokens 20,000 + expandable segments: worst-length batch 2 (7,779 + 1,280; 33.5 GB reserved), budget-filling 3 × 5,386 (33.8 GB) and 8 × 1,220 (29.8 GB), readout batch 1 at 9,062 tokens (28.9 GB) |
| 00:07–00:22 | one supervisor cycle took 15 min (a CLI call hung until its timeout; recovered); chunk c000 round 0, pool and debate3 backed up and on Google Drive (verified). Reported balance lags use (241.47 at 00:22) |
| 00:40 | chunk c000 complete in all conditions and backed up (laptop + Google Drive verified): 1,790 s (224 s/question), peak 31.9 GB allocated / 32.7 GB reserved; balance 238.10 |
| 01:40–08:39 | laptop suspended (supervisor paused; the runtime job continued); 08:44: job running, 20 / 25 chunks, 8.62 h, balance 183.70; supervisor resumed at 08:39 and is backing up the 17 chunks finished overnight |
| ~09:2x | WSL ended (supervisor killed mid-catch-up). 09:34: job alive, 22 / 25 chunks, 9.50 h; balance 178.08; supervisor restarted (job not touched); local archive at that point: chunks c000–c002 |
| ~09:50 | WSL rebooted again (the supervisor's single backlog batch -- a 7.36 GB tar of 109 items -- was being downloaded; the CLI download's memory grew to ~19.8 GB) |
| 09:59 | status only: runtime up, job running, 23 / 25 chunks, 9.79 h; balance 175.29. Nothing lost: chunks c000–c022 complete on the runtime (0.41 GB each), c000–c002 on the laptop and Google Drive |
| 10:01–10:08 | fix (`6114054`): one chunk per batch (`cli_backup.prepare(per_chunk=True)`; the 7.36 GB pending tar discarded, its directories untouched), Drive copy verified before the next fetch, final backup bounded by lack of progress, runtime-side backup code at `/content/backup_code` loaded by path (the runtime kernel had the job checkout's `mad` cached); 332 tests pass |
| 10:09–10:10 | c003 backed up by hand under MemoryMax=6G: fetch + hash check + install 40 s, Google Drive verified (34 s), peak RSS 1.7 GB |
| 10:10 | supervisor restarted under `systemd-run --user --scope -p MemoryMax=6G` (stop line 129.98); c004 backed up and Drive-verified at 10:11 |
| 10:11–10:47 | backlog c004–c023 backed up one chunk per batch, each Google Drive-verified before the next fetch; no failed cycles |
| 10:47 | job process exited: state `finished`, 25 / 25 chunks, 10.75 h, no failures |
| 10:54–11:12 | final backup: c024 (10:54) and the five condition views (11:10), each Drive-verified; `verify_archive` on the complete local archive passed (11:12:31); **runtime stopped 11:12:33** (first attempt); final Google Drive check: 1,066 files, 10.43 GB, 0 differences; nothing incomplete |
| 11:13 | balance 166.86, no active assignments. G4: 75.56 units from the 242.42 at launch (76.12 from the brief's 242.98, which includes G2's late-posted 0.56); cap 113. Operations report: `artifacts/main250/run/g4_operations.json` |

**Standing rule (from G4):** for any supervised run, **the laptop must stay awake** — set the
Windows power settings so it never sleeps (plugged in) for the whole session, and keep a WSL
terminal open. G4's supervisor was paused for 7 h by sleep (01:40–08:39) and killed when WSL went
down (~09:50); the runtime job was unaffected, but nothing would have stopped an idle runtime.

## 2026-10-30: revision-gate judge smoke test (authorized; cap 6 units, stop line 160.86)

| time | event |
|---|---|
| 17:06 | balance 166.86; session `judge` (A100); code `20a4391`; setup verified; `scripts/judge_smoke.py` launched (gemma, qwen3, qwen3_think, llama; 10 events + 10 questions each) |
| 17:08–17:27 | gemma (judge 4 s; own 30 in 235 s), qwen3 (2 s; 68 s), qwen3_think (judge 299 s; own 10 in 128 s), llama (2 s; 90 s): all exit 0; peak reserved ≤ 28.3 GB |
| 17:27 | `judge_smoke.tgz` (39 KB, SHA-256 `45eb9847…`) downloaded, hash matched; session stopped; balance **164.92** (smoke: **1.94 units**, may still post a little more) |

## 2026-10-30: cross-model judge, full run (approved; hard cap 18 units, stop line 146.92)

| time | event |
|---|---|
| 18:34 | balance 164.92; session `judgefull` (A100); code `7ef8e31` (decision bar committed before any output); setup verified; `judge_sequence.py` launched (pid 1234); `judge_supervisor.py` started under MemoryMax=6G |
| 18:41–20:27 | steps fetched and hash-checked as they finished: gemma_judge 18:41, qwen3 18:59, llama 19:20, qwen3_think 20:27 |
| 20:28–20:31 | supervisor restarted with a wind-down margin of 0.6 units instead of 1.0 (stop line unchanged at 146.92): the projected end of gemma_own (~148.1) was only ~0.2 above the old wind-down trigger, and that step writes its answers only on completion. An overly broad `pkill` killed the old supervisor and the shell before the restart; unsupervised ≈ 3 min |
| 21:13 | gemma_own finished (all 5 steps exit 0); all steps fetched (balance 147.62) |
| 21:16 | wind-down at balance 147.07 (≤ 146.92 + 0.6): final fetch (553 KB, hash checked), **runtime stopped** (first attempt); nothing incomplete. Full run: **17.85 units** (164.92 → 147.07; cap 18; a little may still post) |
| 21:19 | judge outputs on Google Drive (`mas_research_backup/judge`, 25 files, 0 differences); analysis run as committed: `artifacts/revision_gate/judge/results.md` |

## 2026-11-20: Experiments A/B GPU smoke test (approved; cap 4 units, stop line 243.07)

| time | event |
|---|---|
| 16:20 | balance 247.07; session `smoke` (A100); setup at `90f72e9`; Colab's system torch is now 2.14.1+cu130 (transformers 5.17.0) |
| 16:21 | `setup_vllm.py` failed: Colab's Python has no ensurepip (`python -m venv`); fixed to use uv (`6fb0e1a`), runtime checkout moved to it |
| 16:22–16:27 | separate vLLM environment: vllm 0.33.0, torch 2.14.0+cu130, CUDA 13.0 available, transformers 5.20.2 |
| 16:27–16:31 | attempt 1: the Gemma step ran out of GPU memory in vLLM's start-up profiling (23.3 GiB weights loaded; multimodal encoder profiling + native top-k/top-p sampling, no FlashInfer kernels); session ended at that step; supervisor backed up, verified and **stopped the runtime** (16:31:55) |
| 16:32–16:34 | fix (`812ec0f`): text-only Gemma (`limit_mm_per_prompt` image 0), max_num_seqs 128, gpu_memory_utilization 0.85, no expandable-segments setting for vLLM steps, FlashInfer kernels best-effort; smoke trimmed (10 questions per model/mode, 5 B panels, 5 judge events) to fit the remaining cap |
| 16:34–16:40 | attempt 2: session `smoke2`; vLLM 0.33.0 environment with FlashInfer kernels installed; launched 16:40 |
| 16:40–16:55 | gemma step 268 s (peak 33.6 GB; KV cache 8.4 GiB), qwen step 522 s (peak 34.7 GB; KV 16.6 GiB), HF readouts 43 s (peak 17.1 GB): all exit 0; every chunk backed up, verified locally and on Google Drive; **runtime stopped** 16:55:37; nothing incomplete |
| 16:57 | balance 244.12: smoke total **2.95 units** of the 4-unit cap (both attempts) |

## 2026-11-20: Experiments A/B launch 1 (bank on the original 1,500 + judge confirmation; cap 38, stop line 206.12)

| time | event |
|---|---|
| 22:43 | `colab new` for an A100 failed (Service Unavailable): nothing created or launched; a supervisor started by the same command was stopped (no runtime existed); balance unchanged 244.12 |
| 22:57 | retry: A100 session `l1` granted at 22:49 (two more Service Unavailable first); setup at `31799ed`; vLLM environment; launched; supervisor started |
| 22:57–02:35 | prompt gate passed on the runtime (12 s); qwen step 9,190 s (judge 606 traces + 447 own; banks qwen_nt and qwen_t on 1,500), judge readouts 197 s, gemma bank 3,493 s; peak 35.0 GB; every chunk backed up and on Google Drive; **runtime stopped** 02:35:47; nothing incomplete |
| 02:37 | balance 219.07: launch 1 **25.05 units** of 38. Judge confirmation analysed as committed (`3ad6038`): decision bar not met |

## 2026-11-21: launch 2 (B pilot on development; cap 6, stop line 213.07)

| time | event |
|---|---|
| 02:42–02:51 | A100 session `l2` (one Service Unavailable first); setup at `c12a279`; vLLM environment; 60 Qwen bank chunks staged and hash-checked (93 s, pre-acknowledged); pilot launched; supervisor started |
| 02:51–03:21 | pilot: 100 disputed development panels per mode, debate and alone, both modes, with HF readouts and the 50-context positive control; every chunk backed up and on Google Drive; **runtime stopped** 03:21:52; nothing incomplete. Balance 215.05: launch 2 **4.02 units** of 6. Positive control fails at position A (`d3a68dd`) |

## 2026-11-21: launch 3 (bank on the 2,000-question extension + main250 Gemma check + positive-control rerun; cap 42, stop line 173.05)

| time | event |
|---|---|
| 03:28–03:36 | A100 session `l3` (one Service Unavailable first); setup at `d3a68dd`; vLLM environment; launched; supervisor started |
| 03:37–08:17 | prompt gate 13 s; qwen step 11,746 s (banks qwen_nt and qwen_t on the 2,000-question extension); gemma step 5,027 s (main250 like-for-like check, then the Gemma extension bank); positive-control rerun 84 s; all exit 0; peak 35.5 GB |
| 08:17–08:26 | the job process exited at 08:17 but stayed a zombie (`<defunct>`, not reaped by the Colab kernel), and `ps -p` counts a zombie as running, so the supervisor still saw the job alive. It was gone by 08:25, possibly reaped as a side effect of diagnostic commands in the same kernel (mechanism not confirmed); a planned PID-file workaround was not applied (its precondition check stopped it first). About 9 minutes / ~1 unit idle |
| 08:26 | supervisor: final backup, local archive verified, **runtime stopped** 08:26:31, Drive verified; nothing incomplete. Balance **182.20**: launch 3 **32.85 units** of 42 |
| 08:30 | fix: the supervisor's alive check now treats a zombie as exited (`colab_backup.ColabRemote.process_alive`) |

## 2026-11-21: launch 4 (every chooser arm on all 3,500 questions; cap 40, stop line 142.20)

| time | event |
|---|---|
| 08:39–08:49 | five A100 requests refused (Service Unavailable); nothing created |
| 08:49–09:11 | retry loop: session `l4` granted 08:52; setup at `43dd746`; vLLM environment; **staging failed** (cause not captured: the launch script kept only the last line); script stopped the runtime 09:11; nothing launched. Balance 180.52 (**1.68 units** toward launch 4's cap) |
| 09:13 | launch script now logs staging in full and retries it up to 3 times (staging resumes: chunks complete on the runtime are skipped); second attempt, session `l4b` |
| 09:12–10:14 | second attempt: session `l4b` granted 09:23 (two Service Unavailable first); setup at `fccdc70`; staging stalled 3 times: a `colab exec` install call hung past its own timeout at a different chunk each time (c003, c004, c012 of the Gemma extension bank), while the runtime answered at once on the next attempt. 12 chunks staged. Script stopped the runtime 10:14; nothing launched. Balance 174.94 (**5.58 units**; launch 4 so far **7.26 units**, nothing run) |
| 10:20 | fix: staging in ~40 MB batches (about 5 uploads instead of ~420 calls), short per-call timeouts, and idempotent retries that re-send only chunks the runtime does not have; tested with stalling fakes. Staging in the launch script bounded at 25 minutes. Third attempt |
| 10:16–10:27 | third attempt: session `l4c` granted 10:16 (first try); setup at `519a270`; staging 210 chunks in 6 batches, 352 s (the first batch stalled once and its retry succeeded); launched 10:26; supervisor started (stop line 142.20) |
| 10:27–15:09 | chooser runs: A3 complete (2,114 questions, 6,342 requests; 12,289 GPU-s), A2_5 5 of 9 chunks (750 of 1,334 questions); every chunk backed up and on Google Drive |
| 15:09 | **stop line reached** (wind-down at 142.26 vs 142.20): final backup, local archive verified, **runtime stopped** 15:09:42; incomplete: A2_5 c005–, and A2_10, A1_qt5, A1_qnt5, A1_qnt10, A1_g5, A1_g10 not started. Launch 4 **39.94 units** of 40 (7.26 of them the two failed staging attempts). Cause of the overrun: chooser tokens per request 1.3–1.7× the smoke's (6–15 requests per arm) and throughput ~1,100–1,250 tokens/s vs the bank's 2,250 (prompts ~1,100–1,400 tokens; 19–28% of traces at the 4,096 thinking cap) |

## 2026-11-21: launch 4b (unfinished chooser arms in priority order; cap 58, stop line 84.26)

| time | event |
|---|---|
| 19:10–19:19 | amendment committed (`aad5105`); A100 session `l4d` granted on the first request; setup at `aad5105`; staging 215 chunks (banks + A2_5's 5 complete chunks) in 5 batches, 31 s, no stalls; launched 19:18; supervisor started (stop line 84.26; balance at launch 141.43) |
| 19:18–02:12 | qwen_1 8,295 s (A2_5 c005–c008, A1_qt5, A1_qnt5), gemma_1 2,954 s (A1_g5), qwen_2 9,916 s (A2_10, A1_qnt10), gemma_2 3,540 s (A1_g10); all exit 0; peak 35.5 GB; every chunk backed up and on Google Drive |
| 02:12 | job exited; local archive verified; **runtime stopped** 02:12:25; Drive verified; nothing incomplete. Balance **95.45**: launch 4b **46.81 units** of 58. All eight chooser arms complete |

## 2026-11-22: launch 5 (Experiment B full run, option 2; cap 50, stop line 45.45)

| time | event |
|---|---|
| 02:16 | launch script started at `408c27d`: A100 request with backoff, setup, staging (Qwen banks, original + extension), launch, supervisor |
| 02:16–02:27 | one Service Unavailable, then session `l5` granted 02:21; setup at `408c27d`; staging 140 Qwen bank chunks in 4 batches, 18 s, no stalls; launched 02:27; supervisor started (stop line 45.45; balance at launch 95.28) |
| 02:27–08:21 | qwen_shared 5,318 s (four arms on 440 non-thinking / 393 thinking held-out panels), readouts_shared 6,420 s, qwen_extra_alone 3,517 s (alone on the next 1,913 / 1,146 panels), readouts_extra 4,038 s; all exit 0; peak 35.6 GB; every chunk backed up and on Google Drive |
| 08:23 | job exited; local archive verified; **runtime stopped** 08:23:51; Drive verified; nothing incomplete. Balance **54.90**: launch 5 **40.55 units** of 50. All B parts complete at their planned sizes, readouts for every agent |

## 2026-12-01: follow-up launch A1_qt10 (pre-registered follow-up; cap 20, stop line 34.90)

| time | event |
|---|---|
| 16:02 | plan, code and session committed (`73e2cc8`); launch script started: A100 request with backoff, setup, staging (Qwen-thinking bank, original + extension), launch, supervisor |
| 16:03–16:55 | five A100 requests refused (Service Unavailable); a CPU-only test session at 17:06 was created and stopped normally (sign-in fine; no A100 capacity). colab CLI upgraded by the user 0.7.4 → 0.8.0 |
| 17:16 | A100 session `lq10` granted (first request with CLI 0.8.0), but the launch script then failed with a syntax error: I had edited the script file while this run was still in its retry loop (bash reads scripts as it runs). The runtime was left active with no job and no supervisor |
| ~17:20 | resumed from the existing session with a separate copy of the script (`launch_chain_v2.sh`, SKIP_NEW): upload, setup, vLLM environment, staging, launch, supervisor; stop line unchanged at 34.90. Idle minutes on `lq10` count against the follow-up's cap |
| 17:17–17:22 | resumed on `lq10` (runtime in asia-southeast1): setup at `b052e65`, vLLM environment fine; **staging failed** on its first call (the chunk-status query): client-side ReadTimeout (10 s) from the CLI, a call my staging retries did not cover. Script stopped the runtime 17:21:49. Balance 54.64 (follow-up so far **0.26 units**, nothing launched). Second setup failure for this launch: stopped to report |
| 17:30 | fix: staging retries its read-only status call and the job-file upload as well; tested |
| 17:26 | approved relaunch: laptop found on battery (sleep after 2 h on battery) -> on-battery sleep set to never for these runs (to be restored to 120 min); launch script (`launch_chain_v2.sh`, staging fix `48ac05e`) started, session `lq10b`, stop line 34.90 (cap 20 including the 0.26 already spent) |
| 17:27–17:48 | session `lq10b` granted on the first request (us-central1); setup at `48ac05e`; the vLLM environment took 19 min (about 6 min before); staging 70 Qwen-thinking bank chunks in 3 batches, 26 s, no stalls; launched 17:48; supervisor started (stop line 34.90) |
| 17:48–17:53 | prompt gate passed (13 s); **qwen step failed after 133 s: vLLM "Engine core initialization failed"** (after "Using LBNHC KV cache layout"); the root cause preceded the 15 kept log lines and was lost with the runtime. Supervisor: archive verified, **runtime stopped** 17:53:12. Balance 51.15: the follow-up has spent **3.75 units** over three attempts, nothing produced. Third failure: stopped to report |
| 18:10 | diagnostics for the next attempt: the session record keeps every error-like line of a failed step (up to 80) and the GPU's name, memory and driver (nvidia-smi) |

## 2026-12-01: development R readouts (HF only; cap 3, stop line 48.15)

| time | event |
|---|---|
| 17:58–18:34 | three A100 requests refused, then session `ldr` granted 18:34; setup at `ec22bbf`; vLLM setup skipped; 16 pilot chunks staged in 7 s |
| 18:40 | **the launch call lost its connection** (CLI "Connection was lost"); the launch script stopped the runtime 18:40:41; nothing ran. Balance 50.70 (**0.45 units**) |
| 18:50 | fix: `launch_cmd.py` is idempotent (a live job in the pid file is never started again), and the launch script retries the launch call up to 3 times; relaunch (second attempt) |
| 18:44–22:20 | second attempt (`ldr2`): no A100 in ~3.5 h (11 Service Unavailable, 2 empty responses); launch script gave up; nothing created, nothing spent (balance 50.70). On-battery sleep restored to 120 min while nothing runs |

## 2026-12-01 → 02: overnight combined session (A1_qt10 attempt 4 + development R readouts; stop line 31.90)

| time | event |
|---|---|
| 23:48 | `launch_combined.sh` at `681fb4f` started (session `lcomb`): A100 request every 12 min until 09:00; laptop on AC, sleep off on AC and battery |
| 00:36–00:53 | A100 `lcomb` granted on the 4th request (A100-SXM4-40GB, driver 580.82.07; earlier launches' 35.5 GB peaks fit a 40 GB card too); locked vLLM setup 3.5 min, **lock matched exactly** (no mismatches); **engine check passed**; staging 86 chunks (Qwen-thinking bank + pilot B parts) in 587 s; launched 00:53; supervisor started (stop line 31.90) |
| 00:53–02:18 | prompt gate 17 s; **A1_qt10 step completed** (exit 0, 4,827 s, all 7 chunks on the runtime); **R readouts completed** (exit 0, 137 s) |
| 00:58–03:00 | **backups lagged**: repeated `colab exec` timeouts (300 s) in the supervisor's cycles, one chunk fetched per successful cycle; A1_qt10 c000–c003 and all 16 R-readout chunks came back; at 03:00 the final sync timed out and the balance (31.41) had passed the stop line, so the supervisor stopped the runtime with **A1_qt10 c004–c006 not yet fetched: lost**. Session **19.29 units** (stop line overshot by 0.49) |
| 03:05 | A1_qt10 is partial (4 of 7 chunks): by the committed rule it is not analysed (`expa_followup_qt10.json` records the completion only). On-battery sleep restored to 120 min |

## 2026-12-02: A1_qt10 rerun of chunks c004–c006 (cap 10; hard stop 21.41, compute stop 23.41)

| time | event |
|---|---|
| 08:51 | fetch-first backups and rerun plan committed (`8c47b8c`); `launch_qt10_rerun.sh` started (session `lq10r`): A100 request every 12 min until 18:00; laptop on AC, sleep off |
| 08:54–10:37 | seven A100 requests refused; session `lq10r` granted on the 8th (A100-SXM4-40GB); setup at `8c47b8c`; locked vLLM setup 3 min (lock matched exactly); engine check passed; staging 74 chunks (Qwen-thinking bank + A1_qt10 c000–c003) in 283 s; launched 10:48; supervisor with batched fetch-first backups (hard stop 21.41, compute stop 23.41) |
| 10:48–11:22 | prompt gate 13 s; qwen step 1,744 s (c004–c006 only, exit 0); backups kept up (batched); job exited; local archive verified; **runtime stopped** 11:19:48; Drive verified; **nothing incomplete**. Balance 25.89: rerun **5.52 units** of 10. c000–c003 byte-identical to the recorded hashes; provenance in `artifacts/expab/ops/a1_qt10_chunk_provenance.json`. On-battery sleep restored to 120 min |
