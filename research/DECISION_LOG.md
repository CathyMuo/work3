# Work 3 decision log

## 2026-11-05: Bootstrap after scoping

Scoping report: local `工作三_选题调研.md` (user's machine). Candidate A (PBRO) is
recommended, B (perturbation-invariant RL) is the fallback; C (training-free replay
instability) is at most an add-on; D/E are excluded. No protocol, gate, or run is
registered. Venue: ICML 2027 primary, SIGIR 2027 alternative, decide by 2026-12-15.

Decision: `BOOTSTRAP_REPOSITORY_SCOPING_ONLY`.

## 2026-11-05: Publish repository

The user chose a public GitHub repository from the start
(`https://github.com/CathyMuo/work3_byd`). Direction and venue still await
confirmation; nothing is registered.

Decision: `PUBLISH_PUBLIC_REPOSITORY`.

## 2026-11-05: Drop PBRO and re-scope

The user dropped direction A (PBRO) and asked for a new survey of hot, solid
directions, with recursive self-improvement (RSI) in view. The new local report is
`工作三_选题调研_v2_RSI.md`. The candidate area is zero-data self-evolving
(self-play) search agents, with Dr. Zero as the planned baseline. Method details
stay local until the user confirms. Nothing is registered.

Decision: `DROP_PBRO_RESCOPE_TO_SELF_EVOLVING_SEARCH`.

## 2026-11-06: Confirm direction; freeze P0 and P1

The user confirmed the re-scoped direction (zero-data self-evolving search agents; method details
private until arXiv; ICML 2027 primary). Dr. Zero is pinned at
`98c4a6dd2495e85d8b4d947ab4c030e540c922c5`.

- P0 frozen in `research/protocols/P0_drzero_reproduction.md`: PASS iff the
  iteration-3 seven-dataset average EM ≥ 0.306 (paper 0.326 − 0.020); computed only
  by `work3/p0_gate.py`.
- P1 frozen in a protocol file on local branch `private/p1-ncp` (unpublished until arXiv). SHA-256 of that file:
  `4727861905cb818eb5b39eb2874c22e350fc89a4ffb7751e5b33e57c4e7b6322`.

No P0 or P1 data exist at freezing time.

Decision: `FREEZE_P0_P1_GATES`.

## 2026-11-06: Rename repository and publish everything

At the user's request the GitHub repository was renamed from `work3_byd` to
`https://github.com/CathyMuo/work3` (old URLs redirect) and the home directory
moved to `/mnt/wh/RAG/work3`. The user chose to keep Work 3 fully public like
Work 2, including the P1 protocol and later method code. The private branch was
fast-forwarded into `main`; `research/protocols/P1_noise_diagnosis.md` is
unchanged, so its SHA-256 still equals the value recorded above (its header
sentence about living on a local branch is now historical).

Decision: `RENAME_TO_WORK3_AND_PUBLISH_ALL`.

## 2026-11-06: Fix the P0 workflow after factory audit #1 (tag `p0-r1`)

The factory audited the P0 workflow before any run. Verified on the pinned code
and fixed:

- Blocker: missing `data/test_1200.parquet`. `prepare` now builds a stratified 1200-row subset.
- Blocker: `prepare` failed offline. Local parquet files are now used through a runtime `hf_hub_download` substitute; upstream files are untouched.
- Risks: unbounded evaluation batch (now 256); global `pkill` that would kill another project's retriever (cleanup now kills only environment-tagged processes); hard-coded ports 8000/8001 (now configurable, default 8100/8101); missing `lsof` (upstream port kills disabled, ports checked in `check`).
- Added: the stage waits until the retriever answers, instead of upstream's fixed 30 s.

All of these are recorded in the P0 protocol addendum dated 2026-11-06. The gate
and training setup are unchanged.

Accepted for P1: the replay code must report per-rollout consistency between
assistant-turn token boundaries and the re-tokenised text (the rollout-alignment
caveat in the pinned upstream fix). This is reported only and is not a gate.

Decision: `P0_WORKFLOW_FIX_P0_R1`.

## 2026-11-06: Release the P1 implementation (tag `p1-r1`)

Added the P1 rollout and replay code (`work3/p1_agent.py`, `work3/p1_run.py`),
the frozen-rule summary (`work3/p1_summary.py`), the upstream prompt parity
check (`work3/p1_parity.py`), `scripts/p1/run_p1.sh` and
`docs/factory/P1_guide.md`. The summary script is committed before any P1
rollout, as the protocol requires.

Implementation details the protocol left open are recorded in its addendum
dated 2026-11-06. The text before the addendum still matches the recorded
SHA-256.

The factory audit's trajectory-consistency request is covered by
`p1_parity.py`. On synthetic episodes (multi-query search, 5-turn limit, no
tool call), the rendered prompts matched upstream incremental construction
4/4, in both text and token ids.

Decision: `RELEASE_P1_IMPLEMENTATION_P1_R1`.

## 2026-11-06: Freeze P2 and release its implementation (tag `p2-r1`)

P2 is frozen in `research/protocols/P2_ncp_pilot.md` before any P0, P1 or P2
data exist. Three arms differ only in the proposer difficulty term:

- Dr. Zero: reuses the P0 run.
- Beta smoothing: n = 7, a deliberately generous budget for the baseline.
- NCP: the Dr. Zero term × the signal share w estimated from two same-prefix
  replays per solver rollout, as in P1.

GO iff all three hold:

- iteration-3 average EM(NCP) − EM(Dr. Zero) ≥ 0.020;
- EM(NCP) − EM(Beta) ≥ 0.010;
- NCP shows no decline from iteration 2 to 3.

P2 runs only if P0 is PASS and P1 is GO.

Code:

- `work3/ncp_reward.py`: drop-in proposer reward.
- `work3/p2_gate.py`.
- `scripts/p2/run_p2.sh`: one git worktree per arm, sharing P0's seed, test and
  validation files.
- `run_p0.sh` gains `P0_REWARD_ARM`. The default behaviour is unchanged
  (checked by a patch dry run).
- `docs/factory/P2_guide.md`.

Decision: `FREEZE_P2_RELEASE_P2_R1`.

## 2026-11-09: Factory feedback #2 fixed (tags `p0-r2`, `p1-r2`, `p2-r2`)

P0 started at the factory on 2026-11-09. The factory found five deterministic
failures on the documented path; all were verified on the pinned code:

- the retriever returns 500 without `return_scores`, so the readiness probe
  never succeeded;
- Hydra resolves a relative `--config-path` against `main_ppo.py`;
- `sglang[all]` pulls compressed-tensors 0.15, which needs transformers ≥ 4.53;
- uvloop 0.23 breaks verl's `get_event_loop()`;
- a module-level typing alias in `p1_agent.py` fails on Python 3.9.

Fixes:

- probe sends `return_scores`;
- absolute `CONFIG_PATH`;
- pinned and checked environment;
- a `get_event_loop` fallback in `ncp_reward.py`;
- `typing` aliases (all modules import and all tests pass on 3.9).

The factory's two local edits are merged.

Throughput, in response to the user's request:

- The proposer's in-trainer SGLang memory goes from 0.25 to 0.45. The reward
  server stays at 0.25. Evaluation memory goes from 0.5 to 0.6.
- The retriever wrapper records latency, so time spent waiting on search can
  be measured.
- The low-power rollout tail is latency-bound (sequential 5-turn
  generate→search). It is documented as expected rather than "fixed".
- The `undefined function` warnings are proposer sampling errors, not a schema
  mismatch. They are left as is, because P0 must not change prompts.

Added a read-only progress board, as Work 2 has: `work3/board.py` and
`scripts/run_board.sh` (port 8766). It shows the research briefing from
`research/` and live progress from run directories. P0 protocol addendum
2026-11-09 records items that touch the setup. Gates are unchanged.

Decision: `FACTORY_FEEDBACK_2_FIXES_R2`.

## 2026-11-09: Board training curves (tags `p0-r3`, `p1-r3`, `p2-r3`)

The user asked for the board to show training curves and other metrics. Added a
"训练曲线" view to the read-only board:

- every numeric metric from verl's per-step console lines, parsed
  incrementally and cached, grouped and selectable;
- presets for common metrics, validation EM, and timing / throughput;
- three-iteration overlay, with the step axis reset within each iteration;
- smoothing and hover values;
- the proposer reward series;
- P2 reward-log curves: difficulty, w, η, k distribution, tokens and seconds;
- in-memory 10-second history of GPU power, utilisation and memory, and of
  retriever latency and request rate.

Run scripts are byte-identical to the r2 tags, so switching tags mid-run is
safe. No gate, protocol or experiment setting changed.

Decision: `BOARD_TRAINING_CURVES_R3`.

## 2026-11-09: Board redesign for clarity (tags `p0-r4`, `p1-r4`, `p2-r4`)

The user found the board too crude: P0 showed 22 flat stage chips, and the
research page only dumped project files. They asked for an intuitive progress
view and a research explanation clear enough to present to the advisor.

Progress tab:

- a research roadmap (P0 → P1 → P2 → main experiments → submission) with
  status, frozen gate and key result for each phase;
- one overall progress bar per run, with the remaining time and the expected
  finish clock time;
- a plain-language "now running" box showing the within-iteration step count;
- one lane per iteration with four segments (proposer training, question pool,
  solver training, evaluation), sized by duration and showing EM on the
  evaluation segment;
- raw stages, retriever, alerts and logs moved into a collapsible section.

New 研究说明 page served from `research/briefing.html`, a curated
advisor-level briefing:

- background, the problem and the evidence (Dr. Zero Table 3);
- the variance decomposition, the same-prefix replay and NCP, with two
  diagrams and an illustrative reward table;
- how it differs from related work;
- the staged design with gates;
- contributions, risks and timeline.

The previous file dump is now 项目记录.

Run scripts are unchanged since r2, so switching tags is safe while P0 runs.

Decision: `BOARD_REDESIGN_R4`.

## 2026-11-09: Speed analysis after factory feedback #3 (tags `p0-r5`, `p1-r5`, `p2-r5`)

Factory timing: a proposer step takes about 452 s, of which about 429 s (94%)
is the proposer-reward rollout (5 multi-turn solver attempts per question on
the separate reward SGLang server); the update takes about 23 s. Raising the
in-trainer rollout memory (r2) gave no measurable gain, because that is not
the engine doing the reward rollout. Batch sizes are not worth changing, and
GPU 0 is full at the training peak. HRPO's hop grouping works as designed: it
standardises rewards within `data_source` hop groups, but it is an advantage
computation, not a rollout scheduler.

The factory saw GPUs 2 and 3 idle. That contradicts SGLang 0.4.6.post5's DP
controller, which places DP1 on GPUs 2–3 and round-robins requests, so it is
not acted on blindly.

Changes:

- in-trainer rollout TP 2 → 1 (four engines; mainly speeds up solver stages
  and evaluation);
- reward server layout made explicit (`REWARD_TP` / `REWARD_DP`, upstream
  default kept) and started with `--enable-metrics`;
- read-only `run_p0.sh probe` (process-to-GPU map, reward-server layout and KV
  capacity, queueing, retriever latency, with a verdict);
- the board shows reward-server load and bases the remaining-time estimate on
  the latest five step times;
- atomic `patch`, so the factory can apply r5 without stopping the running
  stage.

The reward-server layout will be decided from the probe output: DP not used →
tp 1 × dp 4; KV-bound → revisit memory; latency-bound tail → accept.

Recorded in P0 addendum 2026-11-09 (b).

Decision: `SPEED_R5_TP1_AND_PROBE`.

## 2026-11-10: OOM at proposer step 16; restore 0.25 and add crash recovery (tags `p0-r6`, `p1-r6`, `p2-r6`)

The factory's p0-r2 run of the iteration-1 proposer hit CUDA OOM on GPU 0 at
step 16/50, inside verl's FSDP→SGLang weight hand-off. No checkpoint existed
(upstream saves every 25 steps). The cause is our own r2 change: raising the
proposer's in-trainer SGLang memory fraction to 0.45. It brought no speed-up,
since the time goes to the separate reward server, and it removed the
headroom GPU 0 needs as training-side activations grow with longer proposer
responses.

Changes:

- the fraction returns to the upstream 0.25;
- checkpoints every 10 steps, keeping the latest 2;
- re-running an iteration skips finished sub-stages and resumes training from
  the latest checkpoint; proposer iterations 2–3 switch to `resume_mode=auto`
  only when they already have their own checkpoints.

Verified with a patch dry run and a stub-script crash-recovery simulation.

The ConnectTimeout retries seen before the crash come from the reward client's
connection burst to the reward server. They are retried successfully and are
unrelated to the OOM. The KV cache is preallocated and does not grow with
request volume; the growing quantity is the training-side activation peak.

Recorded in P0 addendum 2026-11-10. Gate unchanged. The factory restarts P0
from iteration 1.

Decision: `OOM_FIX_R6`.

## 2026-11-10: Speed review after factory feedback #5 (tags `p0-r7`, `p1-r7`, `p2-r7`)

Factory results:

- p0-r6's TP-1 in-trainer rollouts cut a proposer step from 452 s to 274 s
  (39%), with even memory across the four GPUs. Kept.
- Probe: reward server running mean 9.7, queue 0, KV use 5%, every GPU busy
  26–30%. Data parallelism works and the server is latency-bound, so it stays
  at the upstream tp 2 × dp 2 (TP lowers single-sequence latency).

What remains is the synchronous-RL tail. A step waits for its slowest few
multi-turn trajectories: up to 5 generate→search turns with up to 2560 new
tokens each.

The factory's "batch by hop" proposal (A) and probe-then-batch (B) are
rejected. SGLang batches continuously, and concurrency is far from saturated,
so the step time ≈ the longest trajectory; running hop groups one after
another would add their tails. Raising `max_parallel_calls` (C) is irrelevant:
it limits tool calls per turn. HRPO's hop grouping acts only on the advantage
computation, as designed.

Fixes in r7:

- `check` ran `set_event_loop(None)` before `get_event_loop()`, which fails on
  every uvloop version. It now reproduces the runtime situation in a fresh
  interpreter.
- The retriever stats separate service time (requests arriving with ≤ 2
  others in flight) from end-to-end time including queueing; the probe judges
  retrieval only on the former.

Training path unchanged: patch output is identical to r6.

Decision: `SPEED_REVIEW_R7`.

## 2026-11-10: Second proposer OOM (step 30); micro-batch 1 and stage ETAs (tags `p0-r8`, `p1-r8`, `p2-r8`)

The iteration-1 proposer under p0-r7 hit OOM in the actor backward pass at
step 30. This was not the static SGLang reservation fixed in r6. It was the
training-side peak, which grew from 42 GB to 59 GB as proposer responses
lengthened (rewards 0.128 → 0.532). Checkpointing every 10 steps kept
`global_step_20`.

Fix: the actor-update and log-prob micro-batch goes 2 → 1. Same mini-batch and
optimiser steps; half the tokens per pass, so half the length-dependent peak.
The cost is negligible, since the update is about 5% of a step. The bound
holds for iterations 2–3 because sequence length is capped.

Rejected: CPU retrieval (a flat CPU index scans about 64 GB per query under
bursty load). `expandable_segments` is an opt-in fallback only.

The board, at the user's request, now shows:

- the current stage's remaining time and finish clock;
- per-segment and per-iteration totals (done and remaining);
- per-phase P0 / P1 / P2 remaining time, with P2 arms estimated from P0's
  measured stage times;
- a warning when any GPU exceeds 93% memory.

Recorded in P0 addendum 2026-11-10 (b).

Decision: `OOM2_MICROBATCH_R8`.

## 2026-11-10: Step ETA on the board's current-stage card (tags `p0-r9`, `p1-r9`, `p2-r9`)

The user saw only a percentage in the board's "正在进行" card. The r8 ETA line
was separate from the progress bar. It also needs the board backend restarted,
since the page reloads but the backend does not.

The remaining time and finish clock now sit directly under the step progress
bar, and the sampling bar shows its own remaining time. The source depends on
what is available:

1. the mean of the latest five step times;
2. otherwise the progress bar's own rate (tqdm), which also covers
   question-pool generation;
3. otherwise the stage's typical duration.

The page falls back to tqdm's text when an older backend lacks the field. The
guide now says to restart the board after updating.

Board only; run scripts identical to r8.

Decision: `BOARD_STEP_ETA_R9`.

## 2026-11-11: A nonzero exit after a complete final checkpoint is not a failure (tags `p0-r10`, `p1-r10`, `p2-r10`)

**What happened (factory feedback #7).**

- On p0-r8 the iteration-1 proposer finished 50/50 steps in 4 h 48 min. The
  micro-batch fix held: memory stayed flat at 59 GB, and the reward went from
  0.128 to 0.616.
- It saved a complete `global_step_50`.
- Three seconds later the TaskRunner raised "DataLoader worker ... is killed by
  signal: Killed" and the run exited 1, which stopped `run_p0.sh` before
  question-pool generation.
- The cgroup recorded no OOM kill.

**What the error is not.**

- It is not a validation failure. The proposer uses `test_freq=-1`, and
  "Final validation metrics: None" is printed unconditionally.
- The killed process is the train dataloader's prefetch worker. It is
  probably still alive after the loop because `StatefulDataLoader` keeps its
  iterator for checkpointing.
- The log does not show who sent the SIGKILL during shutdown. Ray reclaiming
  the actor's children is the likely candidate. It can recur at the end of any
  proposer or solver stage.

**Decision.**

- A training stage that exits nonzero is accepted when its final checkpoint is
  complete:
  - the tracker names the final step (it is written last);
  - all rank shards are present;
  - `data.pt` is present;
  - `huggingface/config.json` is present.
- Such an exit is logged to `teardown_warnings.txt` and recorded as done for the
  board.
- Skip-on-rerun uses the same check instead of "the actor directory exists".
- Cleanup now reports untagged SGLang / Ray / verl GPU processes. The factory
  had a leftover 48–53 GB SGLang process. Cleanup does not kill such processes.

**Not adopted.**

- Lowering `data.dataloader_num_workers`. The iteration-2 and iteration-3
  proposers resume from the previous iteration's `data.pt`, which was saved
  with 8 workers. Changing the worker count risks that state no longer loading,
  and it deviates from upstream for no gain.
- Changing Ray's memory monitor. Nothing points to it.

Training settings are identical to r8.

Decision: `TEARDOWN_EXIT_TOLERATED_R10`.

## 2026-11-11: Output checks for every P0 stage, and an unattended `all` command (tags `p0-r11`, `p1-r11`, `p2-r11`)

**What happened (factory feedback #8).** On p0-r10 the iteration-1
question-pool stage exited 137 (SIGKILL). Its pool was complete: 33,923 rows,
hop split 40/30/20/10. r10 had covered only the training stages, so the run
stopped again. The user requires that unattended overnight runs never stop on
such teardown noise.

**Decision.**

- **Shared output checks.** `work3/stage_check.py` checks the output of each
  stage kind:
  - **checkpoint:** the tracker, every rank shard, `data.pt` and the HF config;
  - **pool:** the parquet reads in full, has rows, and has no empty prompt,
    data_source or answer;
  - **pool check:** the result JSON has `ok` true;
  - **HF model:** the config and every indexed shard;
  - **eval dump:** it parses, and its per-source counts equal those of
    `data/test.parquet`.
- **`run_p0.sh checked`.** Every stage of an iteration and every evaluation
  runs through `checked`. A nonzero exit continues only when the check passes
  and the output was written after the stage started (`--since`). Such exits
  go to `teardown_warnings.txt`.
- **Skipping on a re-run.** Re-runs skip on the same checks instead of "the
  file exists". Evaluations are now skipped when complete.
- **Diagnostics.** A nonzero exit appends signal, cgroup memory and dmesg OOM
  lines to the stage log, to find the SIGKILL's source.
- **`run_p0.sh all`.** It runs iter1 eval1 iter2 eval2 iter3 eval3 eval0 gate
  and retries a failing stage once after cleanup (`MAX_ATTEMPTS`).
- **Board.** It marks such stages "⚠ 收尾报错", lists them, and ignores
  durations under 5% of a stage's default when estimating ETAs. The factory's
  pool line recorded only 7 s.

**Not adopted.** A pool check counts as done only when it passed, not "has a
result". Training a solver on a pool that failed its check would waste the
night and make P0 invalid.

**Open question.** The factory's timings line `iter1_gen_data 7 137
1794360721` says this attempt ran only 7 s and ended at 09:32 CST. The pool must
therefore come from an earlier attempt. The full timings file and log were
requested.

Training settings are identical to r8.

Decision: `STAGE_OUTPUT_CHECKS_R11`.

## 2026-11-11: Root cause of the stalled P0 run: background servers held the stage's log pipe (tags `p0-r12`, `p1-r12`, `p2-r12`)

**Evidence.** Factory feedback #9 sent `timings.txt`, the question-pool log
and the pool's mtime. They show:

- **Proposer.** It finished at 11-10 19:54 with exit code 0. The stage was
  recorded only at 11-11 09:31:54, 66,706 s after it started. Feedback #7's
  "exit 1" was a misreading of a Ray teardown traceback. The "leftover
  48–53 GB SGLang" was the proposer-reward server, still running.
- **Question pool.** It was written at 14:18 after a 4 h 32 min generation,
  and recorded at 15:28:33.
- **Two short-lived next stages.** Each time, the next stage died 7 s
  (generation, 09:32) or 4 s (solver, 15:28) after the stage before it ended,
  with exit 137. That is the SIGKILL pass of a manual `run_p0.sh cleanup`
  started 10 s earlier.

**Cause.** The upstream scripts launch their retriever and reward server with
`&` and never stop them. `timed` ran `cmd | tee log`. The background servers
inherited the pipe, so `tee`, and with it the stage, waited until they died.
The factory's cleanup killed the servers. That released the stalled
orchestrator, which started its next stage just in time for the same cleanup's
SIGKILL.

**Decision.**

- **No pipe.** Stages write straight to their log file, and the console
  follows it with `tail -f`. A regression test leaves a background process
  running and requires the stage to return immediately. r11's code waits for
  that process.
- **`cleanup` stops orchestrators first.** It SIGKILLs other `run_p0.sh`
  stage runs for the same `DRZERO_DIR` before killing tagged processes.
- **One orchestrator per output directory.** A `flock` lock enforces it.
  Children of `all` share the parent's lock, and stage processes do not
  inherit the lock fd.
- **Board.** Recorded durations above 1.5× a stage's default are replaced by
  the log's evidence: 50 × mean step time, or the finished progress bar's
  elapsed time, plus 10 minutes. This is for the ETA estimates.

**Earlier releases.** The r10 and r11 output checks stay as a safety net.
They were not the cause.

Training settings are identical to r8.

Decision: `NO_PIPE_STAGE_LOGS_R12`.

## 2026-11-13: P0 PASS; multi-hop decline is the open question; start P1 (tag `p1-r13`)

**Result (factory feedback #10).**

- **Gate:** iteration-3 7-dataset average EM 0.3071 ≥ 0.306 → **PASS**. The
  gate is frozen and the verdict stands.
- **Average EM, iterations 0/1/2/3:** 0.1284 / 0.3168 / 0.3103 / 0.3071.
  Paper: – / 0.304 / 0.319 / 0.326.
- **Execution:** the whole run was unattended on r12. It took 35 h 39 min:
  27 stages, 4 automatic retries, no manual intervention.

**Reading.**

1. **Only multi-hop departs from the paper.** Single-hop mean
   (nq, triviaqa, popqa) went 0.426 → 0.455, +0.029 (paper +0.034).
   Multi-hop mean (hotpotqa, 2wiki, musique, bamboogle) went 0.235 → 0.196,
   −0.039 (paper +0.013). Our iteration-1 multi-hop score is above the
   paper's (0.235 vs 0.207); our iteration-3 score is below it (0.196 vs 0.220).
2. **The average decline is small and noisy.** It is −0.0097 from iteration 1
   to 3. Bamboogle (125 questions, −0.056) carries most of it. The average of
   the other six datasets is almost flat: 0.332 → 0.330. The
   evaluation-sampling SE of the 7-dataset average is about 0.0055, mostly
   from bamboogle. The per-dataset shifts on the large sets are well beyond
   that noise: hotpotqa −0.027 on 7,405 questions, 2wiki −0.038 on 12,576,
   popqa +0.054 on 14,267.
3. **This is one seed.** The paper also reports one run. Run-to-run variance
   is unknown, so the trend difference is not yet attributable.
4. **Hop distributions say nothing about question quality.** The 4:3:2:1 hop
   split of each pool is fixed by the seed file (`search_zero_<n>` prompts),
   so it carries no information about the questions the proposer wrote.

**Candidate causes (factory A–D).**

- **C (only 50 incremental steps) and D (solver continues from the previous
  solver)** are upstream's design. Both are reproduced exactly, so neither
  alone explains a difference from the paper.
- **A (noisy proposer reward)** is what P1 measures. P1 groups questions by k
  (successes out of n), not by hop.
- **B (multi-hop questions drift out of the solver's reach)** shows up in P1's
  k histograms of pool 1 versus pool 3.
- **E (new): the solver searches less.** Multi-hop questions need several
  searches. If self-play training rewards answering with fewer searches,
  multi-hop accuracy falls while single-hop rises. The P0 eval dumps already
  contain every trajectory, so this can be checked on CPU now.

**Decision.**

- **Start P1 now.** Its gate is unchanged.
- **Before P1, run `work3/p0_diag.py`** on the P0 eval dumps. It reports, per
  dataset and iteration: searches per question, no-search share, no-answer
  share, EM by search count, and paired iteration 1→3 flips with exact
  McNemar tests. It tests E.
- **P1 summary adds an exploratory hop breakdown** (P1 Addendum 2026-11-13,
  written before P1 data). It addresses whether A and B differ by hop. It is
  not a gate.

**What follows from P1.**

- **GO:** P2 proceeds as frozen. P0's run is the Dr. Zero arm:
  A1/A2/A3 = 0.3168/0.3103/0.3071. NCP must reach A3 ≥ 0.3271 and A3 ≥ A2.
  A GO alone does not show that noise causes P0's multi-hop decline. The hop
  breakdown and p0_diag decide how far the paper can claim that.
- **NO-GO:** the NCP direction stops, as frozen. The next direction is then
  chosen from the diagnosis, for example if E holds. That is a new survey and
  decision, made then, not now.

Decision: `P0_PASS_START_P1_R13`.

## 2026-11-13 (b): Search decline confirmed, cause open; check our own micro-batch deviation first (tags `p0-r14`, `p1-r14`)

**Evidence (factory feedback #11, `p0_diag` v1).**

- **Search calls per question fell at every iteration.**
  - Single-hop: 1.20 → 1.14 → 1.08.
  - Multi-hop: 1.56 → about 1.48 → 1.40.
  - Paired, iteration 1→3: −0.12 and −0.15 per question.
- **Multi-hop questions lost ground overall.** From iteration 1 to 3, 2,609
  flipped correct → wrong and 1,840 wrong → correct (exact McNemar
  p = 8e-31).
- **Multi-hop EM by search count.** EM with 2 calls rose from 0.315 to 0.363.
  EM with 1 call fell from 0.300 to 0.239, while the share of 1-call
  trajectories grew from 62% to 74%.
- **Statistics leave out repeated question text.** Questions whose text
  repeats within a dataset (about 2,100, mostly popqa) are dropped, so the
  per-dataset EMs differ slightly from the gate's.

**What the factory's reading over-states.**

1. **Not "noise vs. strategy".** E is a solver behaviour. A (a noisy
   proposer reward) is a possible upstream driver of what the solver is
   trained on. The two are not exclusive, and P1 still tests A as frozen.
2. **Search *calls* are not retrieval.** One call may carry several queries,
   and v1 did not count queries.
3. **EM by search count is observational.** The model chooses when to search
   again, so these buckets are selected, not assigned. The 1-call bucket's
   falling EM fits a shift of answerable questions to premature answers, but
   does not prove it.
4. **"chars" is the solver's response length on benchmark questions**, not
   question length. It says nothing about B.
5. **Transcription error.** The factory's table contained values (`0.000`)
   that the script's 2-decimal format cannot print. The JSON file is now
   requested instead.

**Our own deviation, a candidate cause.** verl's default `loss_agg_mode`
`token-mean` averages over the tokens of one micro-batch, then over
micro-batches.

- p0-r8 cut the micro-batch from 2 to 1 to avoid an OOM, for proposer steps
  21–150 and every solver. Each response is then length-normalised on its
  own.
- This per-sequence weighting is the bias Dr. GRPO describes. Short correct
  responses gain per-token weight and long wrong ones lose penalty. That
  pushes toward fewer searches.
- Upstream's micro-batch 2 normalises over random pairs, which is weaker.
- The 2026-11-10 note called this difference "tiny". Given E, that judgement
  must be tested, not assumed.

**Decision.**

1. **`p0_diag` v2 (CPU).** It reports queries per question and per call, and
   whether the gold answer (from `data/test.parquet`) appears in any retrieved
   passage. It splits wrong answers into "gold never retrieved" (premature
   stop, or search went astray) and "gold retrieved" (reading or reasoning
   failure), and reports flips by search change.
2. **P1 runs as frozen.** It is unchanged and runs next.
3. **`run_p0.sh ablate` after P1.**
   - It retrains the iteration-3 solver exactly as in P0 (from
     `solver_iter2_hf` on pool 3) twice: once with micro-batch 2, once again
     with micro-batch 1 as a noise floor.
   - It evaluates both and compares them with P0's iteration-3 solver.
   - Outputs go to separate directories.

**Pre-registered rule for the ablation, written before any ablation data.**

- **Runs:**
  - M1 = P0's iteration-3 solver;
  - R1 = the micro-batch-1 retrain;
  - R2 = the micro-batch-2 retrain.
- **Metrics:**
  - EM_mh = the mean over hotpotqa, 2wiki, musique and bamboogle of
    per-dataset EM, from `p0_diag_ablate.json`;
  - S_mh = multi-hop search calls per question.
- **Noise floor:** d0 = |EM_mh(R1) − EM_mh(M1)|.
- **CONTRIBUTES** if EM_mh(R2) − EM_mh(R1) ≥ max(0.015, 2·d0) and
  S_mh(R2) > S_mh(R1). Then:
  - our micro-batch deviation contributes to the multi-hop decline;
  - P2 cannot reuse P0 as the Dr. Zero arm under the current setting;
  - how to restore upstream's weighting without the OOM is decided then.
- **NO EVIDENCE** otherwise. Then E is treated as a property of the Dr. Zero
  self-play loop in our setup.
- **Limits.** One retrained iteration measures the solver-side effect of one
  iteration only. It cannot cover the cumulative effect over three
  iterations, or the effect on the proposer.

**What does not change.**

- The P0 verdict.
- The P1 protocol and gate.
- The P2 protocol.

P2 does not start before both P1 and the ablation are in.

Decision: `DIAG_V2_AND_MICROBATCH_ABLATION_R14`.

## 2026-11-13 (c): Board shows progress, ETA and curves for every stage (tags `p0-r15`, `p1-r15`, `p2-r15`)

**Problem.** The user reported that training curves appeared only for the
iteration-1 proposer. Other stages showed no curves and no usable progress.

**Gaps found.**

- **Evaluation and P1 had no progress signal.** Evaluation stages and P1
  pools fell back to "typical duration" guesses.
- **The step-line parser was fragile.** It failed on numpy-2 / tensor reprs
  (`np.float64(0.5)`), and the ETA path ignored them.
- **Ablation stages were not on the board.**

**Changes.** No experiment setting changes; this is the board, plus one
start-time file per stage written by `run_p0.sh` and `run_p1.sh`.

- **Progress per stage kind:**
  - training: steps / 50, ETA from the latest five step times;
  - question-pool generation: the generation bar, ignoring model-loading and
    CUDA-graph bars;
  - evaluation: verl's per-batch "validation generation end" lines, 203
    batches of 256 questions;
  - P1 pools: question records and lucky re-runs, from the JSONL files, with
    the k histogram so far;
  - other stages: typical duration since `logs/<stage>.start`.
- **ETA fallback.** When no start time exists, the board estimates the rate
  from its own observations.
- **Curves.** Every training stage is listed with its recorded step count.
  The numeric parser accepts numpy / tensor reprs, and the page flags step
  lines it cannot parse.
- **New curve sections.** Evaluation EM curves per dataset and iteration,
  with the paper's averages. An ablation table compares P0's iteration-3
  solver with the retrained micro-batch 2 and 1 solvers.
- **Ablation card.** A separate "P0 消融" run card has its own lanes and
  compare overlay.
- **Verification.** Checked on a synthetic run directory in the factory's log
  formats (plain, numpy-2, and ANSI-coloured step lines; generation and
  evaluation logs; a running ablation; a running P1 pool) in the browser.
  There are 8 new unit tests.

Decision: `BOARD_ALL_STAGES_R15`.

## 2026-11-13 (d): Multi-hop loss is a retrieval-recall loss; order unchanged (P1, then the ablation)

**Evidence (factory feedback #12, `p0_diag` v2).** The JSON was announced but
not attached; the numbers below are the factory's.

| Multi-hop, iteration | EM | gold retrieved (R) | wrong, never retrieved | wrong, retrieved |
| --- | --- | --- | --- | --- |
| 1 | 0.281 | 0.470 | 0.481 | 0.238 |
| 3 | 0.246 | 0.404 | 0.547 | 0.206 |

**Decomposition.**

- Accuracy given retrieval, (R − wrong & retrieved) / R, is unchanged:
  0.494 at iteration 1, 0.490 at iteration 3.
- Accuracy without retrieval, (1 − R) − wrong & never retrieved, is 0.049 at
  both.
- So ΔEM ≈ 0.49 × ΔR = −0.032, against an observed −0.035. The multi-hop loss
  is almost entirely lower recall, not worse reading.
- Single-hop recall rose from 0.692 to 0.712, and accuracy given retrieval
  from 0.643 to 0.670.
- Queries per multi-hop question fell about 21%, from 1.556 × 1.153 = 1.79 to
  1.404 × 1.009 = 1.42.
- Gold retrieval is a lenient proxy: the normalised gold string appears in a
  retrieved passage.

**What the factory's reading gets wrong.**

1. **Queries per call collapsed mostly from the base model to iteration 1**
   (1.45–1.82 → about 1.0). That is the iteration whose EM rose 2.5×, and
   whose no-answer share fell from about 0.50 to 0.02–0.09. The base model
   mostly overran the 2,560-token response budget. Fewer queries per call is
   largely the model learning to fit that budget, which is the upstream
   setting the paper used too. It cannot by itself explain iteration 1→3.
   From iteration 1 to 3, multi-hop queries per call moved only 1.15 → 1.01;
   fewer calls and fewer queries together cut recall.
2. **Tool responses are not truncated.** At the pinned commit, upstream's
   SGLang rollout path, the one Dr. Zero uses, does not reference
   `max_tool_response_length` (`sglang_rollout.py` and `schemas.py` were
   checked), and the search tool's formatting has no length limit.
   Truncation therefore does not explain the query collapse.
3. **"chars" is the solver's response length.** It is still not evidence for B.

**Decision.**

1. **P1 first, then `run_p0.sh ablate`, as decided in (b).**
   - P1 is the frozen, half-day test of whether NCP's premise holds.
   - The ablation decides whether P0's multi-hop decline comes from our
     micro-batch deviation.
   - P2 needs both, so the shorter decision goes first.
   - The GPUs are currently used by Work 2.
2. **NCP does not pivot to fix a length bias.**
   - Loss normalisation (Dr. GRPO) is prior work, not our contribution.
   - If the ablation finds CONTRIBUTES, the corrected weighting becomes the
     shared base of all P2 arms. The Dr. Zero arm is then re-run under it, and
     NCP is tested on top only if P1 is GO.
   - If NO EVIDENCE, recall collapse is a property of the self-play loop. It is
     then a finding in its own right, worth a direction of its own if P1 is
     NO-GO.
3. **P2 reports the search behaviour of every arm** (P2 Addendum
   2026-11-13, exploratory). Whether NCP changes recall is then measured
   rather than argued.
4. **P0 in the paper.** Report it as a reproduction within the frozen
   tolerance (0.307 vs 0.326). Disclose in the appendix:
   - the full per-iteration, per-dataset trajectory;
   - the multi-hop divergence from the paper and the recall decomposition;
   - our micro-batch deviation, with the ablation result.

Decision: `RECALL_DECOMPOSITION_ORDER_UNCHANGED`.

## 2026-11-16: P1 NO-GO; the NCP direction stops; run the ablation, then re-survey (tags `p0-r16`, `p1-r16`, `p2-r16`)

**Result (factory feedback #14; `research/results/P1_summary_20261116.json`).**

| | pool 1 (base solver) | pool 3 (solver_iter2) | pooled |
| --- | --- | --- | --- |
| questions | 1,500 | 1,000 | 2,500 |
| eta(k=1) | 0.680 | 0.679 | 0.680 |
| eta(k in {3,4}) | 0.692 | 0.742 | 0.718 |
| difference | −0.012 | −0.063 | −0.039, 95% CI [−0.123, +0.049] |

- **Primary (a)** holds: eta(k=1) ≥ 0.35.
- **Primary (b)** fails. Its CI upper bound, +0.049, is far below the
  required +0.10, and both pools are negative.
- **Secondary:** (c) false; (d) 0.293 < 0.30.
- **Validity:** parity 6,000/6,000; new-search replays 18.7% < 20%; no
  problems.
- **Verdict: NO-GO.** Per the frozen rule, the NCP direction stops and P2 is
  cancelled.

**Reading.**

1. **The noise share is high but flat in k.** It is about 0.7 in every k
   group and in every hop group (the hop CIs overlap). NCP's weight
   w = 1 − eta would therefore be nearly constant, and NCP would reduce to a
   rescaled Dr. Zero reward. The mechanism NCP needs, noise concentrated
   where the reward is highest, is absent. This is more than a missed
   threshold.
2. **eta ≈ 0.7 should not be quoted as an intrinsic limit of self-play.**
   - It measures the variance from regenerating the final turn at
     temperature 1 with permuted passages.
   - Pool 1's own new-search rate, 28.3%, inflates it.
   - Unreplayable originals, counted as zero noise, deflate it.
3. **The pool comparison is confounded.** Pool 1 and pool 3 differ in both
   the pool and the reward solver.
4. **Few questions carry a training signal.** Even solver_iter2 never solves
   55% of pool-3 questions and always solves 21.6%. Only about 23% (k 1–4)
   give a nonzero GRPO advantage; pool 1 with the base solver gives 35%.
5. **P1 does not explain P0's multi-hop recall collapse.** It rejects one
   specific mechanism, the proposer drawn to lucky k = 1 questions.

**Decision.**

1. **Stop NCP; cancel P2.** The P2 guide is marked cancelled and the board's
   roadmap shows it.
2. **Run `run_p0.sh ablate` next.** Its pre-registered rule is in 2026-11-13
   (b). It is now the key input for the next direction:
   - **CONTRIBUTES:** the recall collapse is largely our micro-batch
     artifact. It is not a direction by itself.
   - **NO EVIDENCE:** "retrieval-recall collapse in self-evolving search
     agents" enters the re-survey as the lead candidate.
3. **Re-survey for a new direction, as frozen.** Inputs:
   - the P0 recall decomposition;
   - P1's flat noise;
   - the low share of informative pool questions;
   - the ablation verdict.

   The direction is chosen after the ablation. Nothing else runs at the
   factory until then.
4. **Records are kept.** Whether P0 and P1 appear in a new paper, for example
   as a negative result on reward noise, is decided with the new direction.
5. **Venue.** ICML 2027 (about 01-16 abstract) is now tight. The 12-15 venue
   decision stands; SIGIR 2027 remains the alternative.

Decision: `P1_NO_GO_STOP_NCP`.


## 2026-11-16 (b): Micro-batch ablation NO EVIDENCE; diagnose multi-hop evidence acquisition

Factory feedback #15 supplied the complete JSON regenerated from the two evaluation
dumps. Archive: [P0 ablation](results/P0_ablation_20261116.json).

| Run | Multi-hop EM (four-dataset macro) | Multi-hop EM (pooled) | Gold-string hit (pooled) | Search calls/question (pooled) |
| --- | ---: | ---: | ---: | ---: |
| P0 iter1 | 0.235033 | 0.280549 | 0.469904 | 1.556079 |
| M1: P0 iter3 | 0.196096 | 0.246391 | 0.404025 | 1.403678 |
| R1: micro-batch 1 | 0.190959 | 0.243060 | 0.394962 | 1.372141 |
| R2: micro-batch 2 | 0.194571 | 0.248612 | 0.396695 | 1.212411 |

The preregistered macro EM gap is +0.003612, below
max(0.015, 2 × 0.005138) = 0.015. Pooled search calls fall by 0.159730
instead of rising. Both requirements fail. **NO EVIDENCE.** The returned
table's +0.005552 uses pooled EM. The reported McNemar tests compare each
retrain with M1 and do not establish equivalence. The gate covers the third
solver iteration from one shared checkpoint and pool, leaving earlier and
proposer-side effects unresolved.

Both retrains have around 39.5–39.7% gold-string hits versus 47.0% for
iteration 1. Search-call count alone cannot describe retrieval behavior.
The ablation does not identify the effect of stopping, query content, or
which training data caused the decrease. Check bridge and answer evidence
on benchmarks with annotated supporting documents.

Decision: **Make evidence acquisition across self-play rounds the lead
candidate.** Start with paired, offline step-level diagnosis on existing
traces. If warranted, replay both checkpoints on common states with the
same retriever, first observation, and query/token budget. Separate the
decision to continue from the evidence acquired by a query. To test a
self-play-specific claim, cross early/late checkpoints with early/late
question pools or use a matched fixed-pool control. Set confirmatory metrics
and gates before collecting intervention data. Question-pool signal sparsity
remains a fallback candidate. No new training is scheduled.

[SearchMaster](https://arxiv.org/html/2608.01822) already studies self-play
depth drift. [Retrieval, Reward, and Training Protocols](https://arxiv.org/html/2605.27881v1)
already reports query-recall decreases and uses matched search history in
supervised search RL. A Work3 method needs evidence of a self-play feedback
mechanism and a repair that improves evidence coverage and EM at matched cost.

Automation: six train/convert/eval stages returned zero, followed by an
empty text report and absent JSON. The exact report-process failure is
unknown. The launcher now writes stdout and stderr to a named log and
offers a CPU-only summary command to recover from existing dumps.

Decision: P0_ABLATION_NO_EVIDENCE_DIAGNOSE_EVIDENCE_ACQUISITION.


## 2026-11-17: Register the offline retrieval diagnosis after factory feedback #16

The factory reproduced the ablation summary from saved dumps without using GPUs.
The registered ablation verdict is NO EVIDENCE. The seven-dataset 0.310700
reported today is the deduplicated diagnostic EM; the formal full evaluation
remains 0.3071. Archived 2->micro2 paired multi-hop counts are 1,874 losses and
1,661 gains, McNemar p=0.000362; the hand-transcribed line differs. The independent
micro1 retrain also drops from iteration 2. Neither test identifies the effect
of earlier training rounds or establishes equivalence of the micro-batches.

Run the new CPU-only retrieval diagnostic on the saved P0 trajectories. The
primary endpoint is paired change in coverage of all annotated support titles
at query budget 2, macro-averaged over HotpotQA and 2Wiki. Fixed budgets cut
observed prefixes; neither forced continuation nor a new training run is
involved. The protocol records coverage quality, exact sentence corroboration,
and cautious bridge/answer roles. The first-query miss cohort may prioritize
which replay to build; it is descriptive until controlled.

The factory retains full results and sends the compact summary. Home owns any
follow-up script and launch decision. [Factory guide](../docs/factory/REPLY_20261117_fb16.md)
and [frozen protocol](protocols/P0_retrieval_diagnosis.md).

Protocol SHA-256: 13be447d4afcd7ce355ba3d63a539025d88e04758e9a0b9efcc26a77dfc9a80d


## 2026-11-17 恢复固定 Wikipedia 索引主线

库存合成试验归入历史协议诊断。停止安排订单引用试验。主问题是能否用真实检索可修复的失败，改进下一轮自博弈任务分配及求解。先查同历史补证据的作用，再验证原索引的受预算查询是否可达，最后在独立训练与评测页面上比较同预算的真反馈和打乱反馈。

厂内首轮只执行 W0 CPU 输入审计。原跨轮 P0 取证比较的 INVALID_INPUT 判定保留。此轮重新建立单轮真实轨迹候选框，不从可解析子集推断 P0 退化。脚本、冻结输入和回传格式见 Wikipedia RSI 厂内指南。

## 2026-11-18 家服冻结 W1 回放

将研究目标收束为同训练预算下，哪些真实搜索失败带来跨页面学习收益。W0 与 W1 先核验有效输入、解码历史和证据特异救回。新增真实无关段落与空列表对照，独立记录裸历史原答案复现。W0 每数据集须有 60 个候选，W1 每数据集至少 40 个可回放题，门槛在首次真实运行前确定。W1 只用公开支持句做诊断。

等 W1 读数后决定是否验证原索引的实际查询，之后再安排等预算训练和跨页面迁移。[家服指南](../docs/RSI_wikipedia_home.md) · [冻结协议](protocols/RSI_wikipedia.md)

## 2026-11-18 反馈 22 后复审 HotpotQA 引用包

初次 W0 未通过。HotpotQA 的 7,175 条有效轨迹里，5,138 条触发支持句不齐，另有 2 条未匹配引用。2,035 条完整；其中 1,282 道做错，63 道已有完整支持句，1,209 道在同轮返回里找不齐缺句的来源，10 道符合候选条件。2Wiki 总池 393 道，60 是抽样上限。

家服逐题核对了 7,405 条 HotpotQA 官方 fullwiki 和 distractor dev 记录。旧包 5,317 道缺支持句，补齐官方原句后剩两道。W0b 在相同评测输入、缓存和门槛下验证这个输入修复。如候选仍不足，再评估扩展真实缓存来源。W1 完整回放、后续真实搜索和训练待各自准入。库存合成指针实验继续停用。[厂内 W0b 指南](../docs/factory/RSI_wikipedia_W0b.md)

## 2026-11-18 反馈 23 后执行 W0c

W0b 的 HotpotQA 完整引用由 2,035 增至 7,172，同轮合格候选 10 增至 43。4,938 道缺证据失败中仍有 4,895 道找不齐缓存来源。2Wiki 整套分母复现。保留原双数据集门槛，执行一次 0–2 轮真实缓存扩展，并验证同轮基线和来源散列。两侧达标才执行 CPU 历史重建。若缓存扩展仍不足，后续以原索引上的前瞻性受预算检索诊断为候选，避免继续用旧日志的可恢复性替代实际动作验证。[厂内 W0c 指南](../docs/factory/RSI_wikipedia_W0c.md)

## 2026-11-18 反馈 24 后启动 W1 单卡回放

W0c 同轮对照 43/393 均复现，扩展池增至 288/1,137。原始准备汇总给出缺证据配对 56/59 道、证据齐全 30/29 道，全部 174 道。五道缺证据题排除，另有一道证据齐全题排除。跨轮缓存扩大可干预样本，W1 估计的是给定缓存来源与可重建历史下的直接补证据效应。

复用原准备文件和 P0 第 3 轮 3B 检查点，先做 CPU 启动检查和单卡四题冒烟，再跑全部 578 次生成。冒烟完成门槛独立于答题正确率。依据完整配对结果及格式敏感性和来源分层安排 W2 的实际查询。[厂内 W1 指南](../docs/factory/RSI_wikipedia_W1.md)

## 2026-11-18 反馈 25 后启动 W2a

W1 完成 578 次生成。真证据对等长无关段落的配对收益为 HotpotQA +26.8 个百分点，2Wiki +33.9 个百分点。三臂格式均有效时分别为 +24.4 和 +28.6 个百分点。两边各有 12 道证据特异救回。该结果建立了可审计状态下直接补证据的作用。较早缓存与同轮来源分层方向相同，HotpotQA 同轮只有 11 道，无法从分层读数判断来源效应大小。

先用原索引测一条真实查询能否取到缺句，区分原题、历史查询与支持页标题诊断。待取得证据后再做冻结作答，不扩大同类补证据回放。[厂内 W2a 指南](../docs/factory/RSI_wikipedia_W2a.md)

## 2026-11-18 反馈 26 后区分输出接口与查询内容

原检索锚点 8/8 复现。标题诊断命中任一缺句 104/115，取齐全部 93/115。严格历史查询仅执行 25/115，全部缺句命中 3/115。一次查询是当前诊断预算。固定这一预算，比较同字节解析及原生接口，并分层统计可见标题线索。先读取真实输出和命中，推断查询失败的成因；随后决定线索因果干预或冻结作答。[厂内诊断指南](../docs/factory/RSI_wikipedia_W2_query_contract.md)

同日增加可选多卡推理，把原生提示批次分给最多三个空闲 H800 上的独立副本，旧提示留在原卡。包括 CPU 输入审计、逐条索引校验、生成和检索的耗时分别测量。维持既定样本、查询预算和判据。

## 2026-11-18 反馈 27 后分解生成截断与目标线索

原严格与同输出兼容的取齐都是 3/115，原生提示为 5/115。原生臂有 52/115 达到 64 token 长度上限，33 条执行中仍有 28 条未取齐。下一轮同题测 64 对 192，同时在 192 诊断目标标题与匹配的其他标题。看板改为独立实验运行页、全局轮询、动作与进程心跳，早期 W0 从原目录只读呈现。[厂内指南](../docs/factory/RSI_wikipedia_W2_budget.md)

## 2026-11-18 反馈 28 后验证真实返回的作答收益

同提示 192 消除了本轮 49 次截断，但完整取证从 6/115 变为 5/115。目标提示对匹配其他标题在 HotpotQA 有四个配对胜例，对无提示仅净增一道，2Wiki 净少一道。旧 64 输出逐题只精确复现 75/115。暂停加 token、标题提示扩样和查询训练。下一步用 W2a 真实返回直接做冻结作答，以判断取齐证据能否在实际检索噪声和上下文限制下提升回答。[W2b 指南](../docs/factory/RSI_wikipedia_W2b.md)

## 2026-11-18 反馈 29 后验证独立页面的候选动作

W2b 标题诊断真实返回相对匹配无关提升 +25.0、+23.7 个百分点。115 道全匹配且无丢段落。标题臂完整覆盖 93 道，全部题仅答对 33 道，取齐后的作答仍有损失。旧 115 题及其子集保留诊断用途。下一步在支持标题隔离的状态比较一次原题查询与候选排序第一，并量化池中是否有一条可取齐，判别候选构造和选择的限制。[W3a 指南](../docs/factory/RSI_wikipedia_W3_candidates.md)

## 2026-11-18 反馈 30 后审计候选动作的取证上界

W3a 两数据集各 80 道，原索引锚点 8/8 复现。原题和候选第一各取齐 0/160，候选池最佳单条取齐 1/160。目标标题在可见全列表出现 75 道，截断候选出现 5 道。已知标题探针命中任一缺句 55/160，取齐 25/160。W2a 的 104/115 和 93/115 来自要求缓存可回溯的样本，W3a 不需该条件。这限制了旧取证比例的外推，新样本单次标题查询也无法判定语料缺句。

先固定这 160 道做 W3b，审计原语料逐句覆盖，分别测标题截断、问题重排和同标题加问题语境。对缺一句或多句分别按涉及支持页数分层，并检查直接标题探针有效却候选不可达的交集。两阶段使用 CPU 客户端和原检索服务。暂缓扩大候选上线、作答回放和训练，存在双数据集可执行收益后再考虑下一步。正式测试另冻结隔离的支持页。[W3b 指南](../docs/factory/RSI_wikipedia_W3_audit.md)

## 2026-11-18 反馈 31 后验证严格覆盖的含义

W3b 共执行 4,226 次查询，原题和主标题均逐题有序复现，锚点 8/8 通过。原语料下至少一条精确出现 95/160，全部 37/160。一页缺句组取齐 31/63，多页组 6/97。问题重排提高目标标题前三覆盖，两个数据集最佳首选仅各取齐 2/80。前八内的最佳单项写法分别取齐 2/80 和 11/80。主标题拼接整题后，诊断取齐从 10、15 降至 7、7。目标页证据丢在不可见和排名后的计数以命中该页任一缺句为口径。

给同一语料做一次匹配敏感性审计，将同标题相邻分段与异标题的精确定位单列。再让每个已知缺失页各查一次，以同题最佳单条作对照，确定多页题追加查询的诊断空间。暂缓改索引、放宽正式评分、调排序和 GPU 训练。若可用动作空间仍小，选题单位改为语料内可验证的失败修复，基准失败状态保留为全分母诊断。方法对照仍检验相同预算下的独立页迁移。[W3c 指南](../docs/factory/RSI_wikipedia_W3_coverage.md)

## 2026-11-23 选择离线持续强化学习方案 C

Wikipedia 双监督在数据准备门槛处收束，方法训练未开始。当前候选测试在不同任务间连续训练时，能否保留后续任务的成功采样和学习进展。C1 先验证必要性。C2 用两个种子和五个对照检验成功前缀保护。采用公开任务与本地判分器，厂内全程离线。 [冻结协议](protocols/continual_rlvr.md) · [厂内运行指南](../docs/factory/continual_rlvr.md)

## 2026-11-23 修复持续 RLVR 的输入长度校验

首次正式冒烟在模型启动时因 4 道训练提示超限中止，按 INCOMPLETE 记录。临时诊断包运行了真实四卡更新，C1 尚无正式读数。新版使用原 768 token 上限和同一聊天模板，在打包及 CPU 预检时逐条校验。只从原固定保留池替换超限训练题，保留原开发题、锚点、训练规模、生成预算和判定门槛。厂内重建 v2 数据包并完成正式冒烟后运行 C1，GO 后才执行 C2。 [恢复指南](../docs/factory/continual_rlvr.md)

## 2026-11-23 C1 正式 NO-GO 并转入 B0

r2 冒烟 GO，C1 完整结束。A 的 pass@1 从 28.91% 到 43.95%，基座 B 两组 pass@16 为 70.31% 和 69.53%，两组各净减少 3 道成功题，下降均为 1.17 个百分点。按题配对区间为 [−1.56, 3.71] 个百分点。C1 按 5 点冻结门槛判定 NO-GO，C2 未启动。

B0 先检查本地 ALFWorld 文本环境是否能构造可复验的、有实际决策后果的分支。CPU 准入只看输入可行性。 [B0 冻结协议](protocols/decision_check_b0.md) · [厂内运行指南](../docs/factory/decision_check_b0.md)

## 2026-11-24 B0 中断终态与研究收束

厂内反馈显示，`cb243f3` 在 221/240 局中断，212 局未构造出合格的检查候选，9 局通过。两个封存集各有 100 局。剩余 19 局都在同一任务类型，即使全部通过也只有 28 局，最多一类达 10 局。运行判为 INCOMPLETE，研究门槛不可达，不安排补跑或训练。失败分布定位到冻结的分支构造条件，具体筛项的淘汰数量尚未逐项记录。

为旧目录添加只读核对后归档的入口，保留原进度和逐局记录。后续单局独立限时，不改采样、筛选条件和阈值。先复核备选 A 的自然题对照输入，当前无新训练任务。 [收尾指南](../docs/factory/decision_check_b0.md)

## 2026-11-24 确认 B0 完成归档

厂内在 5e490bd 确认旧进程已不存在，直接在原目录写入 INCOMPLETE 归档，原执行提交为 cb243f3，原 221 条记录和封存清单保留。看板实显 INCOMPLETE 221/240，研究门槛仍为 UNREACHABLE。当前无待执行的厂内研究任务。

方案 A 仍待动作对照。W7 的两种补查与补查后材料的呈现比较，无法提供同一首检状态下的重读效果。先验证等预算的检索与重读在逐题结果上有可利用的互补，再考虑控制器。

## 2026-11-24 冻结预算受限强化学习同前缀试点

C1 的冻结 3B 数学基座在 384 token 下截断 349/512 条。新试点从同一未结束前缀采短答与自然长续写，用本地精确判分观察长预算反馈。冻结 256 道与 C1 无重叠的公开数学题，四卡最多两小时，只推理和判分。先过迟到正信号与同成本 RMSE 的双门槛再决定训练。 [冻结协议](protocols/budget_rlvr_paired_pilot.md) · [厂内指南](../docs/factory/budget_rlvr_paired_pilot.md)

## 2026-11-24 同前缀试点正式 NO-GO

2c3cd8e 冒烟通过，2,048 条正式面板完整。可恢复正信号 453 条，成本最大最小比 1.00793。冻结拟方法 paired_disagreement 的条件 RMSE 为 0.0158475，最强对照 full_long 为 0.0079124，误差高 100.29%。反馈正文的 62.64% 属于 short_calibrated_critic 对照。按原冻结门槛停止该候选。采集耗时约 12.5 分钟。对照成本为面板回算期望 token，后续训练表现仍未测。 [冻结协议](protocols/budget_rlvr_paired_pilot.md)

## 2026-11-24 冻结可验证反馈组合首筛

切换至离线算法题。比较同一自然失败在一过一错四格反馈下的独立通过率，用交叉差监督训练选择器。相似度、双失败、重新作答、同数据普通排序是预注册对照。阶段为 CPU 数据检查、四卡冒烟、四卡首筛。真实实验待运行。 [冻结协议](protocols/feedback_pair.md) · [厂内指南](../docs/factory/feedback_pair.md)

## 2026-11-24 补齐反馈组合数据与运行准入

厂内报告对替代执行环境完成了功能探针，缺少只读挂载与真实系统接口等原协议执行条件。加强实测预检，正式判分等待受支持的隔离环境。固定 CodeContests 上游 39 个训练分片的内容摘要，新增纯 CPU 离线验收。数据准备尚未运行，冒烟和正式首筛均无研究结果。样本门槛、方法及对照保持冻结。 [厂内指南](../docs/factory/feedback_pair.md)

## 2026-11-25 替换为内置无 mount 沙箱并封堵反馈 #60 三处缺陷

厂内反馈 #60 确认 39/39 CodeContests 分片已通过 `verify-source`（7,509,753,086 字节，SHA-256 全对，pyarrow 可读 13,328 行），但容器 AppArmor (`cri-containerd.apparmor.d`) 在系统调用层禁用 `mount(2)`，真 `bwrap` 无法启动。同时排查出原沙箱与外部 shim 的三处缺陷：用户命名空间内 uid 0 使 `RLIMIT_NPROC=1` 失效、shim 漏掉 `CLONE_NEWPID` 导致子进程泄漏到宿主机、`timeout` 仅杀父进程不回收子孙。

不放弃真实程序执行、也不申请特权容器或修改 AppArmor，而是将执行器替换为内置的无 mount 沙箱 `work3-userns-chroot-v1`：root 容器下不调用 `mount(2)`，切换为非 root 外部 UID（默认 `65534:65534`）使 `RLIMIT_NPROC=1` 真实生效、显式 `CLONE_NEWPID` 由 PID 1 原子回收、叠加内核 `seccomp-BPF` 拦截进程/线程创建与逃逸系统调用、最小化只读 chroot 根目录与写密封 `memfd`、launcher 自身限时杀私有 PID 1 并配外层 `killpg` 兜底。新增 4 秒有界预检 `probe-sandbox` 独立验证 seccomp (`EPERM`) 与无 seccomp 下的 `RLIMIT_NPROC=1` (`EAGAIN`)。方法、数据拆分、预算与去留门槛保持不变。 [厂内指南](../docs/factory/feedback_pair.md)

## 2026-11-25 放宽私有 netns 对内核默认下线隧道口（tunl0）的断言

厂内反馈 #61 确认 `7c91c28` 无 `mount(2)` 沙箱在厂内容器中正常启动，非 root uid、私有 PID 命名空间、`RLIMIT_NPROC=1`、seccomp 拦 `fork (EPERM)` 与线程拦截均已通过；仅在网络预检因内核加载 `ipip` 模块为每个新 netns 自动创建下线伪接口 `tunl0` 而触发旧的 `names != ['lo']` 名称断言。改为：launcher 在 `unshare` 后直接校验 `/proc/self/ns/net` inode 变化，同时在沙箱内通过 `SIOCGIFFLAGS`/`SIOCGIFADDR` 核验所有允许的回环及内核默认隧道接口均处于 `DOWN` 且无 IPv4 地址，并保留全部连通性探测。研究方法与门槛不变。

## 2026-11-26 停止可验证反馈组合，转向放大差距自博弈 P0a

厂内反馈 #62 确认 `80a45f7` 的 `probe-sandbox` 全部通过，但 `prepare` 在 448/1638 处 INCOMPLETE：外层 `communicate` 的 5.5 秒期限同时计入并发下网络命名空间创建的排队（`--cpu-jobs 8` 时 96 个任务中 69 个超过 5.5 秒，最长 26.72 秒），而 launcher 自身的执行计时本来就在命名空间建好后才开始。

方法复核认为 `feedback_pair_v1` 即使修好执行器也难过门槛，主要依据有四条：

- 冻结 0.5–1.5B 代码模型上，真实失败用例反馈与盲重采样打平（arXiv 2606.31511）；工作二的搜索智能体也有同样结构。
- 四格选择的收益上限低于 5 个百分点的门槛。
- 选择器是手工特征上的岭回归，方法贡献偏薄。
- 方向偏离学位论文主线。

该方向不产生研究 verdict。

工作三改为递归自我提升方向的「放大差距自博弈」：零数据自博弈中，出题奖励改为高低推理预算下的众数一致率差，伪标签取高预算众数。先冻结纯推理 P0a，在 Hendrycks MATH 训练集上检验两点：高预算一致性是否对应正确性；按放大差距选出的题，标签是否比 R-Zero 式按一致率区间选题更准。NO-GO 时转备选「可保证完备性的智能体检索」。

沙箱同时修复：外层期限改为启动预算（默认 60 秒，`WORK3_SANDBOX_STARTUP_SECONDS`）加执行限额加兜底；执行限额（墙钟、CPU、内存）可配置，默认值不变；记录每次调用耗时。 [冻结协议](protocols/amp_gap_p0a.md) · [厂内指南](../docs/factory/amp_gap_p0a.md)

## 2026-11-26 P0a 协议修订 1：采样限制在分词器范围内

厂内反馈 #63：`db4d916` 主模型冒烟 `PASS`（15 题，21 个程序成功执行，`infra` 为 0），正式 P0a 在第一批 INCOMPLETE。三张卡在 `force` 臂报 `Token id 151710/151764/151756 is out of vocabulary`，退出码中的 `None` 是仍在运行、随后被一并停止的第 0 卡。

根因是 Qwen3 的 embedding 有 151,936 行，分词器只认到 151,668。`short` 偶尔采到末尾 267 个未训练保留 id，`force` 臂把 token 原样接回提示时，vLLM 0.8.5 按分词器最大 id 校验，拒收提示。

修订内容：

- 所有臂用 vLLM `allowed_token_ids` 限制在分词器范围内（0.8.5 V1 以 GPU 掩码实现）；
- 每张卡生成前自检掩码是否生效；
- `force` 臂接回 token 前过滤并计数，作为兜底；
- 汇总报告越界计数，冒烟要求越界为 0；
- 提示长度加预算超过上下文时提前报错。

判定门槛、题目抽样、预算、种子和样本数不变。厂内需在新提交下重跑冒烟（`-v2`）后再跑正式 P0a。尚无研究读数。 [冻结协议](protocols/amp_gap_p0a.md) · [厂内指南](../docs/factory/amp_gap_p0a.md)

## 2026-11-26 P0a 协议修订 2：撤回采样掩码，改为接回过滤，并提速

修订 1（`046cea4`）厂内尚未运行。复核 vLLM 0.8.5 V1 源码发现，`allowed_token_ids` 掩码在每次批次变化时都要从非锁页主机内存整块拷到 GPU。H800 默认并发 1,024 条序列，每次约 155 MB，生成会明显变慢，与用户要求的四卡提速相悖。

修订 2 的内容：

- 采样恢复冻结设定；
- `force` 臂接回 token 前丢弃分词器范围外的 id（不对应文本）并计数；
- 汇总里的越界数只作记录；
- 保留长度检查。

同时提速：

- 每批题的 `short`、`code`（及 `think`）合并为一次生成调用，`force` 与 `verify` 合并为另一次；
- 程序执行放到线程池，与本批后续生成和下一批生成并行；
- 冒烟与正式运行都默认四卡。

判定门槛、抽样、预算、种子和样本数不变。 [冻结协议](protocols/amp_gap_p0a.md) · [厂内指南](../docs/factory/amp_gap_p0a.md)

## 2026-11-26 P0a 判 NO-GO，放大差距自博弈停止；冻结备选经复核不启动

厂内反馈 #64：提交 `1cd4447`、协议修订 2 下，主模型与副模型的冒烟均 `PASS`，正式 P0a 均完整（各 1,000 题，`infra` 全为 0，`selection_sha256` 为 `978ea2bb…`）。修订 2 的接回过滤生效：主模型生成越界 id 126 个，接回前丢弃 10 个，全程无越界报错。主模型四卡用时 974 秒，副模型 2,353 秒。

读数（8 个样本，众数准确率 / 一致率）：

| 模型 | 臂 | pass@1 | 众数准确率 | 一致率 | 无答案率 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B-Base | short | 0.667 | 0.848 | 0.712 | 0.079 |
| Qwen3-4B-Base | force | 0.320 | 0.771 | 0.352 | 0.464 |
| Qwen3-4B-Base | verify | 0.554 | 0.833 | 0.596 | 0.150 |
| Qwen3-4B-Base | code | 0.350 | 0.627 | 0.413 | 0.386 |
| Qwen3-4B | short | 0.838 | 0.895 | 0.882 | 0.058 |
| Qwen3-4B | force | 0.500 | 0.874 | 0.534 | 0.426 |
| Qwen3-4B | verify | 0.854 | 0.900 | 0.901 | 0.020 |
| Qwen3-4B | code | 0.607 | 0.708 | 0.705 | 0.178 |
| Qwen3-4B | think | 0.877 | 0.928 | 0.909 | 0.084 |

判定：

- G1 校准两个模型都通过，高一致题的众数准确率在 0.90–0.98。
- G3 规模全部不过。差距集占比最高为副模型 `think` 臂 τ=0.75 的 4.8%，门槛 10%；主模型最高为 `code` 臂的 2.2%。
- 主模型三个高预算臂的平均差距全为负（force −0.360、verify −0.117、code −0.299）。副模型只有 think +0.027、verify +0.019 为正。
- R-Zero 区间的 short 众数准确率：主模型 0.7947（n=526），副模型 0.6829（n=164）。

按冻结协议，两个模型均 **NO-GO**，放大差距自博弈停止，门槛不事后下调。

对本协议的一条自评：`force` 臂的高无答案率（0.43–0.46）主要来自续写后没有重新写出 `\boxed{}`，测到的是输出格式而非重新检查的效果。这不影响判定，因为没有这个问题的 `verify` 与 `think` 臂在 G3 上同样差一半以上。

冻结协议写明 NO-GO 时转备选「可保证完备性的智能体检索」。同日复核后不启动该备选，原因有两条：

- 方法组合已有先例。CPQ（arXiv 2506.05497）已把 Good–Turing 漏失质量与保形校准的自适应停止合在一起；2026-11 另有以任意时刻有效置信序列做停止的工作（arXiv 2611.15835）；相对完备性的保证与 Fast yet Safe（arXiv 2405.20915）的一致性风险同构。
- 停止不是约束所在。QAMPARI 上最好的管线完全召回约 32–34%，QUEST 约 5–6%，瓶颈是检索器上限，停止规则只能省开销。

同日另查了五个候选，均不采纳：校准加权的自奖励（RESTRAIN、TRUER、TTRL-Guard、DiagEvo 已覆盖）、多答案检索的逐步奖励训练（SPADER，arXiv 2606.00593）、任意预算的搜索策略（AnySearch，arXiv 2609.00813）、循环与固定题池的对照（ICML 2026 的 arXiv 2606.01075 已比较单轮与迭代）、换格式自蒸馏（整体上限约 3 个点）。

当前没有通过复核的工作三方法候选，也没有待厂内执行的任务。下一步方向待用户在「放宽投稿时间」「改论文类型」之间确定后再冻结新协议。 [冻结协议](protocols/amp_gap_p0a.md)

## 2026-11-27 选定方案 A，冻结答案先验去留检验 `answer_prior_p0_v1`

用户在三版方案（家服本地文档，2026-11-27）中同意"先做方案 A 的去留检验，12 月 4 日不过转方案 B"。方案 A 只训练查询编码器、索引不动，使检索打分不依赖答案是谁。依据是 Search-by-Answer Bias（arXiv 2611.11396）。该文的"知道"按检索器自身语言模型头定义，只在模板句上测，没有测自然段落和自信记错，也没有给修复。

去留检验在 wiki-18 全量语料、PopQA 14,267 题上，对 E5-base-v2 与 Qwen3-Embedding-0.6B 各算三项读数。认知分层用 Qwen3-4B 闭卷作答（1 次贪心加 8 个样本），分为知道、自信记错、不知道、部分知道四层。

| 读数 | 做法 | 达标 |
| --- | --- | --- |
| T1 答案替换敏感度 | 前 5 名中的主语页段落，把答案换成同关系冷门宾语；对照为把同形态的非答案片段换成同一实体；fp32 在前 20 名内重新排名 | 处理比对照多掉出前 5 至少 20 个点，n ≥ 300 |
| T2 按认知分层的召回 | 答案召回@10，不知道层按关系 × 热度五分位配平到自信记错层 | 不知道层比自信记错层高至少 8 个点，两层各 ≥ 300 |
| T3 事实更新 | 主语页原段落，同关系、同认知层内两两交叉替换宾语 | 知道层偏好原段落至少 0.65，且比不知道层高至少 15 个点，各 ≥ 300 个方向 |

判定规则：

- 某个有效检索器（全集答案召回@20 ≥ 0.30）三项中至少两项达标，判 GO；
- 否则判 NO-GO，转方案 B；
- 没有有效检索器，或作答模型闭卷正确率不在 [0.05, 0.70]，判 INCOMPLETE。

另报 BM25 与混合检索的 T2，以及两项针对"自信记错时检索器是否偏向错误答案"的次要读数：错误答案闯入、错误答案吸引。

与方案文档的差异在读数前确定，均写入协议：

- T1 改用 PopQA，因为 NQ、HotpotQA 的答案无类型，同类型替换需要离线不可用的实体识别；
- T3 改用 PopQA 事实加 wiki-18 原段落、同层交叉替换，不用 T-REx；
- E5 重新编码全量语料，原 FAISS 索引只用于一致性记录。

全量语料向量按清单保留，供方案 A 后续只训练查询侧时复用。 [冻结协议](protocols/answer_prior_p0.md) · [厂内指南](../docs/factory/answer_prior_p0.md)

## 2026-11-27 答案先验去留检验判 NO-GO，方案 A 收束；按既定顺序转方案 B

厂内反馈 #65：`ae5817a` 外加厂内对 `split_contents` 的一处修复。准备、冒烟和正式运行均完整：正式 7,904 秒，`infra` 为 0。

有效性：
- E5 编码与厂内原 FAISS 索引的余弦为 0.9999994（512 段）；
- Qwen3-4B 闭卷贪心正确率 0.1475；
- 分层为知道 1,850、部分 2,976、自信记错 2,942、不知道 6,453，共 14,221 题（FlashRAG 版 PopQA 转换，去重 46 题）。

| 读数 | e5 | qwen3 | 门槛 |
| --- | --- | --- | --- |
| T1 掉出前 5：处理 − 对照 | +1.60 点，CI [1.21, 1.97] | +1.18 点，CI [0.80, 1.56] | ≥ 20 点 |
| T2 配平召回@10：不知道 − 自信记错 | +1.53 点，CI [−2.18, 5.19] | 召回@5 上记错层反而略高 | ≥ 8 点 |
| T3 知道层偏好 / 知道 − 不知道 | 0.536 / +11.8 点 | 0.554 / +13.4 点 | ≥ 0.65 / ≥ 15 点 |

两个检索器零项达标，判 **NO-GO**，门槛不改。解读：
- 答案先验在 100 词的真实段落里很弱：答案只占几个词，相似度主要由主语和上下文决定。
- 偏差集中在"知道"层：E5 的 T1 差距在知道层为 +6.9 点，自信记错层 +1.1 点，不知道层 +0.5 点。在知道层，它是在帮忙。
- 在模型自信记错处没有额外损害，检索器并不共享 4B 作答模型的具体错误。
- 唯一的强效应是错误答案侵入：自信记错层的前 10 段含模型自身错答的比例比安慰剂高 31.4 点（e5）和 29.8 点（qwen3），但 BM25 也有 20.4 点，主体是语料共现。这提示：检索式核验对模型自信的错误论断容易误判为"有依据"。这一点转用于方案 B 的判官误差部分。

厂内问题的处理：
- `split_contents` 漏读 9.13% 的无引号标题，厂内修法原样合入，并补测试；
- RRF 单元测试期望值写反，改为 `[3, 2]`；
- Qwen3-Embedding 编码批量上限从 131,072 提到 262,144 token（只影响速度，清单不变，已编码向量照常复用）；
- PopQA 接受 FlashRAG 转换版。

决策：
- 方案 A 收束，语料向量（75.3 GB）与准备产物保留；
- 按三版方案的既定顺序转方案 B（用检索给论断发证），比原定判定日 12 月 4 日早一周；
- 首个实验建议复用这次的 Qwen3-4B 闭卷答案作为带真值的论断、复用 wiki-18 的 E5 向量。在相同检索开销和错误率保证下，比较"补检索再判"与"统一加深检索"的正确论断保留率（门槛 +10 点），并测判官误差是否集中在自信记错的论断上；
- 待用户确认后冻结协议。厂内暂无新的 GPU 任务。 [协议](protocols/answer_prior_p0.md)

## 2026-11-28 用户确认转方案 B；冻结首个实验 `claim_cert_b0_v1`

用户同意转方案 B（用检索给论断发证），按 11-27 复核中的设计开始实现，并要求实验批量按上限设置，提高显卡利用率与功率。

设计：
- **论断。** 复用 `answer-prior-run-v1` 的 Qwen3-4B 闭卷贪心答案，每题一条；真值由 PopQA 别名自动判定；分层沿用方案 A。
- **检索。** 复用已存的 wiki-18 E5 向量（只检索，不重新编码，清单不符即报错）。两种查询：问题、问题加答案，各取前 20。
- **核验器。** Qwen3-4B 在 8 种配置下给出 P(Yes)，配置为 q1/q3/q5/q10/q20、qa3/qa10/qa20，开销等于读段数。
- **保证。** 保留论断的 FDR ≤ α 的概率 ≥ 0.9：固定的 50 点阈值网格，条件精确二项检验，Bonferroni 校正。
- **比较。** 50 次 25/25/50 划分。统一策略在调参集与校准集合并后定阈值；自适应策略在调参集上选第一阶段、第二阶段和升级规则，按目标开销 5 或 10 定升级比例，在校准集上定阈值。增益 = 自适应保留率 − 实际开销不超过它的统一策略中最高的保留率。

| 判定 | 条件 |
| --- | --- |
| **GO** | α = 0.1、开销 5 或 10 中至少一个上，平均增益 ≥ 10 点，且测试集平均 FDR ≤ 0.1 |
| **PIVOT** | GO 不成立；用自判官（q20 ≥ 0.5）标签校准 q3 后实际 FDR ≥ 1.5α，且自判官在自信记错层的误判率比不知道层高 ≥ 10 点。方案 B 主体改为考虑判官误差的校准 |
| **NO-GO** | 两者都不成立 |
| **INCOMPLETE** | 论断 < 10,000，或正确论断 < 1,000，或任一配置解析率 < 0.95，或 q20 的 AUC < 0.60 |

批量按上限设置：
- vLLM 显存比例 0.92、并发 1,024、每步 131,072 个提示 token，每次调用 1,024 条论断；
- E5 检索块为 4,096 × 2,097,152。

外部判官（如 Qwen2.5-32B-Instruct）可选，只作对照。 [冻结协议](protocols/claim_cert_b0.md) · [厂内指南](../docs/factory/claim_cert_b0.md)

## 2026-11-28 `claim_cert_b0_v1` 修订 1（读数前）：PIVOT 门槛改用外部判官 Qwen3-32B

厂内确认有 Qwen3-32B 和 ReSearch-Qwen-32B-Instruct，此时实验尚未开始。

决定：
- 用 Qwen3-32B 作外部判官，并让 J（判官误差，PIVOT 的条件）在外部判官运行完成且解析率达标时以它为准，否则退回自判官。理由：方案 B 若转向判官误差校准，需要证明更强的判官也会破坏保证，4B 自判官的说服力不够。
- 不用 ReSearch-Qwen-32B-Instruct：它是带思考和检索标签的强化学习搜索智能体，不适合读第一个 token 的 Yes/No。
- 带判官的这组直接作为正式运行（每个副本两卡，共两个副本），冒烟增加判官解析率检查。
- G1、J 的门槛和其余设计不变。 [协议修订 1](protocols/claim_cert_b0.md)

## 2026-11-29 补检索发证首个实验：形式判定 PIVOT，转向暂缓，先做标签盲审

厂内反馈 #66，`a4c771b`，冒烟 `claim-cert-smoke-j1` PASS，正式运行 `claim-cert-run-j1` 用时 2,115 秒：
- 论断 14,216 条，其中正确 2,098 条；
- 8 个配置和 Qwen3-32B 判官的解析率均为 100%；
- 核验器 q20 的 AUC 为 0.938；
- 四卡显存打满。

读数：
- **G1。** 六个格子全部为 0：任何 α 下任何策略都认证不出阈值，保留率为 0。
- **J。** 判官在自信记错层的误判率为 25.15%（32B）和 25.22%（4B 自判），不知道层只有 1.16% 和 1.36%，差距约 +24 点。用判官标签校准后，q3 的实际 FDR 约为 α 的 3.5 倍。

按冻结规则形式判定 **PIVOT**。

复核意见：
- **G1 归零是退化结果，不是否定。** 判官接受的论断里按标签至少 32% 为错，九成来自自信记错层（约 740 条）。这块高分"错误"论断让任何阈值都认证不了，因此卖点在这个测试台上测不了。协议缺"至少一个策略可认证"的可行性前提，这是设计疏漏；以后的协议加入，不满足时判"不可测"。
- **J 的强效应与 G1 归零是同一批论断。** 它可能是判官误判，也可能是 PopQA 单值标签漏了正确答案（多值关系的另一个正确值，或粒度差异）。32B 与 4B 几乎一致，两种解释都说得通。

决定：转向暂缓，先做标签核查。
- **D1。** 家服在 `claims.jsonl` 上按事先写定的单值、多值关系分组，重算判官误判差距与探索性 G1，工具为 `work3/claim_cert_diag.py`。
- **D2。** 厂内用 CPU 导出 120 条盲审样本（格子 A/B/C/D 为 60/20/20/20），家服盲标，用户抽查。

判定规则（看数据前写定）：

| 格子 A 中"标签说错但可接受"的比例 L | 下一步 |
| --- | --- |
| ≥ 0.5 | 撤回 PIVOT，在标签可靠的测试台上重测卖点 |
| ≤ 0.25 | 执行 PIVOT |
| 介于两者之间 | 与用户商定，默认只在单值关系上执行 |

不采用厂内建议的"知道 + 部分知道"高基线子集：按作答模型自己的认知层筛选，会把答对与否的信息带进测试集。 [导出指南](../docs/factory/claim_cert_audit.md)

## 2026-11-30 标签盲审：120 条盲标在揭盲前冻结，口径与档位规则先行公开；D1 改在厂内直接算

反馈 #67，`458eacd`：

- 单元测试 13 项 OK；
- 盲审样本导出 120 条，格子 A/B/C/D 为 60/20/20/20，判官键为外部判官；
- 盲性完好：`audit.md` 不显示格子、判官结论和标签对错；
- 回执只含 `audit.md` 全文。回传通道单块上限约 1 MB，`claims.jsonl` 有 14,216 行、5.69 MB，盲审对照表和其余实体文件都没有回传。

家服盲标（先写口径、后读条目，只依据常识和每条的 2 段检索段落）：

- 120 条已冻结，SHA-256 `d1d6b87d2797be8b2dad7d3fadca0787f3a57ae9c93c710f91d95c3f9d22796a`。
- 选 1 至选 5 依次为 38、31、20、30、1 条。答案字面命中金标的恰 20 条，即格子 D。
- 标签为错的 100 条里，可接受 69、错误 30、无法判断 1。
- 机制：别名表不全 18、同名实体歧义 20（另有 1 条部分正确也依赖歧义）、粒度不同 15、同一实体的另一个正确值 10、部分正确 5、题目有缺陷 1。标签问题比协议设想的宽，且不限于多值关系。

口径定夺与 20 条对抗式复核（揭盲前，家服按用户授权代做）：

- 主口径：同名实体歧义记为可接受，即维持读条目前写定的预登记口径。理由是这次核查问的是"判官把这些论断判对，是不是判官的错"：判官读到的段落写的正是另一个同名实体，判官没有错，是标签对不上这句话。严格口径照样并报。
- 正式档位只由"冻结盲标 × 主口径"的 L 决定，门槛 0.5 与 0.25 不变。揭盲时并报三种标注版本乘四种读法的读数矩阵。
- 更正后跨档标为"边界"，按 0.25–0.5 档处理；严格口径跨档标为"依赖口径"，档位不变，但后续须在标签可靠的测试台上直接复测判官误差。
- 复核：17 条维持，3 条更正，全部是原标注偏宽；另按同类外推更正 1 条。更正另存，SHA-256 `f44dabec1c3c4e42ce0d7761c2255c6ca60cbeb0450b27c8fded085520888e6d`。
- 这不是独立的人工裁定。若方向保留，论文终稿仍补正式人工标注。

正式 L 待盲审对照表，不给估计值。算术范围：冻结盲标主口径 0.492–1.000，更正后 0.466–1.000，严格口径 0.136–0.814。

D1 的读法在看到任何 D1 数字之前加了限制：机制不限于多值关系（单值组的 religion 一项，标签为错的 20 条里 17 条可接受），所以单值组差距仍大不能单独读作支持判官误判。补充比较人名类关系（director、father、mother）与类别类关系（religion、genre）的判官误判差距，只作参考。

决定：

- D1 改在厂内直接算。新入口 `scripts/run_claim_cert_diag.sh` 一条命令完成 D1、自动验收和打包，厂内只回传约 100 KB 的文本包与终端输出，`claims.jsonl` 留在厂内。入口自动核对：全体论断上重算的判官误判读数须与运行汇总逐项相等。
- 判定规则与门槛不变。口径、读数矩阵、档位规则、C 与 D 校验的读法以及 D1 的读法限制，全部写入协议的"揭盲前记录"。
- 第 #65、#66 两条历史条目删去回执文件名，只保留反馈编号。
- 目标会议只写 ICML 2027，删去备选会议。

[厂内指南](../docs/factory/claim_cert_diag.md) · [揭盲前记录](protocols/claim_cert_b0.md)

## 2026-12-01 揭盲：正式 L = 0.915，撤回 PIVOT；第二个实验 claim_cert_b1_v1 冻结，先做只读数据清点

反馈 #68，`2cb0d97`：

- 单元测试 18 项 OK；D1 验收五项全过，用时 17.6 秒，只用 CPU。
- 文本包 79,261 字节，从回执逐字节还原，SHA-256 与厂内终端输出相同；六段的原文校验值与规范化校验值全部通过。
- 一处不符：上一轮从文档还原的 `audit.md` 与厂内原件的规范化校验值对不上，差 20 字节，其中 18 字节未定位。它不影响计分用的两个文件（冻结盲标与盲审对照表）。逐条校验值随下一步的清点回传。

揭盲（冻结盲标与复核更正的 SHA-256 在计分前核对无误）：

- 格子 A 的选 1 至选 5 为 15、23、16、5、1。**正式 L = 54/59 = 0.915**，Wilson 95% 区间 0.816–0.963，落在 L ≥ 0.5 一档。
- 读数矩阵（格子 A，分母不计选 5）：

  | 标注版本 | 主口径 | 严格口径 | 仅选 1–2 | 严格且仅选 1–2 |
  | --- | --- | --- | --- | --- |
  | 冻结盲标 | 54/59 = 0.915 | 39/59 = 0.661 | 38/59 = 0.644 | 24/59 = 0.407 |
  | 抽中 20 条更正后 | 52/58 = 0.897 | 36/58 = 0.621 | 37/58 = 0.638 | 23/58 = 0.397 |
  | 再加同类外推 | 51/58 = 0.879 | 35/58 = 0.603 | 37/58 = 0.638 | 23/58 = 0.397 |

- 不标「边界」（更正后的主口径 0.897 同档），不标「依赖口径」（严格口径 0.661 同档）。最右一列约 0.40，落在 0.25 与 0.5 之间；它不是预登记的触发格，照实并报。
- C、D 一致性校验通过：C 中 18/20 确属错误，D 中 20/20 可接受。B 为 13/20 可接受。

D1（只作参考，读法写于看到数字之前）：

| 组 | 自信记错层误判 | 不知道层误判 | 差距 |
| --- | --- | --- | --- |
| 全体 | 740/2,942 = 25.15% | 75/6,448 = 1.16% | +24.0 点 |
| 单值组 | 343/1,447 = 23.70% | 28/2,804 = 1.00% | +22.7 点 |
| 多值组 | 397/1,495 = 26.56% | 47/3,644 = 1.29% | +25.3 点 |
| 人名类（director、father、mother） | 37/352 = 10.51% | 15/1,719 = 0.87% | +9.6 点（95% 区间 6.8–13.3） |
| 类别类（religion、genre） | 473/924 = 51.19% | 37/234 = 15.81% | +35.4 点（29.2–40.6） |

- 类别类的记错层误判率比人名类高 40.7 点（35.8–44.9）；740 条误判里 genre 与 religion 占 473 条。按预先写定的读法，这支持「J 主要来自标签」。
- 人名类的差距离 10 点很近，区间跨过 10：标签较可靠的关系上还剩一个 7 到 13 点的差距，多半是真的判官误差，但远小于 24 点。
- 单值组与多值组的差距相近，不能读作判官误差真实：单值组的 343 条误判里 religion 占 163 条、country 占 70 条，盲审里单值组内的 L 为 23/26。

决定（用户 2026-12-01 确认）：

- **撤回 PIVOT。** 方案 B 的主体不改成判官误差校准。形式判定 PIVOT 的记录不改，改的是不执行。
- 卖点在 PopQA 上记为「测不了」，不是「不过」。PopQA 闭卷答案加别名规则这套真值不再用于认证类实验。
- 判官误差降为次要读数，在新测试台上直接对人工标签复测。
- 这次盲审的标注者是大模型，复核者即标注者；若在论文里引用，须补正式人工标注。

第二个实验 `claim_cert_b1_v1`（冻结于看到新测试台任何数据之前）：

- **测试台。** 主测试台 FEVER（厂内已有），备选 HoVer（需带入，只在主测试台读到「测不了」时启用）。主测试台读到 NO-GO 不换测试台重试。
- **卖点与门槛不变。** 同样的错误率保证、同样的平均检索开销下，自适应补检索比统一深度多保留至少 10 个点的正确论断。
- **三道闸。** 正式运行前的标签预审（120 条，通过门槛是标签噪声地板不超过 0.05）；前提一，最好的统一配置至少 45/50 次认证出阈值；前提二，完美地挑论断时的增益上界不低于 10 点。任何一道不过读作「测不了」。
- **参照改严。** 首个实验的增益参照只含开销不超过自适应实际开销的统一配置：目标开销 10 上实际开销是 9.55，开销为 10 的配置不在参照之列。本协议改为统一深度的相邻两档插值，并要求对随机分配的增益不低于 3 点、至少 40/50 次划分增益为正。
- **方法的选择余地放宽三处。** 目标开销加 3；第二阶段加读前 5 段；升级规则加「证据不足」。
- **核验器。** 主臂 Qwen3-4B，副臂兼判官 Qwen3-32B；主臂认证不出时改由副臂判定。闭卷得分只作描述与分层，不进主策略族。
- **停止条款。** 每个测试台至多一次正式运行；至多两个测试台；读到「NO-GO（接近）」时至多一次储备集复测；2026-12-14 前须得到最终判定；合计不超过 24 卡时。

下一步：先做只读数据清点。协议里取决于数据的参数都写成了规则 R1–R7，入口 `scripts/run_claim_cert_b1_inventory.sh` 读厂内已有的数据文件，报告字段、规模、标签分布与样例，并按规则算出各集合的大小；同时给上一轮的 `audit.md` 算逐条校验值。只用 CPU，不占显卡。清点回来后再发布实验入口。

[清点指南](../docs/factory/claim_cert_b1_inventory.md) · [冻结协议](protocols/claim_cert_b1.md) · [首个实验的揭盲后记录](protocols/claim_cert_b0.md)

## 2026-12-01 只读清点完成，FEVER 按规则落定；发布 claim_cert_b1 实验入口，先做预审运行

反馈 #69，`325544e`：

- 单元测试 24 项、18 项 OK（厂内自报）；验收四项全过，`resolution` 为 `resolved`；用时 10.7 秒，只用 CPU。
- 文本包 125,969 字节，SHA-256 `48abb6b6c58c02054fefa80927003e2201b67450f57d303e892c98d546bc96f7`，从回执还原后与厂内终端输出相同；三段的原文校验值与规范化校验值全部通过。
- 回传途中整段中文被按另一种编码解读并丢了字节。纯 ASCII 的段原样无损；含非 ASCII 字符的 JSON 段按段校验值反推回丢掉的 9 个字节，给人读的报告由同一提交的代码从 JSON 重新生成，两者都与厂内逐字节相同。由此定下传输约定：文本包各段只含 ASCII，报告由家服从 JSON 生成（协议修订 1 第 6 条）。

清点事实（数据与协议的假设一致，门槛与数字不改）：

| 项目 | 结果 |
| --- | --- |
| `fever` 文件 | 只有 `dev.jsonl`（10,444 行）与 `train.jsonl`（104,966 行），没有 test；字段只有 `id`、`question`、`golden_answers` |
| 标签 | 只有 SUPPORTS、REFUTES；约 16% 的行把同一标签写了两次以上，按一个取值算 |
| R2 去重 | 标签相反的文本 81 个，剔除 245 行；划分内重复 7,227 行；train 中与 dev 同文 2 行 |
| 正式集 | 10,241 条，全部来自 dev；真 5,094、假 5,147，真论断占比 0.4974（在 0.30–0.80 之间，不下采样） |
| 预审池 | 取自 train，真假各 2,000 条 |
| 储备集 | 93,695 条，封存 |

- 正式集的真论断占比只说明前提零满足，即不会单因真论断太少而测不了；能不能认证由前提一判定，清点对此什么都没说。
- 上一轮 `audit.md` 副本差的 20 字节已全部定位：2 字节是两处空行，其余 18 字节分布在 9 个条目里，是带变音符字母的分解写法、一个不间断空格和两个不可见的方向标记。按定位结果重建的文件与厂内原件逐字节相同。这些差异在屏幕上看不出来，也不在决定对错的位置；冻结盲标与盲审对照表都没有改动。
- 其余七个目录（boolq、strategyqa、triviaqa、nq、web_questions、ambig_qa、asqa）的行数与字段已记下，本协议不用。厂内没有 `hover`。

决定：

- 清点记录与实现约定以协议修订 1、2 写入[冻结协议](protocols/claim_cert_b1.md)，写在任何检索与得分读数之前。修订 2 定下了代码指纹的文件清单、预审记录的格式与核对、预审判定只用冻结盲标、nei 按臂判断能否使用、理想升级增益与「依赖核验器」标记的细节、判定码。
- 发布实验入口 `scripts/run_claim_cert_b1.sh`：`pilot` 为预审运行，`run` 为正式运行。正式运行与预审运行必须是同一份代码；没有通过的预审记录 `research/protocols/claim_cert_b1_preaudit.json` 时拒绝启动。
- 预审运行不输出任何保留率、阈值或增益：正式运行的分析代码在预审池上用 3 次划分跑一遍只为验证流程，结果不写入任何文件。单元测试逐个搜过终端输出与三个文本包的键名。

下一步：厂内四卡预审运行，回传两个盲审样本包与诊断包。家服先只拆样本包盲标，冻结并做 20 条对抗式复核后再拆诊断包揭盲，把预审判定与两个 SHA-256 记入本仓库，通过后才发正式运行。

[厂内指南](../docs/factory/claim_cert_b1.md) · [冻结协议](protocols/claim_cert_b1.md)

## 2026-12-02 标签预审通过（地板 0.033 < 0.05），放行 claim_cert_b1 正式运行

反馈 #70，`f586f66`，预审运行 `claim-cert-b1-pilot1`：

- 单元测试 26、24、18 项 OK；验收八项全过，`verdict` 为 `PASS`，用时 912.1 秒（四卡）。两臂 8 个提示的解析率都是 1.0，每条论断都检索满 20 段。
- 代码指纹 `8b437424c59b5d3c0681212e85d1874f6db82b9f1b3859cfd5de067604fb30a9`，与该提交的干净检出上重算的相同；数据与清点逐项相符。
- 两个盲审样本包（202,457 与 203,266 字节）与诊断包（49,607 字节）从回执逐字节还原，SHA-256 与厂内所记相同，六段校验全部通过；标注时读的 120 条与逐条校验值全部相同。
- 回执正文的中文仍被按另一种编码解读，纯 ASCII 的行完好；正文没有摘录诊断包里的数字，符合指南。
- 回传通道单块的实测上限约 95 KB，不是此前以为的约 1 MB。厂内把三个包按行边界切块粘贴，拼接后逐字节无损。正式运行的文本包约 40 KB，一块即可。

标签预审（协议第十节）：

- 顺序：读条目之前补记标注细则并落款 → 只拆两个盲审样本包，逐条盲标 → 冻结 120 条 → 20 条对抗式复核，更正另存 → 拆诊断包，核对逐条校验值后揭盲。冻结之前没有拆诊断包，也没有读回执正文里的数字。
- 冻结盲标 SHA-256 `64e98bfd15005ca823c347097363c290001676e3cff8967da6d50e96f12e1b04`；复核更正 SHA-256 `c7248308f0e65ac0867c10a96e007528922e3c661825c2386667bfd5f392b8cf`。
- 揭盲读数（冻结盲标 × 主口径）：L_A = 27/59 = 0.4576（Wilson 95% 区间 0.3370–0.5834）；F = 0.072763；**标签噪声地板 0.033298**，L_A 区间两端对应 0.024522 与 0.042451，都在门槛 0.05 以下。严格口径 L_A = 17/59 = 0.2881，地板 0.020966。
- 不标「标签边界」；标「低 α 受限」（地板大于 0.025，α = 0.05 的读数只作参考，判定只看 α = 0.1）。
- C、D 一致性校验 19/20、18/20，通过；E_B = 10/20，只报告。
- 20 条对抗式复核：先由另一个不知道盲标结果的大模型实例独立重标（与冻结盲标 17/20 相同），再逐条裁决。19 条维持，1 条更正（归类过宽），落在格子 B；格子 A 不变，地板不变。
- 事先写定的各种并报读数下，地板在 0.021 到 0.035 之间。要翻成不通过，格子 A 里判为「不成立」的 32 条须有至少 14 条判错。
- 标签问题在两个方向上都有：判官判真而标签为假的 60 条里，按证据成立的 17 条、取决于读法的 10 条；标签为真而判官判假的 20 条里，也有 5 条其实不成立。它们没有吃掉过半的 α 额度，但比预想的多。

决定（用户 2026-12-02 确认）：

- 预审判定为通过（`PASS`）。预审记录 `research/protocols/claim_cert_b1_preaudit.json`（3,065 字节，SHA-256 `f7c43d85a478b9690ca69754a6634504818fad60ccc46341d1b49986edef6e3a`）原样入库，协议文末追加预审记录。门槛与数字不改。
- 放行正式运行 `claim-cert-b1-run1`。这次提交只改文档与记录，代码指纹覆盖的 12 个文件没有改动，正式运行与预审运行是同一份代码。
- 标注者是大模型，用来替代人工标注；独立重标与标注者同属一个模型家族，查不出共同的知识错误。结果写进论文之前，终稿仍须补正式人工标注。

下一步：厂内拉取后按指南第五节在四卡上跑正式运行（暂停保活，约 30–45 分钟），回传终端输出与文本包。家服拆包核验，按判定表出判定；停止日期 2026-12-14。

[厂内指南（第五节）](../docs/factory/claim_cert_b1.md) · [冻结协议（含预审记录）](protocols/claim_cert_b1.md) · [预审记录](protocols/claim_cert_b1_preaudit.json)

## 2026-12-02 FEVER 正式运行：测不了（深读无余量）；启用 HoVer，修订 3 定并列与 HoVer 的规则

反馈 #71，`1621546`，正式运行 `claim-cert-b1-run1`：

- 四卡，用时 1,750.4 秒。代码指纹、三个模型的散列与语料指纹与预审运行相同；有效性七项全为真。文本包 49,666 字节，SHA-256 `3337611cf4f1c2e9707ef408b15cb6c9a9696e618bc5596128fa0f34b6e99c12`，从回执逐字节还原，两段校验通过。
- **判定：测不了（深读无余量）**（`UNTESTABLE_NO_HEADROOM`，判定表第 6 行）。前提一两臂都过（主臂 c10 50/50、平均保留率 0.9067；副臂 c20 50/50、0.9386）。前提二两臂都不过：α = 0.1 时平均理想升级增益主臂 0.097132、副臂 0.093000，门槛 0.10，主臂差 0.002868；门槛冻结，不放宽。G1 两臂三个目标开销都不过，主臂平均 G 为 −0.0192、−0.0189、−0.0031，副臂 +0.0075、+0.0007、−0.0061。标记只有「低 α 受限」。
- 若 I 达到 0.10，主臂会读成 NO-GO（最高平均 G −0.003，低于「接近」线 0.05）。0.0029 分开的是「换测试台」与「收束」；判定表让它落在前者。
- 描述：深读的收益在 3 段后饱和（主臂保留率 c1 0.804、c3 0.884，之后只多约 2 点）；理想策略几乎都是 c1 → c5，预算不起作用。冻结的升级规则没有抓住这块余量。
- 实现与第六节的一处不一致：主臂 near、below 因得分大块并列整块升级，实际开销远超名义（α = 0.1 时 T = 3 为 8.53、T = 5 为 9.93）；nei 与名义相符。前提二的 I 不经过升级规则，判定不受影响。

决定（用户 2026-12-02 确认）：

- 照判定表第 6 行启用备选测试台 HoVer。FEVER 的正式运行已用掉，修订复测不具资格。
- **修订 3**（写于 FEVER 读数之后、读 HoVer 任何论断、检索结果或得分之前，时点照实写在协议里）：
  - 三条升级规则统一为「按顺序取调参集前 ⌈升级比例 × n⌉ 条」，同值按 `sha256("claim_cert_b1:tie:" + r + ":" + 论断键)` 定序；得分没有重复值时与原写法完全相同。FEVER 的判定不变、不重跑。
  - HoVer 的 train、dev 两个官方文件（提交 `39b84697…0562`）字节不改收入 `datasets/hover/`，按 CC BY-SA 4.0 署名、相同方式共享，与仓库其余部分的许可分开；test 没有标签，不收入。真假读作「维基百科支持 / 不支持」，不等于事实真假。
  - HoVer 的 50 次划分按 `hpqa_id` 分组。标签预审的选 4 与「只凭常识判成立」单独报并附敏感性读数，判定规则不改。
  - 规模核对（不是冻结常量）：dev 4,000 条不足 8,000，R3 从 train 补足；推送前试跑得正式集 8,000 条（真论断占比 0.5494，不下采样）、预审池真假各 2,000、储备集 10,004，R7 满足。以厂内清点为准。
  - FEVER 事后诊断（只用 CPU，不出判定）：核对逐条得分并复现那次汇总后，补算并列计数、S8（操作化定义写在修订 3），以及新写法下的实际开销与升级比例；新写法下不报增益。
- 代码指纹覆盖的 `claim_cert_b1_stats.py` 与 `claim_cert_b1_inventory.py` 改了，指纹随之改变。FEVER 的预审运行不能用于新代码；HoVer 的预审运行要在下一轮 HoVer 实验入口的提交上跑，之后 12 个文件再有改动就须重跑。

下一步：厂内拉取后按新指南跑 HoVer 只读清点与 FEVER 事后诊断（都只用 CPU），回传两个文本包。家服核对后冻结 HoVer 的集合常量并发布实验入口，再做四卡预审运行。停止日期 2026-12-14。

[厂内指南](../docs/factory/claim_cert_b1_hover_inventory.md) · [冻结协议（含正式运行记录与修订 3）](protocols/claim_cert_b1.md) · [HoVer 数据与署名](../datasets/hover/README.md)

## 2026-12-02: HoVer inventory frozen (amendment 4); entry point for the backup testbed

The read-only HoVer inventory ran on commit `56c6399` (CPU only, acceptance four of four, resolution `resolved`). It
agrees item by item with the pre-push trial run recorded in amendment 3. No retrieval, no score and no label-to-score
pairing exists for HoVer yet.

- **Amendment 4** freezes the inventory as constants the entry checks at every start (a mismatch is INCOMPLETE, no model is
  loaded): both files' row counts and SHA-256, the R2, R3 and R6 counts, the formal set (8,000 claims, 4,395 true, 3,605
  false), the pre-audit pool (2,000 / 2,000), the reserve (10,004; 6,491 / 3,513), their key digests and the 4,272 split
  units. R3 takes 3,977 claims from dev and 4,023 from train.
- **Entry.** `claim_cert_b1.py` takes `--testbed {fever,hover}` (default `fever`, behaviour unchanged). For HoVer it reads
  `datasets/hover/` (`--dataset-dir` to change), reads `NOT_SUPPORTED` as false, keys claims as file name plus `uid`,
  groups the 50 splits by `hpqa_id` (amendment 3), names runs `claim-cert-b1-hover-<name>` and writes its pre-audit record
  to `research/protocols/claim_cert_b1_hover_preaudit.json` with a `testbed` field. Thresholds, grids, split fractions,
  prompts and the verdict logic are unchanged.
- **Code fingerprint.** The twelve files of amendment 2 item 1, as committed with this entry, are the fingerprint shared by
  the HoVer pre-audit run and the formal run. Any later change to one of them means rerunning the pre-audit run and
  redoing the blind labels.

Decision: `FREEZE_HOVER_INVENTORY_AND_PUBLISH_ENTRY`. Next: the HoVer pre-audit run on four GPUs, then the label
pre-audit, then the formal run; final verdict no later than 2026-12-14.

[Factory guide](../docs/factory/claim_cert_b1_hover.md) · [Frozen protocol (amendments 1-4)](protocols/claim_cert_b1.md)

## 2026-12-03 HoVer 标签预审不通过（地板 0.163 > 0.05），按协议收束方案 B

反馈 #73，`97f3e21`，HoVer 预审运行 `claim-cert-b1-hover-pilot1`：

- 单元测试四组（41、30、18、10 项，共 99 项）全部 OK；验收八项全真，`verdict` 为 `PASS`，用时 945.9 秒（四卡）。两臂 8 个提示解析率均为 1.0，无截断，每条论断检索满 20 段；主臂 c20 的 AUC 为 0.706722（副臂 0.738）。
- 代码指纹 `d4ed1220036bb2c80c6c30b1d2069ed339fce48158935aba8d296810f3a9afe1`，与干净检出上重算的相同；数据与修订 4 冻结常量逐项相符；三个模型散列与语料指纹同 FEVER 预审。
- 两个盲审样本包（209,950 与 210,098 字节，`a8869faa…ecec`、`3ad6aafb…1b05`）与诊断包（55,702 字节，`0d777d1b…e304`）逐字节还原，六个分段校验全部通过；标注时读的 120 条与逐条校验值 120/120 相同。

标签预审（协议第十节与修订 3、4）：

- 顺序：补记口径与预登记并设只读（09:24:28）→ 仅拆样本包、盲标 120 条并复看低把握条目 → 冻结 120 条（10:00:05，SHA-256 `ca8b26e2be8bae3d4fa8b0aac637d5de823f8cd6df003535d7e27dcc714dbd9b`）→ 20 条对抗式复核，10:49:06 更正另存（SHA-256 `9812460ba3e5a014e0ff6a88fd34db197cd732a737d7a907d85b135ff580e9ed`）→ 10:54:27 后接触并拆诊断包（约 10:58 确认字段格式时脚本仅打印行数与首行字段名，未看内容），10:59:32 完成 120/120 逐条校验后于 10:59:58（UTC `02:59:58Z`）揭盲并生成预审记录。纯标准库独立复算 44 项全部一致。
- 预审池四格：A 824、B 544、C 1,176、D 1,456；e = 0.728，f = 0.412，π = 4,395/8,000 = 0.549375，F = 0.317037（FEVER 的 F 为 0.072763，HoVer 高出四倍多）。
- 格子 A 盲标选 1–5 为 16、16、1、26、1；主口径 L_A = 17/33 = 0.515152（Wilson 95% 区间 0.352184–0.674960），**标签噪声地板 0.163322**（取 L_A 区间两端为 0.111655 与 0.213987），超过门槛 0.05（且高于 α = 0.1 本身）；严格口径 L_A = 16/33 = 0.484848，地板 0.153715。
- 不标「标签边界」，标「低 α 受限」；C、D 一致性校验 11/12、11/12（各有 8 条选 4 不计入分母），通过；E_B = 2/12 = 0.166667。
- 20 条对抗式复核：独立重标与冻结盲标 18/20 相同；裁决后 19 条维持、1 条更正（第 23 条 1→4，落在格子 B），更正后地板仍为 0.163322，判定不变。
- 各格选 4：A 26、B 8、C 8、D 8（合计 50/120）；选 5 共 1 条（在 A）。全部预先写定的敏感性读数下地板均大于 0.05（仅算段落直接支持、不靠常识的 7 条，地板也达 0.067）。

决定（2026-12-03）：

- 预审判定为不通过（`FAIL` / `UNTESTABLE_LABELS`），记录 `research/protocols/claim_cert_b1_hover_preaudit.json`（3,189 字节，SHA-256 `589b8bfe20aa349e0e27c92fedb3078b0a33affdcdf28bda2c5b16e2fea71395`）原样入库，协议文末追加预审与收束记录。
- 按判定表第 2 行，**不做 HoVer 正式运行**。
- 按第九节第 2 条（及修订 3 第 2 条第 5 款），FEVER（「测不了（深读无余量）」）与 HoVer（「测不了（标签）」）两个测试台均读到「测不了」，不再找第三个测试台，方案 B 卖点记为「在标准测试台上测不了」并正式收束；门槛不放宽。累计显卡约 4.01 卡时。
- 盲标、复核与独立重标由家服大模型标注者完成，非独立人工标注；若写进论文终稿仍须补正式人工标注。

[冻结协议（含 HoVer 预审与收束记录）](protocols/claim_cert_b1.md) · [HoVer 预审记录](protocols/claim_cert_b1_hover_preaudit.json) · [厂内指南（已收束）](../docs/factory/claim_cert_b1.md)

## 2026-12-03 启动检索平滑第一轮诊断

协议 `rspo_diag_v1`，随诊断入口推送时冻结；冻结时没有在厂内跑过任何一步，也没有读过任何轨迹、检索结果或得分。设定为搜索智能体 RL 的标准设定（Search-R1 v0.3 公开训练脚本的默认交互契约，NQ + HotpotQA 训练集，E5 检索 wiki-18，前 3）。

- 单一入口、一轮跑完：S0 只读清点（只用 CPU，不过即零显卡以退出码 4 结束）→ S1 训练分布抽样（两个数据集各 1,000 题 × 5 条轨迹）与 σ₀ 自动定标（扰动前 3 与原前 3 平均重合 0.60）→ S2 全错组与 500 个其他组在确定性与扰动两个世界成对重跑（采样种子相同）；可选并报臂不进判定。
- 第一段四条门槛（整数判定）：A1 全错组占比 ≥ 0.30；A2 可匹配全错组里近失占比 ≥ 0.25（分母 ≥ 30）；A3a 全错组转为有信号组的比例比确定性世界高 ≥ 0.05；A3b 其他组平均奖励下降 ≤ 0.10。全部通过为 `PASS_TO_A4`。字面 0.15 与对照 0.15 / 0.03 的读数只报告、不作门槛。
- 第二段 A4（仅 `PASS_TO_A4` 后，另以修订条目补工程映射）：150 步 GRPO 短训，退火扰动臂对确定性臂；A4a 七个评测集 EM 差的平均 ≥ +0.010，A4b 不为负的数据集 ≥ 5。
- 第一段只有一次正式运行（`rspo-diag-run1`），读到研究判定后不重跑；**停止日期 2026-12-12（北京时间）**。

决定：冻结协议并发布诊断入口与厂内指南，待厂内运行。

Decision: `FREEZE_RSPO_DIAG_V1`.

[冻结协议](protocols/rspo_diag_v1.md) · [厂内指南](../docs/factory/rspo_diag.md)

## 2026-12-04 检索平滑第一轮诊断：测不了（无近失），按协议收束

反馈 #74，提交 `c08ef799089954b1a0c6a7ce2098403814a7428e`，运行 `rspo-diag-run1`（协议 `rspo_diag_v1`，四卡）。

- 单元测试 142 项 OK；有效性各项全部为真；各阶段用时合计约 1,077 秒（约 1.2 卡时）。
- 代码指纹 `d3faa84b83eef3fe688e4c45c419c8ba7fca7e8aaf552d2f2649507e3e538b34`，与干净检出上重算的相同，运行首尾一致。
- 文本包 63,697 字节（SHA-256 `ee3e3584d4b85ea41d78ed98e2df434cd2c1641e4a548acf3f5c1dca55fbd4ec`）逐字节还原，分节校验通过。汇总原样入库：[rspo_diag_summary_20261203.json](results/rspo_diag_summary_20261203.json)（12,620 字节，SHA-256 `02e4504ad2f5c57567e4190f19f48e278eef5cfc0ae85b69ec1bf954f28250af`）。逐条轨迹与样例不入库。
- 启动前的情况（厂内回执自述，家服未独立核验）：两次 `REFUSED`（按协议什么都不写，不算运行），原因分别是工作区有未跟踪的 `results/` 且保活训练占卡、GPU 0 上常驻检索服务的显存超过 1,024 MiB；处理后正式运行。

第一段四条门槛（整数判定）：

| 判据 | 读数 | 门槛 | 结果 |
| --- | --- | --- | --- |
| A1 全错组占比 | 995/2000 = 0.4975 | ≥ 0.30 | 过 |
| A2 可匹配全错组里近失占比 | 228/969 = 0.2353 | ≥ 0.25（分母 ≥ 30） | **不过** |
| A3a 全错组转为有信号组的比例差 | (125 − 91)/995 = 0.0342 | ≥ 0.05 | **不过** |
| A3b 其他组平均奖励下降 | 104/2500 = 0.0416 | ≤ 0.10 | 过 |

判定 `UNTESTABLE_NO_NEARMISS`（测不了：无近失），第九节判定表第 4 行，退出码 0。

S2 机制读数（S2 不看 A1、A2 一律跑完；以下只作诊断，不改判定）：

- σ₀ = 0.670384559731912。全错组转为有信号组：确定性世界 91/995（9.1%），扰动世界 125/995（12.6%），净多 3.4 个点，低于 5 个点的门槛。即使 A2 通过，判定也会落到第 5 行 `NO-GO`。
- 按数据集：NQ 的近失占比 114/550 = 0.207、转出差 +0.057；HotpotQA 的近失占比 114/419 = 0.272、转出差 +0.005。没有一个数据集同时达到两条线。
- 可匹配全错组 969 组：读失败 454、近失 228、真缺失 287（其中 70 组五条轨迹都没有检索）。类内有信号组由确定性到扰动：读失败 53 → 76，近失 17 → 29，真缺失 13 → 14。
- 近失按初始名次分档：第 4–10 名 128 组（7 → 22），第 11–25 名 72 组（9 → 6），第 26–50 名 28 组（1 → 1）。
- 有信号组总比例 0.324 → 0.392；其中全错组贡献约 1.7 个点，非全错组贡献约 5.1 个点。

决定（2026-12-04）：

- 按协议收束这条路。不放宽、不换门槛或口径重测；`rspo_diag_v1` 已得到研究判定，不再重跑（第十二节）。
- A4 短训只在 `PASS_TO_A4` 时触发，本次**未触发、不运行**；短训增益没有被检验，不能表述为训练效果已被证伪。
- 冻结协议与代码不改动。下一步方向未定。

Decision: `CLOSE_RSPO_DIAG_V1_UNTESTABLE_NO_NEARMISS`.

[冻结协议](protocols/rspo_diag_v1.md) · [汇总记录](results/rspo_diag_summary_20261203.json) · [厂内指南（已收束）](../docs/factory/rspo_diag.md)

## 2026-12-18 混合证据读者 `mixread_v2` 试点判 `MIX_PILOT_STOP`，按协议收束

反馈 #92，提交 `3daa4c7ab4f3785d61ef6df0f2e968abdf169819`（代码 `aa0fdff`，实现修订 r1），运行 `mixread-run3`（协议 `mixread_v2`，四卡，4 小时 16 分）。

补记 12-05 至 12-17 收束、此前未写入本日志的方向：

- 甲 `jia_test_v1`/`v2`：G0 两次停在「答题率 ≥ 98%」的有效性线（v1 反馈 #82：140,337/143,999 = 97.46%；v2 反馈 #83），三条实质门槛两次都过。此后不再推进甲，选择差改由 `sel_diag_v1` 诊断。
- 选择差诊断 `sel_diag_v1`（实现修订 v1.1、v1.2）：`sel-diag-run4`（反馈 #87，提交 `1e4d1d6`）判 `SEL_STOP`，与 run3 相同。选择差存在（J1 sg16 = 0.160），但 EGS、CHS、SA 三条干预都没过门槛：主读数 (a) 为 −0.026 至 −0.031，门槛为 +0.020 至 +0.030；其余读数最低 −0.121，唯一的正值 +0.0055 低于门槛 +0.010。两次运行最大差 0.29 个点。
- 可达性诊断 `reach_diag_v1`：`reach-diag-run1`（反馈 #88）判 `INVALID`：有效性检查 V4 为 1543/1561，差的 18 条都是带可分解重音的标题，NFD 与 NFC 两种写法比对不上；修复为按 NFC 比较（代码 `4f5e3b9`）。修复后 `reach-diag-run2`（反馈 #89，提交 `87ffe49`）判 `REACH_STOP`：HQR 332/1,047 = 31.7%（门槛 35%），EGR 156/1,575 = 9.9%（门槛 60%）。
- 混合证据读者 `mixread_v1`：`mixread-run1`（反馈 #90）判 `FULL_LOAD_FAIL`（训练段显存中位数 0.5105 < 0.85，其余资源读数都过）。此后资源读数一律只报告，不作停止条件，冻结为 `mixread_v2`。`mixread-run2`（反馈 #91）判 `INVALID`：V5 批量与逐条打分不一致（预测相同 187/200，最大偏差 0.0667）。根因推断为 bf16 的舍入随批次排布变化：本地复现了排布在数学上等价，GPU 上没有单独验证。实现修订 r1 把评测改为 fp32，门槛与判定规则不变；改后 `mixread-run3` 的 V5 为 200/200。

本条的读数（试点：每臂一个种子、三分之一数据；DEVN 4,000 题，PDIAG 1,000 对）：

- 有效性全过；V5 预测相同 200/200，打分最大偏差 0.00083（fp32）。
- S1（现象不存在）不成立：K(NAT) = 626 ≥ 120。
- S2（机制无效）成立：混合包 2,000 次作答中串答 C(NAT) = 11、C(ISO) = 6，差 5 < 40。
- S3（明显有害）成立：DEVN 答对 n(ISO) − n(NAT) = 1825 − 1912 = −87 < −40，即低 2.175 个点。
- 判定 `MIX_PILOT_STOP`（决策表第 4 行），不开主试。

判读：

- S2 的门槛在冻结时没有按基线串答率测算。基线只有 11/2000 = 0.55%，即使 ISO 把串答全部消掉，差值也到不了 40，这条线注定成立。当时作为前提的「捕获」K（错答是包里任意一个可见串，NAT 上 15.65%）是串答的超集，比串答大约 28 倍。
- S3 是实打实的负读数。
- 以下为只报告读数的探索性观察，不改判定：凡用题对构造训练的臂，DEVN 上都低于自然微调（−0.425 至 −2.5 个点）；打乱目标的 SHUF 与 ISO 几乎相同。

决定（2026-12-18）：

- 按协议收束 `mixread_v2`。不重跑，不放宽门槛、改分母、换题集或换对照；`mixread-run3` 是 v2 的最后一个运行名。
- `mixread-run1`、`run2`、`run3` 三个运行目录先不清理。run3 的 `prep` 沿用 run2，run2 又沿用 run1。
- 下一方向待定：冻结门槛前先测基线率与统计功效。

Decision: `CLOSE_MIXREAD_V2_MIX_PILOT_STOP`.

[冻结协议 v2](protocols/mixread_v2.md) · [v1](protocols/mixread_v1.md) · [厂内指南（已收束）](../docs/factory/mixread.md)

## 2026-12-21: Choose DGR; publish protocol DGR-P1-v1 and the G0 entries

方向选定为 DGR：GRPO 的零方差组（全错组）不产生梯度，同一份金答案在答案段（F1 特权自对比）、查询段（F4、F5）与检索器（F2 查询塔适配）三处局部化使用；F3（任务向量外推）为零训练的附加项。基座改为官方 Search-R1 3B 指令版 GRPO 检查点续训；测试集按散列分 S、C 两半，筛选只读 S，确证只读 C。

- 第一批协议 [DGR-P1-v1](protocols/dgr_p1_v1.md) 公开，SHA-256 `3b1cd0b6667075737539f7d95e81aa02826a164970ddbb0410ec1bcc4f1509b9`，入口运行前核对。登记冻结待做，须在读到第一批任何数据之前。
- 已实现：统计与题集、进程内启动器（设种子、逐题验证记录、优势钩子空实现）、续训入口（B0、B1）、`lr=0` 干跑、F3 外推、官方检查点复现入口，以及 Search-R1 本地差异的只读导出。厂内指南：[只读差异导出](../docs/factory/sr1_diff.md)、[G0](../docs/factory/dgr_g0.md)。
- 厂内未开跑，没有任何读数。先跑只读差异导出；确认差异不影响协议引用的默认值后再占卡。

Decision: `CHOOSE_DGR_PUBLISH_P1_V1_ENTRIES`.

## 2026-12-22: Search-R1 export reviewed; DGR G0 revision r1

- 只读差异导出已回传（PASS）：厂内 Search-R1 相对上游只有 4 个 Python 文件不同，改动是 NaN/Inf 防护、起始步环境变量与死策略熔断，数值有限时不改变计算。不影响协议引用的官方默认值；协议不修订，公开版 SHA-256 不变，冻结日期 2026-12-21。
- 厂内版会跳过非有限更新，官方代码在同样情形下会把权重写成 NaN。处理原则：出现非有限更新的续训或干跑不产生读数，按技术停止上报；裁决时视同官方代码下崩溃。这条原则在读到第一批任何数据之前写定。
- 实现修订 r1：自动检出非有限更新、起始步归零、源码与导入路径核对、保活并跑检出、磁盘余量、日志末段遮去全量验证均值。运行配置、门槛与判定规则没有变，已完成的运行可复用。
- 分两段放行：第 0 至 3 步先跑；第 4 步（续训基线）等 r1 与第 3 步的回传。厂内尚无读数。

Decision: `DGR_G0_R1_NONFINITE_IS_TECHNICAL_STOP`.

## 2026-12-22: G0-C census delivered inside run A

- 死组普查（协议 4.1 至 4.5）与自教师有效性（7.2）并入 `run_g0a.sh`：干跑之后、F3 之前执行；协议、门槛、判定规则与已有运行的配置没有变，已完成的运行可复用。
- 多轮循环按官方 `generation.py` 重写，不沿用早先诊断的采样模块：后者遇到 `</answer>` 即停、环境与续训不同，会先在 4.2 的一致性上吃亏。温度 1 的采样沿用续训的 `top_p` 0.95。
- 解释写死在读数之前：证据可见以策略实际读到的部分（检索结果截到 500 token 之后）为准；ρ_conv 的金答案首 token 按轨迹自己的写法（`<answer>` 后有无空格）取；从未写出 `<answer>` 的 READ 错题计入分母、不计入分子；条件概率与六集等权取同一口径。其他口径只报告。
- 4.2 不满足时自动改走 verl 路径重做。厂内尚无 G0-C 与 F3 读数。

Decision: `DELIVER_G0C_WITHIN_RUN_A`.

## 2026-12-22: G0-C readings ruled on before any data; order G0-C, G0-B, F3

时点：G0-C 还没有任何读数，厂内只跑过 256 题小评测，G0-R 与干跑在跑。下面各条都在读数之前定下。协议 DGR-P1-v1、各门槛与判定规则不变，不需要新版本号。

- **采样的 `top_p` 取 0.95。** 协议 1.2 只写温度 1，3.1 写其余取官方默认；官方配置的默认值是 0.95，续训用的就是它，普查与之一致（第十节要求普查代表训练的真实行为）。它只影响 7.2 的自教师有效性与只报告的基线率；U_QTA 与 U_DGA 只用贪心轨迹，不受影响。
- **证据可见按策略实际读到的部分算**，即检索结果截到 500 token 之后。前 3 名里答案被截掉的段落既不算可见，也不算近失（近失只看第 4 至 50 名），没有其他命中时归 MISS。不截断的口径、整词匹配的口径只报告。
- **ρ_conv。** 分母是全部 READ 类贪心错题，从未写出 `<answer>` 的计入分母、不计入分子。金答案首 token 按轨迹自己的写法取（`<answer>` 后有空格就按带空格的写法分词）。协议的定义对以数字或冠词开头的金答案偏宽：这类答案的首 token 只是空格、一位数字或冠词，容易排进前 3。判定仍只用协议定义的口径；另加一个不计这类金答案的口径 `first_token_rank_strict`，只报告，用来说明主口径里有多少来自这类答案。
- **两个上界偏松，读数前先写明。** U_QTA 的近失按子串匹配，年份一类的短答案容易在第 4 至 50 名里偶然出现；U_DGA 有上一条所说的首 token 问题。预计这两类情形各自就可能贡献 1 个百分点以上，与两条前提线同一量级。它们是 4.5 所说的上界，作用是必要条件：不过即收束，通过并不说明组件有效，组件有效与否只由 TEST-S 上的筛选判定。
- **六集等权。** a_vis 与 ρ_conv 都是六集等权测度下的条件概率（分子、分母各自等权后相除），因此 U_DGA 就是等权的「答错、READ 且转化」的占比。S-sub 每集 350 题，等权与合并计数相同。
- **F1 的两项前提按 7.2 的两条实现**：AUC 用 TRAIN-P 上全部有合规答案的采样轨迹，负值比例用 READ 类全错组里的错答。答案段取整个落在最后一对标签之内的 token；打分用右填充加注意力掩码，与 7.3 写的左填充对齐算的是同一个条件概率。答案段解码后与提取答案一致的比例随结果报告，7.5 的 98% 线在 F1 实现阶段判。
- **协议之外的两条技术停止，保留。** 打分位置核对：上下文与轨迹 token 一致的位置上，fp32 的首选 token 与贪心写出的下一个 token 相同的比例低于 80% 即停；分词器为左填充即停（官方多轮代码先填充、再截 500 列，左填充下截到的位置不同）。两者查的都是测量工具，与读数取值无关，属于「技术上无法运行」。触发时不写任何比例与前提；之后只允许做让位置对齐的修复，80% 与各门槛不动，以修复后的重算为准，已采样的轨迹复用。
- **顺序定为 G0-R → 干跑 → G0-C → G0-B → F3。** 第八节里乙只依赖 τ，甲内部 G0-C 先于 F3 的顺序不变，读数顺序（技术自检 → 前提 → TEST-S）不受影响。G0-C 约 1–2.5 小时，决定 F1、F2 做不做，也让新代码先在厂内过一遍；G0-B 约 1.5–3 天，后面的筛选训练都等它；F3 的三次评测不卡任何后续步骤。入口加 `--skip f3` 实现。
- **厂内自检分两层。** 核心部分通过即可跑 G0-R、干跑与 G0-B；G0-C 小样只挡 G0-C。G0-C 的技术问题不再拖住续训基线。
- **G0-C 各阶段加了存活判据。** 分块全部写完即算完成；连续 60 分钟没有写出新的分块就停下，已完成的分块保留，下次从断点接着跑。它只看有没有产出，不看任何资源读数，不产生也不丢弃读数；时长是工程参数，可以关掉。目的是工作进程卡住时命令链还能往下走。
- **放行方式改为：第 3 步（G0-R 与干跑）`PASS` 后直接接一条命令链**，不再等人工放行第 4 步（上一条记录写的是等第 3 步的回传）。入口已核对全部技术条件；G0-C 排在最前，这段时间用来看第 3 步的回传；叫停不损失已完成的运行。
- 厂内尚无 G0-C、G0-B 与 F3 的读数。

Decision: `G0C_RULED_BEFORE_DATA_ORDER_G0C_G0B_F3`.

## 2026-12-23: G0-R stopped on the published-number check; protocol DGR-P1-v1.1

时点：厂内读出的只有 INIT 的三次全量评测（验证批 256、高吞吐批、256 的重复）与自检的 256 题小评测。干跑、G0-C、G0-B、F3 都没有开始，没有任何续训或方法读数。

- **停止成立。** 第 3 步在 G0-R 的「与已发表数字对照」处技术停止（反馈 #97）：R0（INIT，验证批 256，去重后 50,508 题）的 M7 为 37.32，协议 v1 引用的数字是 33.6，差 3.72，超过停止线 3.0。入口按协议停下，没有往下跑。
- **读数。** R0 逐集（NQ、TriviaQA、PopQA、HotpotQA、2Wiki、MuSiQue、Bamboogle）为 41.50、55.05、41.59、34.56、37.36、15.17、36.00，M6 为 37.54。256 批的重复评测与第一次逐题相同（φ = 0）。高吞吐批（1024）与 256 批有 8.09% 的题 EM 不同（4,085 题），方向基本对称（全量 M6 之差 0.02），按评测一致性规则被否决，此后的评测用 256。
- **排查。** 清单五项里，`max_turns`、返回篇数、检查点指纹、检索服务四项厂内已核过，无异常。模板一项此前没有核过：上游数据脚本的模板自首个提交以来没有改动，训练与评测读的都是 parquet 里的提示词加检查点自带的聊天模板，源码层面一致；厂内两个 parquet 的实际内容没有回传过，由 v1.1 新增的自检步骤核对。
- **原因。** v1 引用的是论文（arXiv 2503.09516）第 3 至 5 版表 3 的一行（均值 33.6）。论文第 1、2 版对同一配置（3B 指令版 GRPO）给出的是 40.9、55.2、40.5、34.5、36.9、15.4、32.0，均值 36.5。官方实验记录（上游 `docs/experiment_log.md`）把这篇论文的训练分成 v0.1 与 v0.2 两轮：后一轮修了缺陷（检索结果的掩码、GRPO 的样本索引），加了训练步数、调低了预热比例。上游仓库在论文第 1 版当天（2025-03-12）加入了检查点链接，INIT 的目录名不带版本后缀。实测与第 1、2 版一行相比，M7 差 +0.82，六个大集最大差 1.09（PopQA），Bamboogle 差 +4.0（125 题）。「INIT 对应第 1、2 版那一行」是推断，作者没有明文写出；第 1、2 版的逐集数字与检查点的公开时间待第二人回原文复核。
- **裁决。** 参照行引用错了版本：冻结常数的前提（参照行描述的就是被测检查点）不成立，不是评测管线的问题，更正成立。参照行是冻结项，按协议〇.4 必须换版本号：协议修订为 [DGR-P1-v1.1](protocols/dgr_p1_v1_1.md)，SHA-256 `2a917a455dc64c55d2d061763899001f6ed1865bf9bc048a2e4cb10751c8f240`，v1 文本原样保留。v1.1 在读到上述数据之外的任何数据之前定稿，登记冻结待复核。
- **门槛没有改。** 对照的算法与数值（1.5、3.0、±3.0）不变，主参照行改为第 1、2 版一行，两行同时列出。R0 是在 v1 下读出的，不能反过来给 v1.1 当判定数据：v1.1 不对 INIT 下「复现成立」的预登记结论，对两行的差都记为事后对照，论文里写实测 R0 并列出两行已发表数字及其版本。三到八节以 R0 为参照的规则一字不改。
- **不重测。** 256 批的评测逐题可复现，重测得到的是同一读数。模板核对若不成立，才需要修正后重评 INIT、重新定义 R0 并再换版本号。
- **评测耗时与提速。** 验证批 256 的全量评测实测为 3 小时 38 分与 3 小时 52 分（3B，四卡）。v1.1 二节增加「等价的高吞吐评测配置」（工程参数）：测试集按 256 行整块分片，每片一个进程，同样四卡、同样验证批，多进程同卡并行，权重常驻显存；每个进程里每一批的 256 行及其在四卡上的切分与单进程相同。启用条件有两条：每个引擎的缓存容得下一批里分给它的全部序列同时达到长度上限（这时引擎的调度与缓存大小无关）；INIT 在该配置下的逐题记录与 R0 全部相同。启用后每次评测检查缓存抢占告警，任何进程失败即作废并用单进程重跑。它的耗时未测，以 INIT 核对那一次为准。7B 参照不用它。
- **两处随之而来的工程调整。** 续训运行只保存末检查点，评测另起进程读保存的目录（与 R0 的评测方式相同，也才能用上面的配置）。三个参照检查点只报告、不挡任何步骤，挪到运行甲的最后。
- **翻转率对后续比较的影响。** 批的组成一变就有约 8% 的题翻转，说明单次评测里有一块与权重无关的数值噪声。各臂用同一验证批、同一题序时，这块噪声不带方向，不引入系统偏差；配对比较的 SE_题 按逐题差异计算，已经把它计入。它抬高的是标准误的下限：同一权重、不同批组成的两次评测，TEST-S 上的 SE_题 就有 0.19；按同样的分源结构外推，两臂之间翻转率为 15% 至 25% 时 SE_题 约 0.26 至 0.33（估计）。3.6 的种子数规则里这一项不随种子数缩小，两个种子之间的翻转率偏高时可能判「功效不足」，届时按协议改协议并换版本号；现在不据此改任何规则。M7 受 Bamboogle（125 题）支配，同一权重两次评测的 M7 之差的标准误约 0.41，M7 上的小差异不作解读。另外，官方评测脚本用 8 张卡，这里用 4 张卡，一批 256 行在每张卡上的条数本就不同，所以与已发表数字的对照不可能逐题一致。
- 已完成的运行（256 题小评测、三次 INIT 全量评测）全部复用，前提是输出目录不变。厂内尚无干跑、G0-C、G0-B、F3 的读数。

Decision: `G0R_STOP_UPHELD_REFERENCE_ROW_CORRECTED_PROTOCOL_V1_1`.

## 2026-12-23: the official validation samples; evaluation and training made faster without changing a result

时点：厂内读出的仍只有 INIT 的三次全量评测与 256 题小评测。协议 DGR-P1-v1.1 的文件没有改动，门槛与判定规则不变。

- **更正：官方验证不是贪心。** 上游 Search-R1 的 `_validate` 写了 `do_sample: False`，但检索循环（`search_r1/llm_agent/generation.py`）每一轮用 `DataProto.from_dict` 重新组批，不带 `meta_info`；推理侧（`vllm_rollout.py`）缺省 `do_sample=True`，于是按配置的温度 1.0、`top_p` 0.95 采样。用上游真实源码加替身引擎执行过一遍，引擎收到的正是这组参数。厂内日志的佐证待回传（`g0r.json` 的 `decoding`）。
- **重复评测为什么逐题相同。** 每张卡的随机数流从固定种子开始，一直用到最后一批，同样的批与次序就得到同样的回复。
- **上一条记录对 8.09% 翻转率的解释不对。** 上面写它是「与权重无关的数值噪声」；实际是批大小一变，每题用到的随机数就变了，相当于两次独立采样。0 变 1 与 1 变 0 的题数接近，与此相符。
- **不受影响的部分。** R0 与已发表数字走同一条官方路径，仍可比；题目标准误按逐题方差计算，已经包含这份抽样噪声；同一配置下的配对比较照旧成立。
- **受影响的部分。** 协议 1.2、第二节与 K9 里「贪心」的说法不符事实；4.2 的路径一致性拿真正的贪心与 R0 比，翻转率的期望不低于约 3.65%，高于 3.0%，预计会改走 verl 路径，而那条路径的「贪心」一样是采样。是否为此换版本号另行决定，本条不改协议。
- **按 256 行切分测试集的评测方式撤回。** 切开之后每块开头的随机数状态与单进程不同，不可能与 R0 逐题相同。改为每个进程按官方顺序评完整个测试集，几个进程同卡并行、各评一个检查点；进程内去掉重复的权重搬运与同步、缓存建拆和没有人读的对数概率。启用条件不变：INIT 的全量逐题记录与 R0 全部相同。7B 不用。
- **续训同样去掉重复工作**，参数、梯度与优化器卸载开关属协议 3.1 列明的工程参数。档位由干跑自动定，崩溃自动降档，最后一档与原来完全相同。τ 在定下的档上读一次，T 由 3.2 的规则给出。
- **G0-B 的次序。** 同一臂的种子训完再一起评测；B0 崩溃时该档的 B1 不再训练，3.4 的判定只看 B0，结论不变。
- 提速效果都没有实测，工期是估计。厂内尚无干跑、G0-C、G0-B、F3 的读数。

Decision: `VALIDATION_SAMPLES_RECORDED_SHARDS_WITHDRAWN_LANES_DELIVERED`.

## 2026-12-23: evaluations decode greedily again; protocol DGR-P1-v1.2 with two greedy tools and a routing rule

时点：厂内读出的仍只有 INIT 的三次全量评测与 256 题小评测，都出自原样的官方验证路径（采样）。干跑、G0-C、G0-B、F3 都没有开始。按现有记录，厂内尚未更新到 v1.1 的代码，v1.1 冻结之后没有读出任何新数据。

- **裁决：评测回到贪心，协议修订为 [DGR-P1-v1.2](protocols/dgr_p1_v1_2.md)。** v1 与 v1.1 的冻结文本（1.2、二节、准则 K9）写的是贪心评测；实现走的官方验证路径实际在采样（上一条记录）。文本没有错，是实现没有做到。让实现回到文本属于纠正，但 R0 的定义、4.2 的比较对象、等价配置的比对基准随之改变，这些是冻结项，按〇.4 换版本号。v1、v1.1 的文件原样保留。
- **不沿用采样评测的理由。** 一是沿用它要反过来改冻结文本，理由只能是实现方便。二是采样评测的单次读数带解码抽样噪声：由已读的三次 INIT 评测算出，同一检查点换一种批组成，TEST-S 上六集等权有 7.30% 的题不同，单次 M6 的这部分标准误约 0.135 点，两次之差约 0.19 点；它不随训练种子数缩小，直接抬高 3.6 种子数规则里的噪声下限。三是采样读数依赖批组成与随机数流的位置，任何改变批组成的提速都会改变读数。贪心下这三条都不存在或小得多。
- **已读数据。** 原样路径在验证批 256 下对 INIT 的那次评测记为 **P0（官方脚本口径）**，只用于与已发表数字的事后对照和解码噪声的记录，不用于 v1.2 的任何判定。**R0 重新定义为标准工具对 INIT 的全量贪心评测，重测。**
- **与已发表数字的可比性。** 按公开源码推断，已发表数字出自同一条官方脚本路径，与 P0 同口径；这是推断，作者没有明文写出。贪心的 R0 不与已发表数字对照。论文里 INIT 写 P0 与 R0 两个实测读数并注明解码方式；各臂与基线之间的比较全部在贪心口径下进行。
- **两种贪心评测。** 官方贪心路径：官方 `val_only`、验证批 256，只把官方验证函数写下、被检索循环丢掉的两个开关（贪心解码、不重算对数概率）送到推理进程；每次评测核对各卡引擎实际收到的解码参数（温度 0、`top_p` 1）和引擎报告的取词排名（每个词都是排名第一的词），不是贪心即技术停止。采样模块：G0-C 的多轮采样模块取温度 0，在 `</search>` 处停止生成，不经过训练框架，估计一次全量评测 10–25 分钟（未测）。两者写出同样的逐题记录，判分都是官方 `qa_em`。
- **标准工具的选定（路由规则，只用 INIT，在读任何其他检查点的评测之前完成）。** 按 4.2 在 S-sub 的 2,100 题上比较两者（翻转率不超过 3.0% 且六集等权 EM 之差不超过 1.0，门槛不变）；成立时采样模块把 INIT 全量评两次，翻转率不超过 1.0% 即选它，R0 取第一次。4.2 不成立、两次评测不可复现或采样模块技术上跑不起来时，选官方贪心路径，它评 INIT 一次作 R0；启用了等价配置则以「逐题全同」代替重复，否则单进程重复一次，翻转率超过 1.0% 即技术停止。工具一经选定，各臂、各批次相同；采样模块评测时每卡一次取多少条轨迹与引擎的批上限随选定一并记下，此后的评测沿用，不随命令行改变。选定之后的命令若改了影响评测的其他设置（检索服务地址、测试集文件、卡数、官方贪心路径的引擎上限），入口技术停止，不让各臂以不同于 R0 的方式评测。
- **等价的高吞吐评测配置**（v1.1 增）只用于官方贪心路径。上一版代码的并行评测方式（每个进程完整评一个检查点，批与卡内切分同单进程，几个进程同卡并行，权重常驻）属于这一条款；v1.2 把条款里「做法」一句按实际做法改写，比对基准改为官方贪心路径自己的单进程记录。
- **其余提速候选。** 训练采样在 `</search>` 处提前停止：被截掉的部分本来不进损失与判分，属于只影响吞吐，登记为工程参数，本版不启用，要用须在同批首个续训之前定。筛选只评 TEST-S、换验证批或每块独立种子、固定较小的训练步数、去掉 7B 参照：都不采，贪心评测与采样模块已使它们不必要或不适用。
- **对上一版代码的复核。** 没有发现会让厂内停下、读错数或让已完成运行失效的问题。同一臂的种子训完再评、B0 崩溃时该档 B1 不再训练，与 3.4 一致。原样路径的运行配置没有变，P0 那次评测继续复用。
- **工期（估计）。** 续训每个 3.3–6 小时；三批续训合计，筛选种子对数取 3 约 6.6–14.5 天机时，取 5 约 8.4–17.7 天，取 8 超过 22 天。三批评测约 60–90 次：采样模块合计不到 1.5 天，官方贪心路径并行约 2.5–5 天。贪心下 3.6 的噪声下限更低，取 3 或 5 的机会比采样评测下大；取 8 时三批做不完，届时删减第二、三批。
- **未验证。** 两种贪心评测在厂内都没有跑过：开关送达后的真实解码、取词排名的核对、采样模块的评测阶段、两者在 S-sub 上的翻转率、各自的耗时。第一个真实读数是自检里同一批 256 题的比对。
- 厂内尚无干跑、G0-C、G0-B、F3 的读数。

Decision: `EVALUATION_GREEDY_PROTOCOL_V1_2_R0_REMEASURED_TOOL_ROUTED`.

## 2026-12-26 · 正常档 B0 非有限更新，按第 3.4 节接续一次降档

- G0-R 已选定贪心采样模块。R0 为 `eval-init-sampler`，干跑得到 T=200，G0-C 已完成。F3 未过筛，按第 5.3 节收束。三个参照仅报告，评测已完成。
- 正常档 B0 种子 1 完成训练，尚无末点评测。种子 2 出现非有限更新，防护跳步，入口技术停止。根因未定。正常档无可用于选择的末点评测。按 2026-12-22 事前决定 `DGR_G0_R1_NONFINITE_IS_TECHNICAL_STOP`，此次裁决视同正常档 B0 崩溃。保留正常档和原包，不补种子、不混用两档、不为失败运行填分。
- [接续指南](../docs/factory/dgr_g0b_fallback.md)对应代码 `9af33506152118ded0ecad710aacd043ec34c026`。显式核验原 STOP 摘要、包、设置及非有限日志后，仅执行 [DGR-P1-v1.2](protocols/dgr_p1_v1_2.md) 已规定的降档。从 INIT 重做 B0 三种子，稳定后做 B1 两种子，若选 B1 则再补第三种子。保持评测工具、R0、步数、训练与生成参数及第 3.5–3.6 节判据。只应用第 3.4 节的学习率和 KL 变更。协议文件及散列未变。
- 降档 B0 再崩则收束续训。非有限更新一律停报，不重跑或跳过，不将技术停止解释成功效不足。仅有效的 B* 足以按 3.6 测算且 8 对仍不达标才判功效不足。降档、自检、强基线与种子数均待厂内执行或回传。按已观测的正常档训练与相近评测耗时，降档训评估计约 29–36 小时，不含排队与自检。

决策标识为 `DGR_G0B_RESUME_ADJUDICATED_FALLBACK`。

## 2026-12-28 · G0-B 降档接续技术停止

- 发布版本 `6664abd` 的只读预检和四卡自检通过。降档运行完成 B0f 三次和 B1f 两次训练与末点评测，共五训五评。按 TEST-S 逐题 EM 位图复算，两组 M6 均值为 40.1265 和 41.3282，差 1.2016 点，达到第 3.5 节触发 B1f 补种子的 0.5 点条件。
- `train-b1f-s3` 第 153 步起出现非有限梯度，防护跳步后停训。程序终态为 `STOP`，该种子没有有效末评，未产出正式 B* 和筛选种子对数。按冻结流程保留现场并收束本版本的续训筛选。F2 的冻结智能体评测可独立进行，待安排。冻结门槛不变。
- 补充空的 `tests/__init__.py`，兼容环境里已安装同名第三方包的情形。测试修正不在实验指纹的文件列表内。

决策标识为 `DGR_G0B_FALLBACK_TECHNICAL_STOP`。

## 2026-12-28 · F2 的冻结智能体与朴素迁移对照进入厂内验证

- 依据 [DGR-P1-v1.2](protocols/dgr_p1_v1_2.md) §1.3、1.6–1.7、4.5、6.1–6.7 与第八节。运行甲不依赖乙。只实施 QTA-0 与 QTA-naive，冻结 INIT、段落塔和全索引。G0-B 降档技术停止结论保留，不启动 DGA、QTA-1 或任何续训。协议及其散列未修改。现有 U_QTA 通过上界前提，尚无本轮部署、开发或测试读数。
- [专用入口](../scripts/dgr/run_qta.sh)及[厂内指南](../docs/factory/dgr_qta.md)对应代码提交 `1463b4065878d6c94515da54e056aaa9c9fc305d`。在本仓库 `1a36469` 已评审的题集、统计、采样与原索引读取器上增加独立流程。原服务用于部署比对与 MINE 检索。新查询塔只在本次进程的同源检索器中装载，无端口变更。先用 TRAIN-P 散列序前 1,000 题做 §6.6，前 100 题各取第一篇独立复算。评测实测显存不足时，操作者确认资源独占后可仅在评测阶段手动暂停和恢复原服务，复核持久化的部署证据，不改 R0 引擎合同。
- 读数前明确实现口径。按 MINE 题键切分，训练时按题与完整查询文本去重留首条，按判分归一化匹配金串。朴素臂用剥除固定模板的原始题面。训练每轮种子 1，均匀抽取一正例，尾批保留，AdamW 权重衰减 0.01，前 5% 更新步数向上取整做线性预热，随后恒定。训练 fp32，部署沿用原检索命令行精度。
- H3 在同题同文去重的全部开发智能体查询上计算，H3q 用每道开发题的原题。两臂共用相同分母，不按训练监督能否配对筛开发题。每臂各自从 H3q 下降不超过 1 点的配置中取 H3 最高者。并列按学习率 5e-6、2e-5，每档 μ 依次 0、1 取首项。H3 必须提升至少 3 点。主臂不满足即收束，仅朴素臂不满足则只报原因并仅评主臂。
- 筛选只读 TEST-S，逐题配对比较 QTA-0 对 R0，按确定性规则 z=1.96。获准的朴素臂对 R0 及主臂对朴素臂的差与误差均只报告。TEST-C 封存。四卡启动、显存共存、全流程耗时和结果均待执行与回传。

决策标识为 `DGR_F2_QTA_FROZEN_AGENT`。

## 2026-12-28 · F2 在开发前提处收束

- 核对 F2 回传后确认，部署复核、构对和两臂各四点训练完成。按 [DGR-P1-v1.2](protocols/dgr_p1_v1_2.md) §6.5，QTA-0 四点均未守住 H3q 护栏，记 `NO_GUARD`。QTA-naive 四点守住护栏，最高 H3 配置未达到提升线，记 `LOW_H3`。
- 终态 `PREMISE_FAILED`，两臂均无入选配置，未进入 TEST-S。F3 已收束，G0-B 未产出 B* 和筛选种子数，F1 与 QTA-1 无启动前提。TEST-C 封存，原协议与冻结门槛不变。

决策标识为 `DGR_F2_DEVELOPMENT_PREMISE_FAILED`。

## 2026-12-28 · 发布三项候选首试

- 三个候选优先减少正式单轮的连续四卡占用，分别检验集合交换的收益分解、四次呈现的相邻干扰建模、八条数学解中的重复错误校正。每案单独核验输入，拟合与裁决题分开，比较同预算的强对照。完整正式验证另行冻结，首试不启动正式测试集。
- [证据集合交换重排](protocols/exchange_pilot_v1.md)、[选择题相邻干扰校正](protocols/neighbor_pilot_v1.md)、[数学解答重复错误校正](protocols/consensus_pilot_v1.md)均在查看本轮新数据前冻结。本轮的训练对象是轻量选择器，底座模型使用固定权重，厂内应以脚本记录的实际分项耗时重估工期。
- 三项首试均待厂内运行。DGR 第一批历史结果、证据与冻结协议保留。

决策标识为 `FREEZE_EXCHANGE_NEIGHBOR_CONSENSUS_PILOTS`。

## 2026-12-29 · 变更厂内首试为共享 KV 整页联合选择

- 在 GQA 共享的整页真实缓存预算下，首试比较跨查询统计的联合选择、预算相同的强对照与机制消融。先核验离线资产，再以四卡冒烟和分层样本记录长文问答质量、缓存字节、显存峰值与分阶段耗时。按回传读数决定是否单独冻结正式实验。 [首试协议](protocols/kv_pilot_v1.md) · [厂内指南](../docs/factory/kv_pilot.md)
- 选择题相邻干扰作为首备。若共享 KV 缺关键资产、超过排期或未达到冻结前提，再评估启用首备。证据集合交换与数学解答重复错误校正暂缓。各案已有冻结协议和代码保留。

决策标识为 `PRIORITIZE_SHARED_KV_PILOT`。

## 2026-12-31 · 收束共享 KV 并启用相邻干扰首试

- #105 对应 `63b59d37b14589839d73bb1d7ad809f8f083f1a3`，四包 11 片校验通过。预检、四卡冒烟、规划与独立裁决完成，三个启动入口的累计用时约 24 分 52 秒，规划已计入首试。 [共享 KV 协议 §4–5](protocols/kv_pilot_v1.md)
- 规划 32 簇锁定 delete。裁决 256 簇的 768 个窗只出现 1 次预定救回，要求至少 31 次。题均 F1 按百分制计，联合臂 31.4276，锁定线 31.2895，裁决区最强轻量线 entropy 31.7641，稠密参考 39.3767。联合臂距稠密 7.9492 点，大于 entropy 的 7.6126 点。对固定 entropy 的差为 −0.3365 点，配对 95% 区间 [−1.5331, 0.7960] 点。存储和峰值两门通过，`opportunity`、`beats_all`、`shrinks_gap` 三门未过，判 `RESEARCH_STOP`，本版止于首试。
- 启用已冻结的案 2。固定四次呈现，在同预算对照和去方向消融下检验相邻干扰校正。先无卡核查 HellaSwag 训练题、正式三集排重键、历史接触与四区独立性。缺项停报。通过后由厂内运行一次四卡首试，规划区 U 的单侧上界低于 0.02 即收束，否则自动进入独立裁决。仅 `PRIORITY` 进入正式方案评估。证据交换和数学选答暂缓。 [冻结协议](protocols/neighbor_pilot_v1.md) · [厂内指南](../docs/factory/neighbor_pilot.md)

决策标识为 `STOP_SHARED_KV_START_NEIGHBOR_PILOT`。

## 2026-12-31 · 相邻干扰首试复核

- #106 对应 `03d640376e16f03aa68f205875e60333c1aeb61d`，规划、裁决两包共 29 片校验通过。四卡首试约 370 秒，16 条抽核最大中心分差 0，首选翻转 0。规划前 `balanced_log` 和平衡池 DeepSets 调参同为 1,370/1,536，依冻结顺序选前者为 B。A 为去方向消融。规划 U 单侧上界 0.06380，判 `OPEN_JUDGE`。 [冻结协议第 3、4 节](protocols/neighbor_pilot_v1.md)
- 裁决 U 为 246/6,144，单侧上界 0.04606。三种子先在题簇内平均，重采 2,048 簇共 10,000 次。本法、B、A 分别答对 5,389、5,387、5,403 次。本法相对 B 改对 68、改错 66，主差 **+0.0326 个百分点**，双侧 95% 区间 [−0.4395, +0.5046]，单侧上界 +0.4232 个百分点。按 MMLU 去重数 13,936 计算的单一主检验情景功效 0.9978。主差点估计严格为正，协议在此处只看符号。
- 相对 A 改对 59、改错 73，净差 **−0.2279 个百分点**，双侧 95% 区间 [−0.6348, +0.1628]。高干扰层 −17/1,563，低层 +3/4,581。相对 A 均差为负，高层收益也未达标。判 `INCONCLUSIVE`，案 2 止于首试。正式实验未触发。证据交换和数学选答维持暂缓。
- 运行包中的模型摘要一致，原无卡记录的摘要转述有一位差异。ARC 文件去重后 3,548 题，完整 Challenge 测试划分覆盖及组成待核。以上数值适用于已回传划分。仅补核身份与履历，若有冲突则复核输入有效性。 [补核指南](../docs/factory/neighbor_pilot.md)
