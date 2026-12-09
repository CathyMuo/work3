"""Work 3 progress board: read-only local web page (research briefing + live run progress).

    bash scripts/run_board.sh            # http://127.0.0.1:8766/
    python -m work3.board [--host 127.0.0.1] [--port 8766] [--drzero-dir DIR] [--arm-root DIR]

Standard library only. It never writes anything; it only reads
  research/EXPERIMENT_PLAN.md, research/STATE.json, research/DECISION_LOG.md (this repo); the roadmap card is
  research/STATE.json's "phases" and "timeline" (roadmap()), the closed P0-P2 line is kept folded (legacy_roadmap())
  <run>/timings.txt, <run>/logs/*.log (tails), <run>/*.json summaries, <run>/eval/iter*/ dumps
  nvidia-smi (optional, 5 s timeout)
Run directories: $DRZERO_DIR/work3_p0, $DRZERO_DIR/work3_p1 and, for P2,
$ARM_ROOT/{beta,ncp}/work3_p0|work3_p1 (env BOARD_P0_OUT / BOARD_P1_OUT override).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from work3.wiki_rsi_progress import board_runs, progress_root

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).resolve().parent / "board_page.html"
STALL_SECONDS = 20 * 60
TAIL_BYTES = 400_000
P0_THRESHOLD = 0.306

# Stage plan per run kind: (stage name, display name, default hours for the ETA)
P0_STAGES = [("prepare_train", "准备训练种子", 0.3), ("prepare_test", "准备测试集", 0.1),
             ("prepare_val", "抽取验证集", 0.02)]
for _t in (1, 2, 3):
    P0_STAGES += [(f"iter{_t}_challenger", f"第{_t}轮 出题者训练（50 步）", 8.0),
                  (f"iter{_t}_gen_data", f"第{_t}轮 生成题池", 4.0),
                  (f"iter{_t}_pool_check", f"第{_t}轮 题池检查", 0.02),
                  (f"iter{_t}_solver", f"第{_t}轮 解题者训练（50 步）", 6.0),
                  (f"iter{_t}_convert", f"第{_t}轮 转 HF", 0.1),
                  (f"eval{_t}", f"第{_t}轮 评测（51,713 题）", 3.0)]
P0_STAGES.append(("eval0", "基座模型评测（参考）", 3.0))
ARM_STAGES = [s for s in P0_STAGES if not s[0].startswith("prepare") and s[0] != "eval0"]
# `run_p0.sh ablate` (feedback #11): iteration-3 solver retrained with micro-batch 2, then 1
ABLATE_STAGES = []
for _m in (2, 1):
    ABLATE_STAGES += [(f"ablate_micro{_m}", f"微批次 {_m}：解题者训练（50 步）", 3.2),
                      (f"ablate_micro{_m}_convert", f"微批次 {_m}：转 HF", 0.05),
                      (f"ablate_micro{_m}_eval", f"微批次 {_m}：评测（51,713 题）", 1.6)]
# Evaluation runs verl validation over data/test.parquet in batches of data.val_batch_size=256 and
# prints "validation generation end" after each batch: 51,713 questions -> 203 batches.
EVAL_QUESTIONS = 51_713
EVAL_BATCH = 256
EVAL_DONE = re.compile(r"validation generation end")
P1_STAGES = [("pool1", "题池 1 诊断（基座解题）", 2.0), ("pool3", "题池 3 诊断（solver_iter2）", 2.0),
             ("parity", "与上游提示一致性检查", 0.5)]
P1_ARM_STAGES = [("pool3", "题池 3 诊断", 2.0)]

ERROR_PATTERNS = {"traceback": re.compile(r"Traceback \(most recent call last\)"),
                  "failed": re.compile(r"\bFAILED\b"),
                  "oom": re.compile(r"CUDA out of memory|OutOfMemoryError"),
                  "undefined_function": re.compile(r"undefined function: (\w+)")}
TQDM = re.compile(r"(?:(?P<desc>[^\r\n|:]{1,60}):\s*)?(?P<pct>\d{1,3})%\|[^|\r\n]*\|\s*(?P<n>\d+)/(?P<total>\d+)"
                  r"(?:\s*\[(?P<info>[^\]\r\n]*)\])?")
STEP_LINE = re.compile(r"step:(\d+) - (.*)")
FINAL_REWARD = re.compile(r"Final rewards: Avg ([-\d.eE]+)")
ARM_REWARD = re.compile(r"\[work3 reward (\w+)\] call (\d+): .*mean difficulty ([-\d.]+)")


# ---------------------------------------------------------------- small helpers
def load_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def tail_text(path: Path, nbytes: int = TAIL_BYTES) -> str:
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean_lines(text: str) -> List[str]:
    """Split on newlines and carriage returns (tqdm), drop ANSI codes and empty lines."""
    text = ANSI.sub("", text)
    return [ln for ln in re.split(r"[\r\n]+", text) if ln.strip()]


class Counter:
    """Incremental count of pattern matches in a growing file (whole file, not just its tail).
    jsonl=True also collects the top-level "k" of each record (P1 questions)."""

    def __init__(self):
        self.files: Dict[tuple, dict] = {}
        self.lock = threading.Lock()

    def get(self, path: Path, pattern: Optional["re.Pattern"] = None, jsonl: bool = False) -> dict:
        try:
            st = path.stat()
        except OSError:
            return {"count": 0, "lines": 0, "k": {}}
        key = (str(path), pattern.pattern if pattern else None, jsonl)
        with self.lock:
            e = self.files.get(key)
            if e is None or st.st_size < e["offset"] or st.st_ino != e["ino"]:
                e = {"offset": 0, "ino": st.st_ino, "rest": b"", "count": 0, "lines": 0, "k": {}}
                self.files[key] = e
            if st.st_size > e["offset"]:
                with path.open("rb") as f:
                    f.seek(e["offset"])
                    while True:
                        data = f.read(8 << 20)
                        if not data:
                            break
                        e["offset"] += len(data)
                        data = e["rest"] + data
                        cut = data.rfind(b"\n")
                        e["rest"] = data[cut + 1:] if cut >= 0 else data
                        body = data[:cut + 1] if cut >= 0 else b""
                        if pattern is not None:
                            e["count"] += len(pattern.findall(body.decode("utf-8", "replace")))
                        if jsonl:
                            for line in body.split(b"\n"):
                                if not line.strip():
                                    continue
                                e["lines"] += 1
                                m = re.search(rb'"k":\s*(\d+)', line)
                                if m:
                                    e["k"][m.group(1).decode()] = e["k"].get(m.group(1).decode(), 0) + 1
            return {"count": e["count"], "lines": e["lines"], "k": dict(e["k"])}


COUNTER = Counter()


def parse_timings(path: Path) -> Dict[str, dict]:
    """Last entry per stage. Lines: `name seconds [exit_code end_epoch]`."""
    out: Dict[str, dict] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        parts = line.split()
        if len(parts) < 2 or not parts[1].isdigit():
            continue
        rc = int(parts[2]) if len(parts) >= 3 and parts[2].lstrip("-").isdigit() else None
        end = float(parts[3]) if len(parts) >= 4 and parts[3].isdigit() else None
        out[parts[0]] = {"seconds": int(parts[1]), "rc": rc, "end": end}
    return out


def tqdm_seconds(s: str) -> Optional[int]:
    """'45' / '01:10' / '4:23:56' / '1 day, 2:03:04' -> seconds (tqdm's elapsed / remaining)."""
    s = s.strip()
    days = 0
    m = re.match(r"(\d+)\s+days?,\s*(.*)", s)
    if m:
        days, s = int(m.group(1)), m.group(2)
    parts = s.split(":")
    if not s or not all(p.strip().isdigit() for p in parts) or len(parts) > 3:
        return None
    sec = 0
    for p in parts:
        sec = sec * 60 + int(p)
    return days * 86400 + sec


def tqdm_progress(text: str) -> Dict[str, dict]:
    """Latest progress per bar description, with tqdm's own elapsed / remaining when printed."""
    bars: Dict[str, dict] = {}
    for m in TQDM.finditer(text):
        desc = (m.group("desc") or "").strip() or "progress"
        info = (m.group("info") or "").strip()
        bar = {"n": int(m.group("n")), "total": int(m.group("total")), "pct": int(m.group("pct")), "info": info}
        t = re.match(r"([^<,]+)<([^,]+)", info)              # "elapsed<remaining, rate"
        if t:
            bar["elapsed_s"], bar["remaining_s"] = tqdm_seconds(t.group(1)), tqdm_seconds(t.group(2))
        bars[desc] = bar
    return bars


def step_metrics(text: str, keys=("critic/score/mean", "response_length/mean", "timing_s/step",
                                  "actor/entropy")) -> List[dict]:
    rows = []
    for line in clean_lines(text):
        m = STEP_LINE.search(line)
        if not m:
            continue
        row = {"step": int(m.group(1))}
        for item in m.group(2).split(" - "):
            k, _, v = item.partition(":")
            if k in keys:
                x = _num(v)
                if x is not None:
                    row[k] = x
        rows.append(row)
    return rows


def reward_series(text: str) -> List[float]:
    vals = [float(x) for x in FINAL_REWARD.findall(text)]
    if not vals:
        vals = [float(m[2]) for m in ARM_REWARD.findall(text)]
    return vals


_WRAPPED = re.compile(r"^(?:np|numpy|torch)?\.?\w*\((?P<v>[^,()]+)(?:,[^()]*)?\)$")   # np.float64(0.5), tensor(0.5, device=...)


def _num(v: str) -> Optional[float]:
    """A logged number. verl prints values with pprint.pformat, which shows numpy scalars as
    np.float64(0.5) under numpy 2 and tensors as tensor(0.5, ...)."""
    v = v.strip()
    m = _WRAPPED.match(v)
    if m:
        v = m.group("v").strip()
    try:
        x = float(v)
    except ValueError:
        return None
    return x if x == x and abs(x) != float("inf") else None    # NaN / inf are not JSON


def parse_step_items(body: str) -> Dict[str, float]:
    """All numeric `key:value` items of one verl console metrics line."""
    out = {}
    for item in body.split(" - "):
        k, sep, v = item.partition(":")
        if sep and k and " " not in k.strip():
            x = _num(v.strip())
            if x is not None:
                out[k.strip()] = x
    return out


class MetricsCache:
    """Incremental parse of training logs: every verl `step:N - k:v - ...` line plus the
    proposer reward prints. Re-reads only bytes appended since the previous call."""

    CHUNK = 8 << 20

    def __init__(self):
        self.files: Dict[str, dict] = {}
        self.lock = threading.Lock()

    def get(self, path: Path) -> dict:
        try:
            st = path.stat()
        except OSError:
            return {"rows": [], "rewards": [], "keys": []}
        key = str(path)
        with self.lock:
            e = self.files.get(key)
            if e is None or st.st_size < e["offset"] or st.st_ino != e["ino"]:
                e = {"offset": 0, "ino": st.st_ino, "rest": "", "steps": {}, "rewards": [], "keys": set()}
                self.files[key] = e
            if st.st_size > e["offset"]:
                with path.open("rb") as f:
                    f.seek(e["offset"])
                    while True:
                        data = f.read(self.CHUNK)
                        if not data:
                            break
                        e["offset"] += len(data)
                        text = e["rest"] + data.decode("utf-8", "replace")
                        cut = max(text.rfind("\n"), text.rfind("\r"))
                        e["rest"] = text[cut + 1:] if cut >= 0 else text
                        self._consume(e, text[:cut + 1] if cut >= 0 else "")
            rows = [dict(step=s, **v) for s, v in sorted(e["steps"].items())]
            return {"rows": rows, "rewards": list(e["rewards"]), "keys": sorted(e["keys"]),
                    "unparsed_step_lines": e.get("unparsed", 0)}

    @staticmethod
    def _consume(e: dict, text: str) -> None:
        text = ANSI.sub("", text)
        for line in re.split(r"[\r\n]+", text):
            if "step:" in line:
                m = STEP_LINE.search(line)
                if m:
                    items = parse_step_items(m.group(2))
                    if items:
                        e["steps"].setdefault(int(m.group(1)), {}).update(items)
                        e["keys"].update(items)
                    else:
                        e["unparsed"] = e.get("unparsed", 0) + 1
                    continue
            m = FINAL_REWARD.search(line)
            if m:
                x = _num(m.group(1))
                if x is not None:
                    e["rewards"].append(x)
                continue
            m = ARM_REWARD.search(line)
            if m:
                x = _num(m.group(3))
                if x is not None:
                    e["rewards"].append(x)


def reward_log_rows(path: Path) -> List[dict]:
    """P2 arms: one row per proposer-reward call (work3/ncp_reward.py)."""
    rows = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return rows
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        hist = r.get("k_hist") or {}
        n_valid = sum(hist.values()) or None
        row = {"call": r.get("call"), "mean_difficulty": r.get("mean_difficulty"),
               "mean_final": r.get("mean_final"), "valid_share": (r.get("valid") or 0) / (r.get("batch") or 1),
               "mean_w_mixed": r.get("mean_w_mixed"), "eta_mixed": r.get("eta_mixed"),
               "seconds": r.get("seconds"),
               "completion_tokens": (r.get("calls") or {}).get("completion_tokens")}
        if n_valid:
            for k, c in hist.items():
                row[f"k={k} share"] = c / n_valid
        rows.append(row)
    return rows


class History:
    """In-memory ring buffers for GPU and retriever samples (nothing is written to disk)."""

    def __init__(self, board: "Board", interval: float = 10.0, maxlen: int = 2160, gpu_fn=None):
        import collections

        self.board, self.interval = board, interval
        self.gpu = collections.deque(maxlen=maxlen)
        self.retriever: Dict[str, "collections.deque"] = collections.defaultdict(
            lambda: collections.deque(maxlen=maxlen))
        self.gpu_fn = gpu_fn or gpus
        self.reward = collections.deque(maxlen=maxlen)       # proposer-reward SGLang /metrics
        port = os.environ.get("BOARD_REWARD_PORT") or os.environ.get("REWARD_PORT") or "8101"

        def reward_fn():
            from work3.speed_probe import reward_metrics
            return reward_metrics(int(port))
        self.reward_fn = reward_fn if gpu_fn is None else None   # tests inject gpu_fn and skip HTTP
        self.lock = threading.Lock()
        self._last_ret: Dict[str, float] = {}

    def sample_once(self, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        g = self.gpu_fn()
        rm = self.reward_fn() if self.reward_fn else None
        with self.lock:
            if g:
                self.gpu.append({"t": now, "gpus": [{"util": x["util"], "power": x["power"],
                                                     "mem": x["mem_used"]} for x in g]})
            if rm:
                self.reward.append({"t": now, **rm})
            for run_id, _, run_dir, _, _ in self.board.specs:
                s = load_json(run_dir / "logs" / "retriever_stats.json")
                if s and s.get("updated") and s["updated"] != self._last_ret.get(run_id):
                    self._last_ret[run_id] = s["updated"]
                    self.retriever[run_id].append({"t": s["updated"], "p50": s.get("p50_ms"),
                                                   "p95": s.get("p95_ms"), "rps": s.get("requests_per_second"),
                                                   "in_flight": s.get("in_flight"),
                                                   "p50_low": s.get("p50_ms_low_load"),
                                                   "p95_low": s.get("p95_ms_low_load")})

    def start(self) -> None:
        def loop():
            while True:
                try:
                    self.sample_once()
                except Exception:  # noqa: BLE001 - sampling must never kill the board
                    pass
                time.sleep(self.interval)
        threading.Thread(target=loop, daemon=True, name="board-history").start()

    def snapshot(self) -> dict:
        with self.lock:
            return {"gpu": list(self.gpu), "retriever": {k: list(v) for k, v in self.retriever.items()},
                    "reward": list(self.reward), "interval": self.interval}


def scan_errors(text: str) -> dict:
    out = {k: len(p.findall(text)) for k, p in ERROR_PATTERNS.items()}
    names: Dict[str, int] = {}
    for n in ERROR_PATTERNS["undefined_function"].findall(text):
        names[n] = names.get(n, 0) + 1
    out["undefined_function_names"] = names
    lines = [ln for ln in clean_lines(text)
             if re.search(r"Error|FAILED|Traceback|out of memory", ln) and "undefined function" not in ln]
    out["last_lines"] = [ln[:300] for ln in lines[-3:]]
    return out


# ---------------------------------------------------------------- markdown (minimal, escaped)
def _inline(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<span title="\2" class="lnk">\1</span>', s)
    return s


def md_to_html(md: str) -> str:
    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        m = re.match(r"(#{1,4})\s+(.*)", line)
        if m:
            lvl = min(len(m.group(1)) + 1, 5)
            out.append(f"<h{lvl}>{_inline(m.group(2))}</h{lvl}>")
            i += 1
            continue
        if line.lstrip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            if rows:
                head = "".join(f"<th>{_inline(c)}</th>" for c in rows[0])
                body = "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in rows[1:])
                out.append(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")
            continue
        if re.match(r"\s*([-*]|\d+\.)\s+", line):
            items = []
            while i < len(lines) and re.match(r"\s*([-*]|\d+\.)\s+", lines[i]):
                items.append(re.sub(r"\s*([-*]|\d+\.)\s+", "", lines[i], count=1))
                i += 1
                while i < len(lines) and lines[i].startswith("  ") and lines[i].strip() \
                        and not re.match(r"\s*([-*]|\d+\.)\s+", lines[i]):
                    items[-1] += " " + lines[i].strip()
                    i += 1
            out.append("<ul>" + "".join(f"<li>{_inline(x)}</li>" for x in items) + "</ul>")
            continue
        para = []
        while i < len(lines) and lines[i].strip() and not re.match(r"(#{1,4}\s|\s*\||\s*([-*]|\d+\.)\s)", lines[i]):
            para.append(lines[i].strip())
            i += 1
        out.append(f"<p>{_inline(' '.join(para))}</p>")
    return "\n".join(out)


def research(root: Path = ROOT) -> dict:
    plan = (root / "research/EXPERIMENT_PLAN.md")
    log = (root / "research/DECISION_LOG.md")
    plan_md = plan.read_text(encoding="utf-8") if plan.exists() else ""
    log_md = log.read_text(encoding="utf-8") if log.exists() else ""
    entries = []
    for block in re.split(r"(?m)^## ", log_md)[1:]:
        title, _, body = block.partition("\n")
        entries.append({"title": title.strip(), "html": md_to_html(body)})
    return {"plan_html": md_to_html(plan_md), "state": load_json(root / "research/STATE.json") or {},
            "decisions": list(reversed(entries))}


# ---------------------------------------------------------------- runs
_EVAL_CACHE: Dict[str, tuple] = {}
_EVAL_LOCK = threading.Lock()


def eval_average(eval_dir: Path) -> Optional[dict]:
    """Seven-dataset EM of a finished evaluation dump (cached by mtime)."""
    files = sorted(eval_dir.glob("*.jsonl"))
    if len(files) != 1:
        return None
    key, mtime = str(files[0]), files[0].stat().st_mtime
    with _EVAL_LOCK:
        hit = _EVAL_CACHE.get(key)
        if hit and hit[0] == mtime:
            return hit[1]
    from work3 import p0_gate

    try:
        s = p0_gate.summarize_dump(files[0])
        val = {"average": s["average"], "em": s["em"], "problems": s["problems"]}
    except Exception as e:  # noqa: BLE001 - partially written dump etc.
        val = {"average": None, "error": repr(e)[:200]}
    with _EVAL_LOCK:
        _EVAL_CACHE[key] = (mtime, val)
    return val


STAGE_TEXT = {
    "prepare_train": "准备数据：生成出题种子、测试集和验证集。",
    "prepare_test": "准备数据：生成出题种子、测试集和验证集。",
    "prepare_val": "准备数据：生成出题种子、测试集和验证集。",
    "challenger": "出题者训练：出题者从维基百科文档出发，边搜索边出多跳题；每道题让解题者答 5 次，"
                  "按答对次数给出题奖励，再用强化学习（HRPO）更新出题者。共 50 步，每步 256 道题。",
    "gen_data": "生成题池：用刚训练好的出题者为解题者生成约 3.4 万道训练题（每个种子采样 5 次，取格式最好的一道）。",
    "pool_check": "题池检查：确认题池里存的是解题者提示（防止 pandas 版本问题写坏数据）。",
    "solver": "解题者训练：解题者在新题池上用 GRPO 训练 50 步，每题 5 次多轮“思考→搜索→作答”。",
    "convert": "转换检查点：把解题者的 FSDP 检查点转成 HuggingFace 格式，供下一轮出题者打分和评测使用。",
    "eval": "评测：在 7 个 QA 数据集（共 51,713 题）上用贪心解码测 EM，是 P0 门槛的依据。",
    "pool": "P1 诊断：抽题池中的题，每题解答 5 次，每次再做 2 次只打乱文档顺序的重放，测量成败中“运气”的占比。",
    "parity": "一致性检查：核对 P1 拼出的提示与上游 verl 逐字一致（只用 CPU）。",
}


def stage_type(name: str) -> str:
    """Stages of one type share a duration estimate and an explanation."""
    if name.startswith("prepare_"):
        return name
    m = re.fullmatch(r"ablate_micro\d+(?:_(convert|eval))?", name)
    if m:
        return m.group(1) or "solver"
    return re.sub(r"^iter\d_|\d$", "", name)


def stage_kind(name: str) -> str:
    """How progress is measured: train (verl Training Progress bar + step lines), eval (validation
    batches), gen (tqdm over generation batches), p1pool (P1 question records), other."""
    t = stage_type(name)
    if t in ("challenger", "solver"):
        return "train"
    if t == "eval":
        return "eval"
    if t == "gen_data":
        return "gen"
    if t == "pool":
        return "p1pool"
    return "other"


def stage_start(run_dir: Path, name: str) -> Optional[float]:
    """Start time written by run_p0.sh / run_p1.sh (r15+) as logs/<name>.start."""
    try:
        return float((run_dir / "logs" / f"{name}.start").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


NOISE_BARS = re.compile(r"Loading|Capturing|Fetching|shards|Compiling|Downloading|Processing", re.I)


def gen_bar(bars: Dict[str, dict]) -> Optional[dict]:
    """The question-generation bar: the largest non-trivial bar that is not model loading or
    CUDA-graph capture."""
    cands = [b for k, b in bars.items() if b.get("total") and b["total"] >= 2
             and not re.search(r"Rollout|Training Progress", k) and not NOISE_BARS.search(k)]
    return max(cands, key=lambda b: b["total"]) if cands else None


def eval_progress(run_dir: Path, name: str) -> dict:
    n = COUNTER.get(run_dir / "logs" / f"{name}.log", EVAL_DONE)["count"]
    total = -(-EVAL_QUESTIONS // EVAL_BATCH)
    return {"done": n, "total": total, "fraction": min(1.0, n / total),
            "text": f"已评测 {min(n * EVAL_BATCH, EVAL_QUESTIONS):,} / {EVAL_QUESTIONS:,} 题（{n} / {total} 批）",
            "basis": "按已完成的评测批次（每批 256 题）推算"}


_SAMPLES: Dict[tuple, List[tuple]] = {}
_SAMPLES_LOCK = threading.Lock()


def progress_rate(key: tuple, now: float, frac: float, window: float = 1800.0) -> Optional[float]:
    """Fraction per second over the board's own observations of a stage (last 30 min, at least
    2 min apart). Used when the stage has no recorded start time."""
    with _SAMPLES_LOCK:
        s = _SAMPLES.setdefault(key, [])
        if s and frac < s[-1][1]:          # restarted from a lower point
            s.clear()
        s.append((now, frac))
        while s and now - s[0][0] > window:
            s.pop(0)
        t0, f0 = s[0]
    if now - t0 < 120 or frac <= f0:
        return None
    return (frac - f0) / (now - t0)


P1_BATCH = re.compile(r"\[p1 pool\d\] batch (\d+): (\d+) drawn")
P1_AFTER = re.compile(r"\[p1 pool\d\] after batch (\d+): k=1 (\d+), k in 3-4 (\d+)")


def p1_pool_progress(run_dir: Path, name: str) -> dict:
    """P1 pool stage: question records (5 originals + 10 replays each), then 16 'lucky' re-runs
    of every k=1 question. Progress counts records against what was drawn."""
    p = name[-1]
    text = tail_text(run_dir / "logs" / f"{name}.log", 2_000_000)
    drawn = sum(int(m.group(2)) for m in P1_BATCH.finditer(text))
    after = list(P1_AFTER.finditer(text))
    q = COUNTER.get(run_dir / f"pool{p}_questions.jsonl", jsonl=True)
    lucky = COUNTER.get(run_dir / f"pool{p}_lucky.jsonl", jsonl=True)["lines"]
    k1 = int(after[-1].group(2)) if after else q["k"].get("1", 0)
    lucky_total = k1 if after else max(k1, round(0.25 * max(drawn, 1)))
    total = max(drawn, 1) + lucky_total
    done = min(q["lines"], max(drawn, q["lines"])) + lucky
    return {"done": done, "total": total, "fraction": min(0.99, done / total) if drawn else 0.0,
            "questions": q["lines"], "drawn": drawn, "lucky": lucky, "lucky_total": lucky_total,
            "k_hist": {k: q["k"].get(k, 0) for k in "012345"},
            "text": (f"已完成 {q['lines']} / {drawn or '—'} 题；运气重测 {lucky} / "
                     f"{lucky_total if after else '约 ' + str(lucky_total)} 题"),
            "basis": "按已写入的题目记录推算"}


LANE_SEGMENTS = [("出题者训练", ("challenger",)), ("生成题池", ("gen_data", "pool_check")),
                 ("解题者训练", ("solver", "convert")), ("评测", ("eval",))]


def _segment(label: str, members: List[dict], extra: Optional[dict] = None) -> dict:
    states = [m["state"] for m in members]
    if not members:
        state = "pending"
    elif "failed" in states:
        state = "failed"
    elif "stalled" in states:
        state = "stalled"
    elif "running" in states or ("done" in states and "pending" in states):
        state = "running"
    elif all(s == "done" for s in states):
        state = "done"
    else:
        state = "pending"
    est = sum(m["est_seconds"] for m in members)
    frac = (sum(m["est_seconds"] * m["fraction"] for m in members) / est) if est else 0.0
    seg = {"label": label, "state": state, "est_seconds": est, "fraction": frac,
           "seconds": sum(m["seconds"] or 0 for m in members) or None,
           "stages": [m["name"] for m in members]}
    seg.update(extra or {})
    return seg


def _lane_totals(lane: dict) -> dict:
    segs = lane["segments"]
    lane["est_seconds"] = round(sum(s["est_seconds"] for s in segs))
    lane["done_seconds"] = round(sum((s["seconds"] or s["est_seconds"]) if s["state"] == "done"
                                     else s["est_seconds"] * s["fraction"] for s in segs))
    lane["remaining_seconds"] = round(sum(s["est_seconds"] * (1 - s["fraction"]) for s in segs
                                          if s["state"] != "done"))
    return lane


def build_lanes(rows: List[dict], kind: str, evals: dict, has_summary: bool) -> List[dict]:
    """Group raw stages into a few readable lanes: 准备 / 第 t 轮 (4 segments) / 收尾."""
    return [_lane_totals(l) for l in _build_lanes(rows, kind, evals, has_summary)]


def _build_lanes(rows: List[dict], kind: str, evals: dict, has_summary: bool) -> List[dict]:
    by = {r["name"]: r for r in rows}
    lanes = []
    if kind == "p0":
        prep = [by[n] for n in ("prepare_train", "prepare_test", "prepare_val") if n in by]
        if prep:
            lanes.append({"label": "准备", "segments": [_segment("准备数据", prep)]})
        for t in (1, 2, 3):
            segs = []
            for label, types in LANE_SEGMENTS:
                names = [f"eval{t}"] if types == ("eval",) else [f"iter{t}_{x}" for x in types]
                members = [by[n] for n in names if n in by]
                if members:
                    extra = {"em": (evals.get(str(t)) or {}).get("average")} if types == ("eval",) else None
                    segs.append(_segment(label, members, extra))
            if segs:
                lanes.append({"label": f"第 {t} 轮", "segments": segs})
        tail = []
        if "eval0" in by:
            tail.append(_segment("基座模型评测（参考）", [by["eval0"]], {"em": (evals.get("0") or {}).get("average")}))
        tail.append({"label": "门槛判定", "state": "done" if has_summary else "pending", "est_seconds": 60,
                     "fraction": 1.0 if has_summary else 0.0, "seconds": None, "stages": []})
        lanes.append({"label": "收尾", "segments": tail})
    elif kind == "ablate":
        for m in sorted({re.match(r"ablate_(micro\d+)", r["name"]).group(1) for r in rows}, reverse=True):
            members = [r for r in rows if r["name"].startswith(f"ablate_{m}")]
            segs = []
            for label, typ in (("解题者训练", "solver"), ("转 HF", "convert"), ("评测", "eval")):
                mm = [r for r in members if stage_type(r["name"]) == typ]
                if mm:
                    segs.append(_segment(label, mm, {"em": (evals.get(m) or {}).get("average")} if typ == "eval" else None))
            lanes.append({"label": m.replace("micro", "微批次 "), "segments": segs})
    else:
        segs = [_segment(r["label"], [r]) for r in rows]
        segs.append({"label": "汇总判定", "state": "done" if has_summary else "pending", "est_seconds": 60,
                     "fraction": 1.0 if has_summary else 0.0, "seconds": None, "stages": []})
        lanes.append({"label": "诊断", "segments": segs})
    return lanes


def training_fraction(stage: str, bar: Optional[dict]) -> Optional[float]:
    """Share of this stage's 50 steps done. Proposer iterations resume (total 50/100/150)."""
    if not bar or not bar.get("total"):
        return None
    m = re.match(r"iter(\d)_challenger$", stage)
    base = 50 * (int(m.group(1)) - 1) if m else 0
    span = bar["total"] - base
    if span <= 0:
        return None
    return max(0.0, min(1.0, (bar["n"] - base) / span))


def parse_teardown(path: Path) -> Dict[str, dict]:
    """teardown_warnings.txt: `name exit_code what epoch` -- stages that exited nonzero after their
    output was completely written (run_p0.sh accepted them and went on)."""
    out: Dict[str, dict] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        parts = line.split()
        if len(parts) >= 2 and parts[1].lstrip("-").isdigit():
            end = float(parts[-1]) if len(parts) >= 3 and parts[-1].isdigit() else None
            out[parts[0]] = {"rc": int(parts[1]), "what": parts[2] if len(parts) >= 4 else "", "at": end}
    return out


def stage_rows(run_dir: Path, plan, now: float) -> List[dict]:
    tpath = run_dir / "timings.txt"
    timings = parse_timings(tpath)
    teardown = parse_teardown(run_dir / "teardown_warnings.txt")
    tmtime = tpath.stat().st_mtime if tpath.exists() else 0.0
    logs = run_dir / "logs"
    rows = []
    for name, label, hours in plan:
        log = logs / f"{name}.log"
        mtime = log.stat().st_mtime if log.exists() else None
        t = timings.get(name)
        end = t["end"] if t and t["end"] is not None else tmtime   # old two-field timings lines
        if t and (mtime is None or mtime <= end + 5):
            if t["rc"] is None:   # p0-r1 lines carry no exit code: infer from the log tail
                failed = bool(re.search(r"Traceback \(most recent call last\)|Error executing job",
                                        tail_text(log, 20_000)))
            else:
                failed = t["rc"] != 0
            state = "failed" if failed else "done"
        elif mtime is not None:
            state = "running" if now - mtime < STALL_SECONDS else "stalled"
        else:
            state = "pending"
        rows.append({"name": name, "label": label, "state": state, "default_hours": hours,
                     "seconds": t["seconds"] if t else None, "log_mtime": mtime,
                     "warning": ({"rc": teardown[name]["rc"], "at": teardown[name]["at"]}
                                 if state == "done" and name in teardown else None)})
    return rows


def effective_seconds(row: dict, run_dir: Path) -> Optional[float]:
    """A stage's own working time, for ETAs. Up to r11 a finished stage could sit for hours
    before it was recorded (its background servers held the log pipe open), so a recorded time
    far above the default is replaced by the log's evidence: 50 x the mean step time for
    training, or the elapsed time of the finished progress bar, plus 10 minutes of start-up."""
    sec = row.get("seconds")
    if row.get("state") != "done" or not sec or sec <= 1.5 * row["default_hours"] * 3600:
        return sec
    text = tail_text(run_dir / "logs" / f"{row['name']}.log")
    times = [m["timing_s/step"] for m in step_metrics(text) if "timing_s/step" in m]
    if times and stage_kind(row["name"]) == "train":
        derived = 50 * sum(times) / len(times) + 600
    else:
        done = [b["elapsed_s"] for b in tqdm_progress(text).values()
                if b.get("total") and b.get("n") == b.get("total") and b.get("elapsed_s")]
        derived = max(done) + 600 if done else None
    return min(sec, derived) if derived else sec


def run_status(run_id: str, title: str, run_dir: Path, plan, kind: str, now: float) -> dict:
    rows = stage_rows(run_dir, plan, now)
    active = next((r for r in rows if r["state"] in ("running", "stalled", "failed")), None)
    current = None
    if active:
        text = tail_text(run_dir / "logs" / f"{active['name']}.log")
        bars = tqdm_progress(text)
        steps = step_metrics(text)
        current = {"stage": active["name"], "label": active["label"], "state": active["state"],
                   "started": None, "bars": bars, "last_step": steps[-1] if steps else None,
                   "updated": active["log_mtime"], "_steps": steps}
        if active["state"] in ("running", "stalled") and active["log_mtime"]:
            current["idle_seconds"] = round(now - active["log_mtime"])
    # Duration estimate per stage: observed mean of the same stage type, else the guide's default.
    observed: Dict[str, List[int]] = {}
    for r in rows:
        r["effective_seconds"] = effective_seconds(r, run_dir)
    for r in rows:
        sec = r["effective_seconds"]
        if r["state"] == "done" and sec and sec >= 0.05 * r["default_hours"] * 3600:
            observed.setdefault(stage_type(r["name"]), []).append(sec)
    last_end = max((t["end"] for t in parse_timings(run_dir / "timings.txt").values() if t["end"]), default=None)
    for r in rows:
        typ = stage_type(r["name"])
        r["est_seconds"] = (sum(observed[typ]) / len(observed[typ])) if typ in observed else r["default_hours"] * 3600
        r["fraction"] = 1.0 if r["state"] == "done" else 0.0
        if current and r["name"] == current["stage"] and r["state"] in ("running", "stalled"):
            kind_ = stage_kind(r["name"])
            start = stage_start(run_dir, r["name"]) or last_end
            current["kind"] = kind_
            current["started"] = start
            bar = current["bars"].get("Training Progress") if kind_ == "train" else None
            frac = training_fraction(r["name"], bar)
            if bar:
                mm = re.match(r"iter(\d)_challenger$", r["name"])
                base = 50 * (int(mm.group(1)) - 1) if mm else 0
                current["steps_done"], current["steps_total"] = max(0, bar["n"] - base), max(0, bar["total"] - base)
                current["progress_text"] = f"训练第 {current['steps_done']} / {current['steps_total']} 步"
            other = None
            if kind_ == "eval":
                p = eval_progress(run_dir, r["name"])
                frac, current["progress_text"], current["eta_basis"] = p["fraction"], p["text"], p["basis"]
            elif kind_ == "p1pool":
                p = p1_pool_progress(run_dir, r["name"])
                frac, current["progress_text"], current["eta_basis"] = p["fraction"], p["text"], p["basis"]
                current["p1"] = p
            elif frac is None:
                # question-pool generation and anything else with its own progress bar
                other = gen_bar(current["bars"])
                if other:
                    frac = other["n"] / other["total"]
                    current["progress_text"] = f"第 {other['n']} / {other['total']} 批"
            if frac is None and start:                         # no progress signal at all
                frac = min(0.95, max(0.0, (now - start) / r["est_seconds"]))
                current["eta_basis"] = "按这类步骤的典型耗时估计（这一步没有进度输出）"
                current["progress_estimated"] = True
            # Steps get slower as the proposer improves (more valid questions to score), so the
            # remaining time of a training stage uses the mean of its latest five step times;
            # before any step has finished it falls back to tqdm's own estimate.
            recent = [s["timing_s/step"] for s in current.pop("_steps", []) if "timing_s/step" in s][-5:]
            src = bar if bar and bar.get("remaining_s") is not None else other
            if recent and current.get("steps_total") and frac is not None and frac < 1:
                left = (current["steps_total"] - current["steps_done"]) * sum(recent) / len(recent)
                r["est_seconds"] = left / (1 - frac)
                current["eta_basis"] = f"按最近 {len(recent)} 步平均 {round(sum(recent) / len(recent))} 秒/步估计"
            elif src and src.get("remaining_s") is not None and frac is not None and frac < 1:
                r["est_seconds"] = src["remaining_s"] / (1 - frac)
                current["eta_basis"] = "按进度条的当前速度估计"
            elif (kind_ in ("eval", "p1pool") and start and frac and 0.02 <= frac < 1
                  and not current.get("progress_estimated")):
                r["est_seconds"] = (now - start) / frac            # rate so far, incl. model loading
                current["eta_basis"] += "，按目前的速度估计剩余时间"
            elif frac is not None and 0 < frac < 1 and not current.get("progress_estimated"):
                # no start time (a stage started by an older script): the board's own samples
                rate = progress_rate((str(run_dir), r["name"]), now, frac)
                if rate:
                    r["est_seconds"] = 1 / rate                    # remaining = (1 - frac) / rate
                    current["eta_basis"] = (current.get("eta_basis") or "") + "，按看板最近观测到的速度估计"
            current["fraction"] = frac
            current["elapsed_seconds"] = round(now - start) if start else None
            r["fraction"] = frac or 0.0
    total = sum(r["est_seconds"] for r in rows) or 1.0
    done_part = sum(r["est_seconds"] * r["fraction"] for r in rows)
    remaining = sum(r["est_seconds"] * (1 - r["fraction"]) for r in rows if r["state"] != "done")
    if current:
        current.pop("_steps", None)
        current["explain"] = STAGE_TEXT.get(stage_type(current["stage"]), "")
        row = next(r for r in rows if r["name"] == current["stage"])
        if row["state"] in ("running", "stalled"):
            current["stage_remaining_seconds"] = round(row["est_seconds"] * (1 - row["fraction"]))
            current["stage_finish_at"] = now + current["stage_remaining_seconds"]
    # errors over all logs (tails)
    errors = {"traceback": 0, "failed": 0, "oom": 0, "undefined_function": 0,
              "undefined_function_names": {}, "last_lines": []}
    plan_logs = [run_dir / "logs" / f"{r['name']}.log" for r in rows]
    for log in sorted((p for p in plan_logs if p.exists()), key=lambda p: p.stat().st_mtime):
        e = scan_errors(tail_text(log))
        for k in ("traceback", "failed", "oom", "undefined_function"):
            errors[k] += e[k]
        for n, c in e["undefined_function_names"].items():
            errors["undefined_function_names"][n] = errors["undefined_function_names"].get(n, 0) + c
        errors["last_lines"] += [f"{log.name}: {ln}" for ln in e["last_lines"]]
    errors["last_lines"] = errors["last_lines"][-5:]
    evals = {}
    if kind == "p0":
        for t in (0, 1, 2, 3):
            d = run_dir / "eval" / f"iter{t}"
            if d.is_dir() and any(r["name"] == f"eval{t}" and r["state"] == "done" for r in rows):
                evals[str(t)] = eval_average(d)
    elif kind == "ablate":
        for r in rows:
            m = re.fullmatch(r"ablate_(micro\d+)_eval", r["name"])
            if m and r["state"] == "done":
                evals[m.group(1)] = eval_average(run_dir / "eval_ablate" / m.group(1))
    p1_pools = ({r["name"]: p1_pool_progress(run_dir, r["name"]) for r in rows
                 if stage_kind(r["name"]) == "p1pool" and r["state"] != "pending"} if kind == "p1" else {})
    summary_name = {"p0": "p0_summary.json", "p1": "p1_summary.json", "ablate": "p0_diag_ablate.json"}[kind]
    summary = load_json(run_dir / summary_name) if kind != "ablate" else None
    started = any(r["state"] != "pending" for r in rows)
    return {"id": run_id, "title": title, "dir": str(run_dir), "kind": kind, "exists": run_dir.is_dir(),
            "started": started, "stages": rows, "current": current,
            "eta_seconds": round(remaining) if run_dir.is_dir() else None,
            "overall_fraction": done_part / total, "finish_at": (now + remaining) if started else None,
            "est_total_seconds": round(total),
            "est_by_type": {stage_type(r["name"]): r["est_seconds"] for r in rows},
            "lanes": build_lanes(rows, kind, evals, bool(summary)),
            "errors": errors, "evals": evals, "threshold": P0_THRESHOLD, "p1_pools": p1_pools,
            "ablate_done": kind == "ablate" and (run_dir / "p0_diag_ablate.json").exists(),
            "teardown_warnings": [{"name": r["name"], "label": r["label"], **r["warning"]}
                                  for r in rows if r.get("warning")],
            "summary": ({k: summary.get(k) for k in ("verdict", "problems", "pooled", "primary",
                                                     "threshold_iter3_average")} if summary else None),
            "retriever": load_json(run_dir / "logs" / "retriever_stats.json"),
            "pool_checks": {p.stem: (load_json(p) or {}).get("ok") for p in sorted(run_dir.glob("pool_check_iter*.json"))}}


class Board:
    def __init__(self, drzero_dir: Optional[str], arm_root: Optional[str], root: Path = ROOT):
        self.root = root
        dz = Path(drzero_dir) if drzero_dir else None
        p0 = os.environ.get("BOARD_P0_OUT") or (str(dz / "work3_p0") if dz else None)
        wiki_legacy = os.environ.get("BOARD_WIKI_LEGACY_ROOT") or p0
        self.wiki_legacy = Path(wiki_legacy) if wiki_legacy else None
        p1 = os.environ.get("BOARD_P1_OUT") or (str(dz / "work3_p1") if dz else None)
        ar = Path(arm_root) if arm_root else (dz.parent / "drzero_p2" if dz else None)
        self.specs = []
        if p0:
            self.specs.append(("p0", "P0 复现 Dr. Zero", Path(p0), P0_STAGES, "p0"))
            self.specs.append(("p0-ablate", "P0 消融：第 3 轮解题者（微批次 2 / 1）", Path(p0), ABLATE_STAGES, "ablate"))
        if p1:
            self.specs.append(("p1", "P1 噪声诊断", Path(p1), P1_STAGES, "p1"))
        if ar:
            for arm in ("beta", "ncp"):
                self.specs.append((f"p2-{arm}", f"P2 {arm} 臂", ar / arm / "work3_p0", ARM_STAGES, "p0"))
                self.specs.append((f"p2-{arm}-p1", f"P2 {arm} 臂 · 题池 3 诊断", ar / arm / "work3_p1",
                                   P1_ARM_STAGES, "p1"))
        self.p2_summary = ar / "p2_summary.json" if ar else None
        self.metrics_cache = MetricsCache()
        self.history = History(self)

    def _spec(self, run_id: str):
        return next((s for s in self.specs if s[0] == run_id), None)

    def metric_stages(self, run_id: str) -> Optional[dict]:
        """Training / evaluation logs of a run that exist and carry metrics."""
        spec = self._spec(run_id)
        if not spec:
            return None
        stages = []
        for n, label, _ in spec[3]:
            log = spec[2] / "logs" / f"{n}.log"
            if stage_kind(n) != "train" or not log.exists():
                continue
            d = self.metrics_cache.get(log)
            stages.append({"name": n, "label": label, "steps": len(d["rows"]),
                           "unparsed_step_lines": d.get("unparsed_step_lines", 0)})
        return {"run": run_id, "stages": stages, "kind": spec[4],
                "has_training": any(stage_kind(n) == "train" for n, _, _ in spec[3]),
                "reward_log": (spec[2] / "reward_log.jsonl").exists()}

    def metrics(self, run_id: str, stage: str, compare: bool = False) -> Optional[dict]:
        spec = self._spec(run_id)
        if not spec or stage not in {n for n, _, _ in spec[3]}:      # only known stage names
            return None
        m = re.match(r"iter(\d)_(\w+)$", stage)
        ab = re.fullmatch(r"ablate_micro\d+", stage)
        targets = [stage]
        if compare and m:
            targets = [f"iter{t}_{m.group(2)}" for t in (1, 2, 3)]
        elif compare and ab:   # the ablation runs next to P0's own iteration-3 solver (micro-batch 1)
            targets = ["iter3_solver"] + [n for n, _, _ in ABLATE_STAGES if re.fullmatch(r"ablate_micro\d+", n)]
            m = ab
        series = {}
        for name in targets:
            log = spec[2] / "logs" / f"{name}.log"
            if not log.exists():
                continue
            data = self.metrics_cache.get(log)
            mm = re.match(r"iter(\d)_challenger$", name)
            base = 50 * (int(mm.group(1)) - 1) if mm else 0     # proposer steps continue across iterations
            data["step_offset"] = base
            series[name] = data
        return {"run": run_id, "stage": stage, "compare": compare and bool(m), "series": series}

    def reward_log(self, run_id: str) -> Optional[dict]:
        spec = self._spec(run_id)
        if not spec:
            return None
        return {"run": run_id, "rows": reward_log_rows(spec[2] / "reward_log.jsonl")}

    def state(self) -> dict:
        now = time.time()
        runs = [run_status(i, t, d, plan, k, now) for i, t, d, plan, k in self.specs]
        p2 = load_json(self.p2_summary) if self.p2_summary else None
        research_state = load_json(self.root / "research/STATE.json") or {}
        history = legacy_roadmap(runs, p2, research_state)
        left = [p["remaining_seconds"] for p in history if p["key"] in ("P0", "P1", "P2")
                and p.get("remaining_seconds") is not None]
        return {"now": now, "runs": runs, "gpus": gpus(), "p2": p2, "roadmap": roadmap(research_state, now),
                "roadmap_history": history, "pilots_remaining_seconds": sum(left) if left else None}

    def log_tail(self, run_id: str, lines: int = 80) -> Optional[dict]:
        spec = next((s for s in self.specs if s[0] == run_id), None)
        if not spec:
            return None
        names = {n for n, _, _ in spec[3]}       # only this run's stages (P0 and its ablation share a dir)
        logs = sorted((p for p in (spec[2] / "logs").glob("*.log") if p.stem in names or p.stem.startswith("retriever")),
                      key=lambda p: p.stat().st_mtime, reverse=True)
        if not logs:
            return {"file": None, "lines": []}
        return {"file": logs[0].name, "lines": [ln[:400] for ln in clean_lines(tail_text(logs[0], 200_000))[-lines:]]}


ROADMAP_GATES = {
    "P0": "第 3 轮 7 数据集平均 EM ≥ 0.306（论文 0.326）",
    "P1": "k=1 题的噪声占比 η ≥ 0.35，且比 k=3–4 的题高 ≥ 0.10",
    "P2": "NCP 比 Dr. Zero 高 ≥ 2 pp、比 Beta 高 ≥ 1 pp，且第 3 轮不下降",
    "M": "P2 通过后另行登记：多种子、7B、消融、推广",
}
VERDICT_TEXT = {"PASS": ("通过", "done"), "FAIL": ("未通过", "failed"), "INVALID": ("无效，需重跑", "stalled"),
                "GO": ("通过（GO）", "done"), "NO-GO": ("未通过（NO-GO）", "failed")}


PENDING = "待定"
BEIJING = timezone(timedelta(hours=8))
PHASE_STATES = ("done", "running", "pending", "failed", "stalled")
DEFAULT_TIMELINE_BASIS = "按时间窗口已过比例计算，不代表工作量完成度"


def parse_moment(value) -> Optional[float]:
    """Seconds since the epoch of "YYYY-MM-DD" or an ISO date-time; Beijing time when no offset is given."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        moment = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return (moment if moment.tzinfo else moment.replace(tzinfo=BEIJING)).timestamp()


def percent(value) -> Optional[float]:
    """A progress value (25, 25.0, "25", "25%") clamped to 0..100; None when missing or not a number."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        value = value.strip().rstrip("%").strip()
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return max(0.0, min(100.0, number))


def days_text(value, estimate: bool = False) -> str:
    """"26 天", "约 5.2 天（估计）"; a non-numeric string is shown as written; anything else is 待定."""
    if isinstance(value, bool) or value is None:
        return PENDING
    if isinstance(value, str):
        text = value.strip()
        try:
            value = float(text)
        except ValueError:
            if not text:
                return PENDING
            return text + ("（估计）" if estimate and "估计" not in text else "")
    if not isinstance(value, (int, float)) or value != value or value < 0:
        return PENDING
    text = f"{value:.0f} 天" if float(value).is_integer() else f"{value:.1f} 天"
    return f"约 {text}（估计）" if estimate else text


def moment_text(value) -> str:
    """"2027-01-23T19:59+08:00" -> "2027-01-23 19:59" (Beijing time); a date or free text is shown as written."""
    if not isinstance(value, str) or not value.strip():
        return PENDING
    seconds = parse_moment(value)
    if seconds is None or "T" not in value:
        return value.strip()
    return datetime.fromtimestamp(seconds, BEIJING).strftime("%Y-%m-%d %H:%M")


def _text(value, estimate: bool = False) -> str:
    if not isinstance(value, str) or not value.strip():
        return PENDING
    text = moment_text(value)
    return text + ("（估计）" if estimate and "估计" not in text else "")


def _state_of(raw: dict, progress: Optional[float]) -> str:
    if raw.get("state") in PHASE_STATES:
        return raw["state"]
    if progress is None:
        return "pending"
    return "done" if progress >= 100 else ("running" if progress > 0 else "pending")


def _status_of(raw: dict, state: str, progress: Optional[float]) -> str:
    if isinstance(raw.get("status_text"), str) and raw["status_text"].strip():
        return raw["status_text"].strip()
    if progress is None:
        return PENDING
    return {"done": "已完成", "running": f"进行中 {progress:g}%", "failed": "未通过", "stalled": "受阻"}.get(state, "未开始")


def _progress_text(progress: Optional[float]) -> str:
    return PENDING if progress is None else f"{progress:g}%"


def phase_view(raw, now: float, start: Optional[float] = None) -> dict:
    """One roadmap phase of research/STATE.json, ready to render. Fields (all optional):
    key, title, what, gate, result, progress (0-100), progress_basis, state, status_text, substeps
    [{title, progress, state}], started / ended (dates; "timeline.start" names the timeline's start), used_days,
    remaining_days, eta, estimate (the names of the fields that are estimates), basis.
    Live values win over the snapshot fields: elapsed time comes from started (to ended, or now) when it parses,
    else from used_days; the remaining time of an unfinished phase from eta when it parses, else from
    remaining_days; a finished phase has 0 天 left. Whatever is missing reads 待定."""
    raw = raw if isinstance(raw, dict) else {}
    estimate = {name for name in (raw.get("estimate") or []) if isinstance(name, str)}
    substeps = []
    for item in raw.get("substeps") or []:
        item = item if isinstance(item, dict) else {}
        value = percent(item.get("progress"))
        state = _state_of(item, value)
        substeps.append({"title": str(item.get("title") or PENDING), "progress": value, "state": state,
                         "progress_text": _progress_text(value)})
    progress = percent(raw.get("progress"))
    derived = False
    if progress is None and substeps and all(step["progress"] is not None for step in substeps):
        progress = round(sum(step["progress"] for step in substeps) / len(substeps), 1)
        derived = True
    state = _state_of(raw, progress)
    started = start if raw.get("started") == "timeline.start" else parse_moment(raw.get("started"))
    ended = parse_moment(raw.get("ended"))
    if started is not None and started <= (ended if ended is not None else now):
        used = days_text(((ended if ended is not None else now) - started) / 86400, "used_days" in estimate)
    else:
        used = days_text(raw.get("used_days"), "used_days" in estimate)
    eta = parse_moment(raw.get("eta"))
    if state == "done":
        remaining = "0 天"
    elif eta is not None:
        left = (eta - now) / 86400
        remaining = days_text(left, "eta" in estimate) if left >= 0 else "已过预计完成时刻，待更新"
    else:
        remaining = days_text(raw.get("remaining_days"), "remaining_days" in estimate)
    basis = raw.get("progress_basis") if isinstance(raw.get("progress_basis"), str) else None
    if derived and not basis:
        basis = "按子步骤平均"
    return {"key": str(raw.get("key") or ""), "title": str(raw.get("title") or PENDING),
            "what": str(raw.get("what") or ""), "gate": str(raw.get("gate") or ""),
            "result": raw.get("result") if isinstance(raw.get("result"), str) else None,
            "progress": progress, "progress_text": _progress_text(progress), "progress_basis": basis,
            "state": state, "status": _status_of(raw, state, progress), "substeps": substeps,
            "used_text": used, "remaining_text": remaining, "eta_text": _text(raw.get("eta"), "eta" in estimate),
            "basis": str(raw.get("basis") or "")}


def timeline_view(state: dict, now: float, phases: List[dict]) -> dict:
    """The overall bar: the share of the window from timeline.start to timeline.end (or the last deadline) that has
    passed, clamped to 0..100, plus the days left to each deadline and how many phases are done."""
    raw = state.get("timeline") if isinstance(state.get("timeline"), dict) else {}
    start = parse_moment(raw.get("start"))
    deadlines = []
    for item in raw.get("deadlines") or []:
        if not isinstance(item, dict):
            continue
        at = parse_moment(item.get("at"))
        label = str(item.get("label") or "截止")
        deadlines.append({"label": label, "at": moment_text(item.get("at")),
                          "seconds": at,
                          "left_text": (days_text((at - now) / 86400) if at is not None and at >= now
                                        else "已过" if at is not None else PENDING)})
    end = parse_moment(raw.get("end"))
    if end is None and any(item["seconds"] is not None for item in deadlines):
        end = max(item["seconds"] for item in deadlines if item["seconds"] is not None)
    progress = None
    if start is not None and end is not None and end > start:
        progress = round(100 * max(0.0, min(1.0, (now - start) / (end - start))), 1)
    confirmed = raw.get("start_confirmed") is True
    done = sum(1 for phase in phases if phase["state"] == "done")
    return {"start": raw.get("start") if isinstance(raw.get("start"), str) else None,
            "start_text": raw["start"] if start is not None else PENDING,
            "start_confirmed": confirmed,
            "start_note": str(raw.get("start_note") or ("" if confirmed else "起点待用户确认")),
            "progress": progress, "progress_text": _progress_text(progress),
            "used_text": days_text((now - start) / 86400) if start is not None and now >= start else PENDING,
            "remaining_text": "；".join(f"距{item['label']} {item['left_text']}" for item in deadlines) or PENDING,
            "eta_text": "；".join(f"{item['label']} {item['at']}" for item in deadlines) or PENDING,
            "deadlines": [{key: item[key] for key in ("label", "at", "left_text")} for item in deadlines],
            "phases_done": f"{done}/{len(phases)}" if phases else PENDING,
            "basis": str(raw.get("basis") or DEFAULT_TIMELINE_BASIS)}


def roadmap(state: dict, now: Optional[float] = None) -> dict:
    """The research roadmap of research/STATE.json: the phases (state["phases"]) and the overall timeline
    (state["timeline"]). Never raises on a missing or malformed field; what is missing reads 待定."""
    state = state if isinstance(state, dict) else {}
    now = time.time() if now is None else now
    timeline = state.get("timeline") if isinstance(state.get("timeline"), dict) else {}
    start = parse_moment(timeline.get("start"))
    phases = [phase_view(raw, now, start) for raw in (state.get("phases") or []) if isinstance(raw, dict)] \
        if isinstance(state.get("phases"), list) else []
    return {"phases": phases, "timeline": timeline_view(state, now, phases),
            "updated_at": str(state.get("updated_at") or PENDING),
            "estimate_note": str(state.get("estimate_note") or "标「估计」的时长与时刻都是估计，不是实测")}


def legacy_roadmap(runs: List[dict], p2: Optional[dict], state: dict) -> List[dict]:
    """The P0-P2 roadmap of the closed Dr. Zero line, computed from its run directories (shown folded)."""
    by = {r["id"]: r for r in runs}
    p0 = by.get("p0") or {}
    p0_types = p0.get("est_by_type") or {}     # observed-or-default seconds per stage type in P0

    def run_time(r: dict, like_p0: bool) -> tuple:
        """(total, remaining) seconds; P2 arms not yet started are estimated from P0's stage times."""
        if like_p0 and p0_types and not r["started"]:
            total = sum(p0_types.get(stage_type(s["name"]), s["est_seconds"]) for s in r["stages"])
            return total, total
        total = r.get("est_total_seconds") or 0
        return total, (r.get("eta_seconds") or 0) if r["started"] else total

    def phase(key, title, what, run_ids, verdict=None, result=None, like_p0=()):
        rs = [by[i] for i in run_ids if i in by]
        if verdict in VERDICT_TEXT:
            status, cls = VERDICT_TEXT[verdict]
        elif any(r["started"] for r in rs):
            done = [r["overall_fraction"] for r in rs if r["started"]]
            status, cls = f"进行中 {round(100 * sum(done) / max(1, len(rs)))}%", "running"
        else:
            status, cls = "未开始", "pending"
        times = [run_time(r, r["id"] in like_p0) for r in rs]
        total = round(sum(t for t, _ in times)) if rs else None
        remaining = 0 if verdict in VERDICT_TEXT else (round(sum(x for _, x in times)) if rs else None)
        return {"key": key, "title": title, "what": what, "gate": ROADMAP_GATES.get(key, ""),
                "status": status, "state": cls, "result": result,
                "est_seconds": total, "remaining_seconds": remaining}

    p0_em = [(t, e.get("average")) for t, e in sorted((p0.get("evals") or {}).items())
             if t != "0" and e and e.get("average") is not None]
    p0_res = f"第 {p0_em[-1][0]} 轮 EM {p0_em[-1][1]:.3f}" if p0_em else None
    p1 = by.get("p1") or {}
    pooled = ((p1.get("summary") or {}).get("pooled") or {})
    p1_res = (f"η(k=1) {pooled['eta_k1']:.2f}，差值 {pooled['diff']:.2f}"
              if pooled.get("eta_k1") is not None and pooled.get("diff") is not None else None)
    prim = (p2 or {}).get("primary") or {}
    p2_res = (f"NCP−Dr.Zero {prim['ncp_minus_drzero'] * 100:+.1f} pp"
              if prim.get("ncp_minus_drzero") is not None else None)
    venue = (state.get("target_venue") or {})
    p1_verdict = (p1.get("summary") or {}).get("verdict")
    if p1_verdict == "NO-GO" and not (p2 or {}).get("verdict"):
        # frozen rule: P1 NO-GO stops the NCP direction, so P2 and its main experiments never run
        stopped = {"status": "已取消（P1 未通过）", "state": "pending", "est_seconds": 0, "remaining_seconds": 0}
        out = _roadmap_list(phase, p0, p0_res, p1, p1_res, p2, p2_res, venue)
        for ph in out:
            if ph["key"] == "P2":
                ph.update(stopped, what="NCP 方向按冻结规则停止；下一步：微批次消融 + 重新调研")
            elif ph["key"] == "M":
                ph.update(stopped, what="等新方向确定后另行登记")
        return out
    return _roadmap_list(phase, p0, p0_res, p1, p1_res, p2, p2_res, venue)


def _roadmap_list(phase, p0, p0_res, p1, p1_res, p2, p2_res, venue) -> List[dict]:
    return [
        phase("P0", "P0 复现基线", "复现 Dr. Zero 3B 三轮自我进化", ["p0"],
              (p0.get("summary") or {}).get("verdict"), p0_res),
        phase("P1", "P1 噪声诊断", "测题池里“运气”的占比，证伪核心假设", ["p1"],
              (p1.get("summary") or {}).get("verdict"), p1_res),
        phase("P2", "P2 方法对比", "Dr. Zero / Beta 平滑 / NCP 三臂对比",
              ["p2-beta", "p2-ncp", "p2-beta-p1", "p2-ncp-p1"], (p2 or {}).get("verdict"), p2_res,
              like_p0=("p2-beta", "p2-ncp")),
        phase("M", "主实验", "多种子、7B、消融、推广到其他自博弈", []),
        {"key": "S", "title": "投稿", "what": f"{venue.get('primary', 'ICML 2027')}（备选 {venue.get('alternative', 'SIGIR 2027')}）",
         "gate": f"{venue.get('decide_by', '2026-12-15')} 前确定投哪个会", "status": "预计 2027-01 下旬",
         "state": "pending", "result": None},
    ]


def gpus() -> Optional[List[dict]]:
    try:
        res = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,"
                              "power.draw,power.limit", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    out = []
    for line in res.stdout.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) != 7:
            continue
        num = lambda x: float(x) if re.fullmatch(r"[\d.]+", x) else None
        out.append({"index": p[0], "name": p[1], "util": num(p[2]), "mem_used": num(p[3]),
                    "mem_total": num(p[4]), "power": num(p[5]), "power_limit": num(p[6])})
    return out


def make_handler(board: Board):
    class Handler(BaseHTTPRequestHandler):
        def send(self, code: int, body, kind: str) -> None:
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def json(self, value) -> None:
            self.send(200, json.dumps(value, ensure_ascii=False), "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            q = parse_qs(url.query)
            try:
                if url.path in ("/", "/index.html"):
                    self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/research":
                    self.json(research(board.root))
                elif url.path == "/api/wiki-rsi":
                    self.json({"runs": board_runs(progress_root(), time.time(), legacy_root=board.wiki_legacy)})
                elif url.path == "/api/briefing":
                    path = board.root / "research" / "briefing.html"
                    body = path.read_bytes() if path.exists() else "<p>research/briefing.html 不存在</p>".encode()
                    self.send(200, body, "text/html; charset=utf-8")
                elif url.path == "/api/state":
                    self.json(board.state())
                elif url.path == "/api/log":
                    t = board.log_tail(q.get("run", [""])[0])
                    self.json(t) if t is not None else self.send(404, "unknown run", "text/plain; charset=utf-8")
                elif url.path == "/api/stages":
                    t = board.metric_stages(q.get("run", [""])[0])
                    self.json(t) if t is not None else self.send(404, "unknown run", "text/plain; charset=utf-8")
                elif url.path == "/api/metrics":
                    t = board.metrics(q.get("run", [""])[0], q.get("stage", [""])[0],
                                      q.get("compare", ["0"])[0] == "1")
                    self.json(t) if t is not None else self.send(404, "unknown run or stage",
                                                                 "text/plain; charset=utf-8")
                elif url.path == "/api/rewardlog":
                    t = board.reward_log(q.get("run", [""])[0])
                    self.json(t) if t is not None else self.send(404, "unknown run", "text/plain; charset=utf-8")
                elif url.path == "/api/history":
                    self.json(board.history.snapshot())
                else:
                    self.send(404, "not found", "text/plain; charset=utf-8")
            except Exception as e:  # noqa: BLE001 - keep the board alive
                self.send(500, f"board error: {e!r}", "text/plain; charset=utf-8")

        def log_message(self, *args) -> None:
            pass
    return Handler


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 only on a trusted internal network")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--drzero-dir", default=os.environ.get("DRZERO_DIR"))
    p.add_argument("--arm-root", default=os.environ.get("ARM_ROOT"))
    a = p.parse_args(argv)
    board = Board(a.drzero_dir, a.arm_root)
    board.history.start()
    server = ThreadingHTTPServer((a.host, a.port), make_handler(board))
    print(f"Work 3 board on http://{a.host}:{a.port}/  (runs: "
          + ", ".join(str(s[2]) for s in board.specs) + "); Ctrl-C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
