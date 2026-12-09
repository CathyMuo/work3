"""Work 3 progress board: read-only local web page (research briefing, research roadmap, GPU strip).

    bash scripts/run_board.sh            # http://127.0.0.1:8766/
    python -m work3.board [--host 127.0.0.1] [--port 8766]

Standard library only. It never writes anything; it only reads
  research/EXPERIMENT_PLAN.md, research/STATE.json, research/DECISION_LOG.md, research/briefing.html (this repo);
  the roadmap card is research/STATE.json's "phases" and "timeline" (roadmap())
  nvidia-smi (optional, 5 s timeout)
There are no run cards: the board shows 当前无运行卡 until a run card is added back for the current plan.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).resolve().parent / "board_page.html"


def load_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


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



class Board:
    def __init__(self, root: Path = ROOT):
        self.root = root

    def state(self) -> dict:
        now = time.time()
        research_state = load_json(self.root / "research/STATE.json") or {}
        return {"now": now, "runs": [], "gpus": gpus(), "roadmap": roadmap(research_state, now)}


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
            try:
                if url.path in ("/", "/index.html"):
                    self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/research":
                    self.json(research(board.root))
                elif url.path == "/api/briefing":
                    path = board.root / "research" / "briefing.html"
                    body = path.read_bytes() if path.exists() else "<p>research/briefing.html 不存在</p>".encode()
                    self.send(200, body, "text/html; charset=utf-8")
                elif url.path == "/api/state":
                    self.json(board.state())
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
    a = p.parse_args(argv)
    board = Board()
    server = ThreadingHTTPServer((a.host, a.port), make_handler(board))
    print(f"Work 3 board on http://{a.host}:{a.port}/ (no run cards); Ctrl-C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
