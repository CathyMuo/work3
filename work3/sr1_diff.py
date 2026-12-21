"""Read-only export of the factory's Search-R1 code differences (CPU only, no network, writes only its output
directory):

    python -m work3.sr1_diff run [--repo DIR] [--overlay DIR] [--out DIR]
    python -m work3.sr1_diff selftest

(a) the repository: commit, status, the diff of its changed tracked files against its own HEAD, and the files of its
HEAD tree (and of its working tree) that differ from the upstream reference commit recorded in sr1_reference.json,
with the HEAD content of the key files that differ;
(b) the overlay directory: every entry (type, size, git blob id, link target) compared with the same relative path
in the repository, unified diffs of the text files that differ, and the content of the text files that exist only in
the overlay; plus the retrieval port and the max_turns / retriever.url settings found in the overlay's scripts.

Git runs with --no-optional-locks (it never writes the index). Files whose name looks like a secret are listed by
name only and never read; every text that is written out passes through redaction (secret-like assignments, token
shapes, URL credentials) and is made ASCII with backslash escapes. The return bundle has the format of the earlier
entries (rspo_bundle). Standard library only; Python 3.9 compatible.
"""

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from work3.asset_formats import REDACTED, redact
from work3.asset_inventory import GIT_ENV, code_fingerprint, utc_now
from work3.dgr_train import REFERENCE, blob_sha1
from work3.rspo_bundle import PART_MAX, build, parse, split, part_names

SCHEMA = "work3-sr1-diff-v1"
REPO_DEFAULT = "/root/develop/workspace/Search-R1-main"
OVERLAY_DEFAULT = "/root/sr1_overlay"
OUT_NAME = "sr1-diff"
CODE_FILES = ("scripts/run_sr1_diff.sh", "work3/sr1_diff.py", "work3/sr1_reference.json", "work3/dgr_train.py",
              "work3/asset_formats.py", "work3/asset_inventory.py", "work3/rspo_bundle.py",
              "work3/wiki_rsi_progress.py")
TEXT_SUFFIXES = {".py", ".sh", ".bash", ".yaml", ".yml", ".json", ".txt", ".md", ".cfg", ".toml", ".ini",
                 ".jinja", ".conf", ".env.example"}
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", "wandb", "outputs", "verl_checkpoints", "checkpoints",
             "data", ".cache", "node_modules", "ray_results", ".pytest_cache", ".mypy_cache", "rl_logs", "hydra",
             "models", "corpus", "index"}
SENSITIVE = re.compile(r"(?i)(^\.env$|^\.env\.|(^|[_.-])tokens?([_.-]|$)|secret|credential|passw|\.pem$|\.key$|^id_rsa|"
                       r"^id_ed25519|"
                       r"^\.netrc$|^\.npmrc$|^\.pypirc$|^\.git-credentials$|^authorized_keys$|^known_hosts$)")
SECRET_ASSIGN = re.compile(r"(?i)(\b(?:[a-z0-9]+[_-])*(?:api[_-]?key|access[_-]?key|secret(?:[_-]?key)?|password|"
                           r"passwd|token|auth[_-]?token|credentials?)\b[\"']?\s*[:=]\s*)([^\n]+)")
LIMITS = {"text_file": 256 << 10, "diff_file": 1 << 20, "hash_file": 64 << 20, "listing": 20000,
          "diff_total": 600 << 10, "content_total": 400 << 10, "status_lines": 400, "log_lines": 20}
EXIT_PASS, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
OWN_NAMES = re.compile(r"(sr1_diff\.json|repo_tracked\.diff|repo_vs_upstream\.json|overlay_listing\.json|"
                       r"overlay\.diff|overlay_added\.json|return_bundle(\.part\d+of\d+)?\.txt)")
PORT = re.compile(r"port\s*=\s*(\d{2,5})")
SETTING = re.compile(r"\b(max_turns|retriever\.url|retriever\.topk|data\.val_batch_size)=(\"[^\"]*\"|'[^']*'|\S+)")


def redact_text(text):
    return redact(SECRET_ASSIGN.sub(lambda match: match.group(1) + REDACTED, text))


def ascii_text(text):
    return text.encode("ascii", "backslashreplace").decode("ascii")


def clip(text, limit=200):
    text = str(text)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def is_text_name(path):
    name = Path(path).name
    return Path(path).suffix in TEXT_SUFFIXES or name in ("Dockerfile", "Makefile", "requirements.txt")


def read_redacted(path, limit):
    """The redacted text of a small UTF-8 file, or None (too big, binary or unreadable)."""
    try:
        if os.path.getsize(path) > limit:
            return None
        data = Path(path).read_bytes()
    except OSError:
        return None
    if b"\0" in data:
        return None
    try:
        return redact_text(data.decode("utf-8"))
    except UnicodeDecodeError:
        return None


def git(repo, *args, timeout=120):
    """(returncode, stdout text) of a read-only git command; (None, error) when git cannot run."""
    command = ["git", "--no-optional-locks", "-c", "safe.directory=*", "-c", "core.fsmonitor=false",
               "-c", "core.quotepath=off", "-C", str(repo), *args]
    try:
        done = subprocess.run(command, capture_output=True, timeout=timeout, env={**os.environ, **GIT_ENV})
    except (OSError, subprocess.SubprocessError) as error:
        return None, f"{type(error).__name__}: {error}"
    return done.returncode, done.stdout.decode("utf-8", "replace")


def load_reference(path=REFERENCE):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


# ----------------------------------------------------------------------------- (a) the repository

def repo_facts(repo, reference):
    repo = Path(repo)
    out = {"path": str(repo), "exists": repo.is_dir(), "git": False}
    if not repo.is_dir():
        return out, "", {}
    code, head = git(repo, "rev-parse", "HEAD")
    if code != 0:
        out["git_error"] = clip(head, 300)
    else:
        out["git"] = True
        out["head"] = head.strip()
        _, when = git(repo, "log", "-1", "--format=%cI")
        out["head_date"] = when.strip()
        _, log = git(repo, "log", f"-n{LIMITS['log_lines']}", "--format=%H%x09%cI%x09%s")
        out["log"] = [clip(ascii_text(redact_text(line)), 200) for line in log.splitlines()]
        _, status = git(repo, "status", "--porcelain=v1", "--untracked-files=normal")
        lines = status.splitlines()
        out["status"] = [ascii_text(redact_text(line)) for line in lines[:LIMITS["status_lines"]]]
        out["status_total"] = len(lines)
        out["tracked_changed"] = [line[3:] for line in lines if line[:2] != "??"]
        code, exists = git(repo, "cat-file", "-e", reference["commit"] + "^{commit}")
        out["reference_commit_in_history"] = code == 0
    tracked_diff = ""
    if out["git"]:
        _, tracked_diff = git(repo, "diff", "HEAD", "--no-color", "--no-ext-diff")
        _, stat = git(repo, "diff", "HEAD", "--stat", "--no-color")
        out["tracked_diff_stat"] = [ascii_text(line) for line in stat.splitlines()[-40:]]
        tracked_diff = ascii_text(redact_text(tracked_diff))
    upstream = upstream_facts(repo, reference, out["git"])
    return out, tracked_diff, upstream


def upstream_facts(repo, reference, use_git):
    """Files differing from the upstream reference: in the HEAD tree (git ls-tree, exact blob ids) and in the working
    tree (blob ids computed from the files); HEAD content of the key files that differ."""
    files = reference["files"]
    out = {"commit": reference["commit"], "head_tree": None, "working_tree": None, "key_contents": {}}
    head_blobs = None
    if use_git:
        code, text = git(repo, "ls-tree", "-r", "HEAD")
        if code == 0:
            head_blobs = {}
            for line in text.splitlines():
                meta, _, path = line.partition("\t")
                parts = meta.split()
                if len(parts) == 3 and parts[1] == "blob":
                    head_blobs[path] = parts[2]
            out["head_tree"] = classify_blobs(head_blobs, files)
    working = {}
    for relative in files:
        path = Path(repo) / relative
        if path.is_file():
            try:
                working[relative] = blob_sha1(path.read_bytes())
            except OSError:
                pass
    out["working_tree"] = classify_blobs(working, files, extra=False)
    budget = LIMITS["content_total"]
    for relative in reference["key_files"]:
        differs = head_blobs is not None and head_blobs.get(relative) not in (None, files[relative]["blob"])
        if not differs:
            continue
        code, text = git(repo, "show", f"HEAD:{relative}")
        if code != 0 or len(text.encode("utf-8")) > LIMITS["text_file"] or len(text) > budget:
            out["key_contents"][relative] = None
            continue
        out["key_contents"][relative] = ascii_text(redact_text(text))
        budget -= len(text)
    return out


def classify_blobs(found, reference_files, extra=True):
    same = sorted(path for path, blob in found.items() if reference_files.get(path, {}).get("blob") == blob)
    modified = sorted(path for path, blob in found.items() if path in reference_files and
                      reference_files[path]["blob"] != blob)
    missing = sorted(path for path in reference_files if path not in found)
    out = {"same": len(same), "modified": modified, "missing": missing}
    if extra:
        out["added"] = sorted(path for path in found if path not in reference_files)[:2000]
    return out


# ----------------------------------------------------------------------------- (b) the overlay

def walk(root, limit=LIMITS["listing"]):
    """Entries under root without following directory links: [(relative path, kind, absolute path)], skipped
    directories and whether the listing was cut."""
    root = Path(root)
    entries, skipped, cut = [], [], False
    for current, directories, names in os.walk(root, followlinks=False):
        relative_dir = Path(current).relative_to(root)
        keep = []
        for name in sorted(directories):
            path = Path(current) / name
            relative = str(relative_dir / name) if str(relative_dir) != "." else name
            if path.is_symlink():
                entries.append((relative, "dir_link", path))
            elif name in SKIP_DIRS:
                skipped.append(relative)
            else:
                keep.append(name)
        directories[:] = keep
        for name in sorted(names):
            relative = str(relative_dir / name) if str(relative_dir) != "." else name
            path = Path(current) / name
            entries.append((relative, "file_link" if path.is_symlink() else "file", path))
        if len(entries) > limit:
            cut = True
            break
    return entries[:limit], skipped, cut


def overlay_facts(overlay, repo, reference):
    overlay, repo = Path(overlay), Path(repo)
    summary = {"path": str(overlay), "exists": overlay.is_dir()}
    listing, diffs, added = [], [], {}
    if not overlay.is_dir():
        return summary, listing, "", added
    entries, skipped, cut = walk(overlay)
    summary.update(skipped_dirs=skipped[:200], listing_cut=cut)
    diff_budget, content_budget = LIMITS["diff_total"], LIMITS["content_total"]
    counts = {}
    truncated = []
    for relative, kind, path in entries:
        row = {"path": relative, "kind": kind}
        if kind in ("dir_link", "file_link"):
            try:
                row["target"] = os.readlink(path)
            except OSError:
                row["target"] = None
        if kind == "dir_link":
            row["status"] = "dir_link"
        elif SENSITIVE.search(Path(relative).name):
            row["status"] = "skipped_sensitive"
        else:
            row.update(compare_file(path, repo / relative))
            if row["status"] == "differs" and is_text_name(relative):
                text = unified(repo / relative, path, relative)
                if text is None:
                    row["diff"] = "not_text_or_too_large"
                elif len(text) > diff_budget:
                    row["diff"] = "over_budget"
                    truncated.append(relative)
                else:
                    diffs.append(text)
                    diff_budget -= len(text)
                    row["diff"] = "included"
            elif row["status"] == "overlay_only" and is_text_name(relative):
                text = read_redacted(path, LIMITS["text_file"])
                if text is None:
                    row["content"] = "not_text_or_too_large"
                elif len(text) > content_budget:
                    row["content"] = "over_budget"
                    truncated.append(relative)
                else:
                    added[relative] = ascii_text(text)
                    content_budget -= len(text)
                    row["content"] = "included"
        counts[row["status"]] = counts.get(row["status"], 0) + 1
        listing.append(row)
    in_overlay = {relative for relative, _, _ in entries}
    summary["counts"] = counts
    summary["key_files_absent_in_overlay"] = [path for path in reference["key_files"] if path not in in_overlay]
    summary["truncated"] = truncated[:200]
    summary["settings"] = overlay_settings(overlay, entries)
    return summary, listing, "".join(diffs), added


def compare_file(path, counterpart):
    """Status of one overlay file against the repository's file at the same relative path."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return {"status": "unreadable"}
    row = {"size": size}
    if size <= LIMITS["hash_file"]:
        try:
            row["blob"] = blob_sha1(Path(path).read_bytes())
        except OSError:
            return {"status": "unreadable", "size": size}
    if not counterpart.is_file():
        row["status"] = "overlay_only"
        return row
    try:
        other = os.path.getsize(counterpart)
    except OSError:
        row["status"] = "repo_unreadable"
        return row
    if "blob" in row and other <= LIMITS["hash_file"]:
        try:
            same = blob_sha1(counterpart.read_bytes()) == row["blob"]
        except OSError:
            row["status"] = "repo_unreadable"
            return row
    else:
        same = None if size == other else False
    row["status"] = "same" if same else ("differs" if same is False else "size_equal_unhashed")
    return row


def unified(repo_file, overlay_file, relative):
    before = read_redacted(repo_file, LIMITS["diff_file"])
    after = read_redacted(overlay_file, LIMITS["diff_file"])
    if before is None or after is None:
        return None
    lines = difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                 fromfile="repo/" + relative, tofile="overlay/" + relative, n=3)
    text = "".join(line if line.endswith("\n") else line + "\n" for line in lines)
    return ascii_text(text)


def overlay_settings(overlay, entries):
    """Retrieval ports in retrieval_server.py files and the settings the overlay's launch scripts pass."""
    ports, settings = {}, {}
    for relative, kind, path in entries:
        if kind != "file" or SENSITIVE.search(Path(relative).name):
            continue
        if relative.endswith("retrieval_server.py"):
            text = read_redacted(path, LIMITS["diff_file"]) or ""
            ports[relative] = sorted(set(PORT.findall(text)))
        elif relative.endswith(".sh"):
            text = read_redacted(path, LIMITS["text_file"]) or ""
            found = {key: value.strip("\"'") for key, value in SETTING.findall(text)}
            if found:
                settings[relative] = {key: clip(ascii_text(value), 200) for key, value in found.items()}
    return {"retrieval_ports": ports, "scripts": settings}


# ----------------------------------------------------------------------------- run and bundle

def run_export(repo, overlay, out, reference_path=REFERENCE):
    started = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reference = load_reference(reference_path)
    errors = []
    summary = {"schema": SCHEMA, "started_utc": utc_now(), "reference_commit": reference["commit"]}
    files = {}
    try:
        repo_out, tracked_diff, upstream = repo_facts(repo, reference)
        summary["repo"] = repo_out
        summary["upstream"] = {key: value for key, value in upstream.items() if key != "key_contents"}
        summary["upstream"]["key_contents_included"] = sorted(key for key, value in upstream["key_contents"].items()
                                                              if value is not None)
        files["repo_tracked.diff"] = tracked_diff
        files["repo_vs_upstream.json"] = json.dumps(upstream, ensure_ascii=True, sort_keys=True, indent=1) + "\n"
    except Exception as error:  # reported, the export goes on
        errors.append({"part": "repo", "error": clip(f"{type(error).__name__}: {error}", 400),
                       "trace": traceback.format_exc()[-1500:]})
    try:
        overlay_out, listing, overlay_diff, added = overlay_facts(overlay, repo, reference)
        summary["overlay"] = overlay_out
        files["overlay_listing.json"] = json.dumps(listing, ensure_ascii=True, sort_keys=True, indent=0) + "\n"
        files["overlay.diff"] = overlay_diff
        files["overlay_added.json"] = json.dumps(added, ensure_ascii=True, sort_keys=True, indent=1) + "\n"
    except Exception as error:
        errors.append({"part": "overlay", "error": clip(f"{type(error).__name__}: {error}", 400),
                       "trace": traceback.format_exc()[-1500:]})
    summary["errors"] = errors
    fingerprint, _ = code_fingerprint(files=CODE_FILES)
    summary["code"] = {"fingerprint": fingerprint}
    summary["finished_utc"] = utc_now()
    summary["seconds"] = round(time.time() - started, 1)
    files["sr1_diff.json"] = json.dumps(summary, ensure_ascii=True, sort_keys=True, indent=1) + "\n"
    for name, text in files.items():
        (out / name).write_text(text, encoding="ascii")
    sections = [(name, files[name].encode("ascii")) for name in ("sr1_diff.json", "repo_tracked.diff",
                                                                  "repo_vs_upstream.json", "overlay_listing.json",
                                                                  "overlay.diff", "overlay_added.json")
                if name in files]
    verdict = "PASS" if not errors else "FAIL"
    head = summary.get("repo", {}).get("head")
    data = build({"experiment": "sr1_diff", "verdict": verdict, "fingerprint": fingerprint,
                  "factory_repo_head": head or "none"}, sections)
    parts = split(data)
    for old in out.glob("return_bundle*.txt"):
        old.unlink()
    names = part_names(len(parts))
    for name, part in zip(names, parts):
        (out / name).write_bytes(part)
    within = all(len(part) <= PART_MAX for part in parts)
    verdict = "PASS" if not errors and within else "FAIL"
    line = {"verdict": verdict, "checks": {"no_errors": not errors, "bundle_parts_within_limit": within},
            "repo_head": head, "tracked_changed": summary.get("repo", {}).get("tracked_changed"),
            "upstream_head_modified": len(((summary.get("upstream") or {}).get("head_tree") or {}).get("modified", [])),
            "overlay_counts": (summary.get("overlay") or {}).get("counts"),
            "bundle": [str(out / name) for name in names], "seconds": summary["seconds"]}
    return (EXIT_PASS if verdict == "PASS" else EXIT_FAIL), line


def foreign_entries(out):
    try:
        return sorted(item.name for item in Path(out).iterdir() if not OWN_NAMES.fullmatch(item.name))
    except OSError:
        return []


# ----------------------------------------------------------------------------- selftest

def selftest():
    """A synthetic repository (git, when git can run) and overlay; checks categories, redaction and the bundle."""
    checks = {}
    secret = "sk-" + "A1b2C3d4E5f6G7h8I9j0K"
    with tempfile.TemporaryDirectory(prefix="sr1-diff-selftest-") as scratch:
        scratch = Path(scratch)
        repo, overlay, out = scratch / "repo", scratch / "overlay", scratch / "out"
        (repo / "verl" / "trainer").mkdir(parents=True)
        (repo / "verl" / "trainer" / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
        (repo / "train.sh").write_text("python -m verl.trainer.main_ppo max_turns=4\n", encoding="utf-8")
        files = {"verl/trainer/a.py": {"blob": blob_sha1(b"x = 1\ny = 2\n"), "size": 12},
                 "train.sh": {"blob": "0" * 40, "size": 1}}
        reference = scratch / "reference.json"
        reference.write_text(json.dumps({"commit": "0" * 40, "files": files,
                                         "key_files": ["verl/trainer/a.py", "train.sh"]}), encoding="utf-8")
        have_git = git(scratch, "--version")[0] == 0
        if have_git:
            for args in (("init", "-q"), ("add", "-A"), ("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm",
                                                         "init")):
                git(repo, *args)
            (repo / "verl" / "trainer" / "a.py").write_text("x = 1\ny = 3\n", encoding="utf-8")
        (overlay / "verl" / "trainer").mkdir(parents=True)
        (overlay / "verl" / "trainer" / "a.py").write_text("x = 1\ny = 2\nz = 4\n", encoding="utf-8")
        (overlay / "train_keep.sh").write_text(f"export OPENAI_API_KEY={secret}\npython -m verl.trainer.main_ppo "
                                               "max_turns=2 retriever.url=http://127.0.0.1:8002/retrieve\n",
                                               encoding="utf-8")
        (overlay / "server_token.txt").write_text(secret, encoding="utf-8")
        (overlay / "search_r1" / "search").mkdir(parents=True)
        (overlay / "search_r1" / "search" / "retrieval_server.py").write_text(
            "uvicorn.run(app, host='0.0.0.0', port=8002)\n", encoding="utf-8")
        (overlay / "data").mkdir()
        (overlay / "data" / "big.parquet").write_bytes(b"\0" * 10)
        try:
            (overlay / "link.sh").symlink_to(repo / "train.sh")
        except OSError:
            pass
        code, line = run_export(repo, overlay, out, reference)
        summary = json.loads((out / "sr1_diff.json").read_text(encoding="ascii"))
        listing = {row["path"]: row for row in json.loads((out / "overlay_listing.json").read_text(encoding="ascii"))}
        everything = "".join(path.read_text(encoding="ascii") for path in out.iterdir())
        checks["exit_pass"] = code == EXIT_PASS and line["verdict"] == "PASS"
        checks["secret_never_written"] = secret not in everything
        checks["sensitive_not_read"] = listing.get("server_token.txt", {}).get("status") == "skipped_sensitive"
        checks["overlay_differs"] = listing.get("verl/trainer/a.py", {}).get("status") == "differs" and \
            "+z = 4" in (out / "overlay.diff").read_text(encoding="ascii")
        checks["overlay_only_included"] = "train_keep.sh" in json.loads(
            (out / "overlay_added.json").read_text(encoding="ascii"))
        checks["data_dir_skipped"] = "data" in summary["overlay"]["skipped_dirs"]
        checks["port_found"] = summary["overlay"]["settings"]["retrieval_ports"].get(
            "search_r1/search/retrieval_server.py") == ["8002"]
        checks["script_settings"] = summary["overlay"]["settings"]["scripts"].get("train_keep.sh", {}).get(
            "max_turns") == "2"
        checks["upstream_working_tree"] = summary["upstream"]["working_tree"]["modified"] == (
            ["train.sh", "verl/trainer/a.py"] if have_git else ["train.sh"])
        if have_git:
            checks["tracked_diff"] = "+y = 3" in (out / "repo_tracked.diff").read_text(encoding="ascii") and \
                summary["repo"]["tracked_changed"] == ["verl/trainer/a.py"]
        bundle = (out / "return_bundle.txt").read_text(encoding="ascii")
        header, sections = parse(bundle)
        checks["bundle_roundtrip"] = header.get("experiment") == "sr1_diff" and all(item["ok"] for item in sections)
        refused = scratch / "busy"
        refused.mkdir()
        (refused / "other.txt").write_text("x", encoding="utf-8")
        checks["refuses_foreign"] = foreign_entries(refused) == ["other.txt"]
    return all(checks.values()), checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run")
    one.add_argument("--repo", default=REPO_DEFAULT)
    one.add_argument("--overlay", default=OVERLAY_DEFAULT)
    one.add_argument("--out", default=None, help="output directory (default $WIKI_RSI_ROOT/sr1-diff)")
    sub.add_parser("selftest")
    args = parser.parse_args(argv)
    if args.command == "selftest":
        passed, checks = selftest()
        print(json.dumps({"selftest": "PASS" if passed else "FAIL", "checks": checks}))
        return EXIT_PASS if passed else EXIT_FAIL
    from work3.wiki_rsi_progress import progress_root

    out = Path(args.out) if args.out else progress_root() / OUT_NAME
    if out.exists() and not out.is_dir():
        print(json.dumps({"verdict": "REFUSED", "reason": f"{out} is not a directory"}))
        return EXIT_USAGE
    foreign = foreign_entries(out)
    if foreign:
        print(json.dumps({"verdict": "REFUSED", "reason": f"{out} holds files this export did not write",
                          "examples": foreign[:5]}))
        return EXIT_USAGE
    code, line = run_export(args.repo, args.overlay, out)
    print(json.dumps(line))
    return code


if __name__ == "__main__":
    sys.exit(main())
