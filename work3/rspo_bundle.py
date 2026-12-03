"""ASCII text bundle of the retrieval-smoothing diagnostic: sections with checksums, splitting at line boundaries into
parts of at most PART_MAX bytes, joining and verified unpacking. Standard library only.

Frozen protocol: research/protocols/rspo_diag_v1.md (section 13, bundle format).
"""

import hashlib
import json
import re

MAGIC = "# work3 rspo diag return bundle v1"
PART_MAX = 90000
HEADER_RESERVE = 256  # more than the longest part header line
LINE_MAX = 89000
BUNDLE_NAME = "return_bundle.txt"

PART_HEADER = re.compile(r"# work3 rspo bundle part (\d+)/(\d+) total_bytes=(\d+) total_sha256=([0-9a-f]{64}) "
                         r"part_sha256=([0-9a-f]{64})")
BEGIN = re.compile(r"=====\s*BEGIN\s+(\S+)\s*\|\s*bytes=(\d+)\s*\|\s*sha256=([0-9a-f]{64})\s*\|\s*"
                   r"canonical_sha256=([0-9a-f]{64})\s*=====")
END = re.compile(r"=====\s*END\s+(\S+)\s*=====")


class BundleError(ValueError):
    """The bundle text is structurally broken."""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def canonical_text(name, data):
    """Whitespace-insensitive form of a section, so that a pasted copy can still be verified: .json is parsed and
    dumped with sorted keys, compact separators and ASCII escapes, .jsonl the same line by line, and other text has
    its whitespace runs collapsed and blank lines dropped."""
    text = data.decode("utf-8") if isinstance(data, bytes) else data
    lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]

    def dump(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    if name.endswith(".json"):
        return dump(json.loads("\n".join(lines)))
    if name.endswith(".jsonl"):
        return "\n".join(dump(json.loads(line)) for line in lines if line)
    return "\n".join(" ".join(line.split()) for line in lines if line)


def canonical_digest(name, data):
    return sha256(canonical_text(name, data).encode("utf-8"))


def check_name(name):
    if not re.fullmatch(r"[A-Za-z0-9._/-]+", name) or ".." in name or name.startswith("/") or \
            any(part in ("", ".") for part in name.split("/")):
        raise BundleError(f"unsafe section path {name!r}")
    return name


def section(name, data):
    check_name(name)
    text = data.decode("ascii")
    head = (f"===== BEGIN {name} | bytes={len(data)} | sha256={sha256(data)} | "
            f"canonical_sha256={canonical_digest(name, data)} =====")
    newline = "" if not text or text.endswith("\n") else "\n"
    return f"{head}\n{text}{newline}===== END {name} =====\n"


def build(header, sections):
    """The whole bundle as bytes. `sections` is a list of (name, bytes); every section must be ASCII."""
    names = [name for name, _ in sections]
    if len(set(names)) != len(names):
        raise BundleError("duplicate section names")
    for name, data in sections:
        if not data.isascii():
            raise ValueError(f"{name}: section is not ASCII")
    lines = [MAGIC]
    for key, value in {**header, "sections": json.dumps(names)}.items():
        value = str(value)
        if "\n" in value or "\r" in value:
            raise ValueError(f"header field {key} spans several lines")
        lines.append(f"{key}: {value}")
    return ("\n".join(lines) + "\n" + "".join(section(name, data) for name, data in sections)).encode("ascii")


def part_names(count):
    if count == 1:
        return [BUNDLE_NAME]
    return [f"return_bundle.part{index}of{count}.txt" for index in range(1, count + 1)]


def split(data):
    """The bundle as parts of at most PART_MAX bytes each, cut at line boundaries; one part when it already fits."""
    if len(data) <= PART_MAX:
        return [data]
    pieces = data.split(b"\n")
    lines = [piece + b"\n" for piece in pieces[:-1]] + ([pieces[-1]] if pieces[-1] else [])
    if any(len(line) > LINE_MAX for line in lines):
        raise ValueError(f"a line is longer than {LINE_MAX} bytes and cannot be placed in a part")
    chunks, current, size = [], [], 0
    for line in lines:
        if current and size + len(line) > PART_MAX - HEADER_RESERVE:
            chunks.append(b"".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line)
    if current:
        chunks.append(b"".join(current))
    total = sha256(data)
    return [(f"# work3 rspo bundle part {index}/{len(chunks)} total_bytes={len(data)} total_sha256={total} "
             f"part_sha256={sha256(chunk)}\n").encode("ascii") + chunk for index, chunk in enumerate(chunks, 1)]


def part_index(text):
    """The part number written on the first non-blank line, or None for an unsplit bundle."""
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if line.strip():
            match = PART_HEADER.fullmatch(line.strip())
            return int(match.group(1)) if match else None
    return None


def _part_body(lines, digest, position):
    end = len(lines)
    while end and lines[end - 1] == "":  # blank lines between parts may come from pasting
        end -= 1
    stem = "\n".join(lines[:end])
    for newlines in range(len(lines) - end + 2):
        body = (stem + "\n" * newlines).encode("utf-8")
        if sha256(body) == digest:
            return body
    raise BundleError(f"part {position}: checksum mismatch")


def join(parts_text):
    """Concatenate the parts (given in order), checking every part checksum, the numbering and the total."""
    blocks = []
    for text in parts_text:
        current = None
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            match = PART_HEADER.fullmatch(line.strip())
            if match:
                current = (match, [])
                blocks.append(current)
            elif current is not None:
                current[1].append(line)
            elif line.strip():
                raise BundleError("text before the first part header")
    if not blocks:
        raise BundleError("no part header found")
    count, total, digest = int(blocks[0][0].group(2)), int(blocks[0][0].group(3)), blocks[0][0].group(4)
    if len(blocks) != count:
        raise BundleError(f"expected {count} parts, found {len(blocks)}")
    bodies = []
    for position, (match, lines) in enumerate(blocks, 1):
        found = (int(match.group(1)), int(match.group(2)), int(match.group(3)), match.group(4))
        if found != (position, count, total, digest):
            raise BundleError(f"part {match.group(1)}/{match.group(2)} is out of order or from another bundle")
        bodies.append(_part_body(lines, match.group(5), position))
    data = b"".join(bodies)
    if len(data) != total or sha256(data) != digest:
        raise BundleError("the joined bundle does not match total_bytes and total_sha256")
    return data


def _read_section(name, match, body):
    candidates = ["\n".join(body) + "\n", "\n".join(body)] if body else [""]
    exact = next((text for text in candidates if sha256(text.encode("utf-8")) == match.group(3)), None)
    content = (exact if exact is not None else candidates[0]).encode("utf-8")
    try:
        canonical_ok = canonical_digest(name, content) == match.group(4)
    except ValueError:
        canonical_ok = False  # a JSON section that no longer parses
    return {"path": name, "bytes": int(match.group(2)), "sha256": match.group(3), "canonical_sha256": match.group(4),
            "content": content, "sha256_ok": exact is not None, "canonical_ok": canonical_ok,
            "ok": exact is not None or canonical_ok}


def parse(text):
    """(header, sections) of an unsplit bundle, tolerating surrounding text, CRLF and lost leading or trailing spaces.
    Every section carries its verification result."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    start = next((index for index, line in enumerate(lines) if line.strip() == MAGIC), None)
    if start is None:
        raise BundleError("bundle header line not found")
    header, index = {}, start + 1
    while index < len(lines) and not BEGIN.fullmatch(lines[index].strip()):
        key, colon, value = lines[index].strip().partition(":")
        if colon and key.strip() and key.strip() not in header:
            header[key.strip()] = value.strip()
        index += 1
    if "sections" in header:
        try:
            header["sections"] = json.loads(header["sections"])
        except ValueError:
            pass  # left as text; a damaged header line is reported, not fatal
    sections = []
    while index < len(lines):
        match = BEGIN.fullmatch(lines[index].strip())
        index += 1
        if not match:
            continue
        name = check_name(match.group(1))
        body = []
        while index < len(lines) and not END.fullmatch(lines[index].strip()):
            if BEGIN.fullmatch(lines[index].strip()):
                raise BundleError(f"{name}: END marker missing before the next section")
            body.append(lines[index])
            index += 1
        if index >= len(lines):
            raise BundleError(f"{name}: END marker missing (truncated bundle?)")
        if END.fullmatch(lines[index].strip()).group(1) != name:
            raise BundleError(f"{name}: END marker names another section")
        index += 1
        if any(item["path"] == name for item in sections):
            raise BundleError(f"{name}: section appears twice")
        sections.append(_read_section(name, match, body))
    return header, sections
