"""Read-only readers for the asset inventory (asset_inventory.py): Parquet footers (row count and columns without
pyarrow), FAISS, .npy and safetensors headers, line counts, shell variables and Hydra overrides of launch scripts,
secret redaction of command lines, /proc/<pid>/stat, /proc/mounts and nvidia-smi output. Standard library only.

Guide: docs/factory/asset_inventory.md
"""

import ast
import json
import re
import struct
from pathlib import Path

# ----------------------------------------------------------------------------- Thrift compact protocol

BOOL_TRUE, BOOL_FALSE, BYTE, I16, I32, I64, DOUBLE, BINARY, LIST, SET, MAP, STRUCT = range(1, 13)
KINDS = {"bool": BOOL_TRUE, "byte": BYTE, "i16": I16, "i32": I32, "i64": I64, "double": DOUBLE, "binary": BINARY,
         "list": LIST, "set": SET, "map": MAP, "struct": STRUCT}
MAX_DEPTH = 64


class FormatError(ValueError):
    """A file or text does not have the expected structure."""


class Compact:
    """Generic decoder of the Thrift compact protocol, enough for any Parquet FileMetaData. Structs come back as
    {field id: value}, binaries as bytes, maps as lists of pairs."""

    def __init__(self, data):
        self.data, self.position, self.depth = bytes(data), 0, 0

    def byte(self):
        if self.position >= len(self.data):
            raise FormatError("truncated thrift data")
        value = self.data[self.position]
        self.position += 1
        return value

    def varint(self):
        result = shift = 0
        while True:
            byte = self.byte()
            result |= (byte & 0x7F) << shift
            if not byte & 0x80:
                return result
            shift += 7
            if shift > 70:
                raise FormatError("varint too long")

    def zigzag(self):
        value = self.varint()
        return (value >> 1) ^ -(value & 1)

    def take(self, size):
        if size < 0 or self.position + size > len(self.data):
            raise FormatError("truncated thrift data")
        value = self.data[self.position:self.position + size]
        self.position += size
        return value

    def count(self, size):
        if size > len(self.data) - self.position:  # every element takes at least one byte
            raise FormatError("collection larger than the remaining data")
        return size

    def enter(self):
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise FormatError("thrift values nested too deeply")

    def value(self, kind):
        if kind in (BOOL_TRUE, BOOL_FALSE):  # a collection element: one byte
            return self.byte() == BOOL_TRUE
        if kind == BYTE:
            raw = self.byte()
            return raw - 256 if raw > 127 else raw
        if kind in (I16, I32, I64):
            return self.zigzag()
        if kind == DOUBLE:
            return struct.unpack("<d", self.take(8))[0]
        if kind == BINARY:
            return self.take(self.varint())
        if kind not in (LIST, SET, MAP, STRUCT):
            raise FormatError(f"unknown thrift type {kind}")
        self.enter()
        if kind == STRUCT:
            found = self.struct_fields()
        elif kind == MAP:
            size = self.count(self.varint())
            types = self.byte() if size else 0
            found = [(self.value(types >> 4), self.value(types & 0x0F)) for _ in range(size)]
        else:
            header = self.byte()
            size = header >> 4
            if size == 15:
                size = self.varint()
            found = [self.value(header & 0x0F) for _ in range(self.count(size))]
        self.depth -= 1
        return found

    def struct_fields(self):
        fields, last = {}, 0
        while True:
            header = self.byte()
            if header == 0:
                return fields
            kind, delta = header & 0x0F, header >> 4
            last = last + delta if delta else self.zigzag()
            fields[last] = (kind == BOOL_TRUE) if kind in (BOOL_TRUE, BOOL_FALSE) else self.value(kind)

    def struct(self):
        return self.value(STRUCT)


def _varint(value):
    out = bytearray()
    while True:
        low, value = value & 0x7F, value >> 7
        out.append(low | 0x80 if value else low)
        if not value:
            return bytes(out)


def _zigzag(value):
    return _varint(2 * value if value >= 0 else -2 * value - 1)


def compact(kind, payload):
    """Encoder for the selftest and the tests. Values are (kind, payload): ("i64", 5), ("binary", b"x"),
    ("list", (element kind, [payloads])), ("map", (key kind, value kind, [(key, value)])),
    ("struct", {field id: (kind, payload)}); a bool is ("bool", True)."""
    if kind == "bool":
        return bytes([BOOL_TRUE if payload else BOOL_FALSE])
    if kind == "byte":
        return bytes([payload & 0xFF])
    if kind in ("i16", "i32", "i64"):
        return _zigzag(payload)
    if kind == "double":
        return struct.pack("<d", payload)
    if kind == "binary":
        return _varint(len(payload)) + bytes(payload)
    if kind in ("list", "set"):
        element, items = payload
        head = bytes([len(items) << 4 | KINDS[element]]) if len(items) < 15 else \
            bytes([0xF0 | KINDS[element]]) + _varint(len(items))
        return head + b"".join(compact(element, item) for item in items)
    if kind == "map":
        key_kind, value_kind, items = payload
        if not items:
            return b"\x00"
        return _varint(len(items)) + bytes([KINDS[key_kind] << 4 | KINDS[value_kind]]) + b"".join(
            compact(key_kind, key) + compact(value_kind, value) for key, value in items)
    if kind == "struct":
        out, last = bytearray(), 0
        for field in sorted(payload):
            field_kind, value = payload[field]
            type_id = (BOOL_TRUE if value else BOOL_FALSE) if field_kind == "bool" else KINDS[field_kind]
            if 0 < field - last <= 15:
                out.append((field - last) << 4 | type_id)
            else:
                out.append(type_id)
                out += _zigzag(field)
            if field_kind != "bool":
                out += compact(field_kind, value)
            last = field
        out.append(0)
        return bytes(out)
    raise ValueError(f"unknown kind {kind}")


# ----------------------------------------------------------------------------- Parquet

PARQUET_MAGIC = b"PAR1"
MAX_FOOTER = 64 << 20


def top_level_columns(schema):
    """Names of the root's children in a flattened (pre-order) Parquet schema."""

    def children(element):
        value = element.get(5) if isinstance(element, dict) else None
        return value if isinstance(value, int) and value > 0 else 0

    names, index = [], 1
    for _ in range(children(schema[0]) if schema else 0):
        if index >= len(schema):
            break
        name = schema[index].get(4) if isinstance(schema[index], dict) else None
        names.append(name.decode("utf-8", "replace") if isinstance(name, bytes) else None)
        pending = 1  # skip the subtree of this column
        while pending and index < len(schema):
            pending += children(schema[index]) - 1
            index += 1
    return names


def parquet_footer(path):
    """{"rows", "columns" (top level), "row_groups", "rows_in_groups", "created_by"} read from the footer of a Parquet
    file, without its data pages."""
    with open(path, "rb") as stream:
        size = stream.seek(0, 2)
        if size < 12:
            raise FormatError("too small for a Parquet file")
        stream.seek(0)
        head = stream.read(4)
        stream.seek(size - 8)
        tail = stream.read(8)
        if head != PARQUET_MAGIC or tail[4:] != PARQUET_MAGIC:
            raise FormatError("no Parquet magic (an encrypted footer ends with PARE)")
        length = int.from_bytes(tail[:4], "little")
        if not 0 < length <= min(size - 12, MAX_FOOTER):
            raise FormatError("implausible Parquet footer length")
        stream.seek(size - 8 - length)
        meta = Compact(stream.read(length)).struct()
    rows, schema, groups = meta.get(3), meta.get(2), meta.get(4) or []
    if not isinstance(rows, int) or not isinstance(schema, list):
        raise FormatError("FileMetaData without num_rows or schema")
    created = meta.get(6)
    return {"rows": rows, "columns": top_level_columns(schema), "row_groups": len(groups),
            "rows_in_groups": sum(group.get(3, 0) for group in groups if isinstance(group, dict)),
            "created_by": created.decode("utf-8", "replace")[:120] if isinstance(created, bytes) else None}


def parquet_bytes(rows, columns, created_by=b"work3 asset selftest"):
    """A file with a valid Parquet footer and no data pages (selftest and tests only)."""
    schema = [{4: ("binary", b"schema"), 5: ("i32", len(columns))}] + [
        {1: ("i32", 6), 3: ("i32", 1), 4: ("binary", name.encode())} for name in columns]
    meta = compact("struct", {1: ("i32", 1), 2: ("list", ("struct", schema)), 3: ("i64", rows),
                              4: ("list", ("struct", [{1: ("list", ("struct", [])), 2: ("i64", 0), 3: ("i64", rows)}])),
                              6: ("binary", created_by)})
    return PARQUET_MAGIC + b"\x00" * 8 + meta + len(meta).to_bytes(4, "little") + PARQUET_MAGIC


# ----------------------------------------------------------------------------- other headers

FAISS_METRICS = {0: "inner_product", 1: "l2"}


def faiss_header(path):
    """{"fourcc", "d", "ntotal", "metric"} from the index header FAISS writes after the four-character code (d and
    ntotal are None when they are implausible, i.e. the file is not a FAISS index of a known layout)."""
    with open(path, "rb") as stream:
        head = stream.read(37)
    if len(head) < 37 or not all(32 < byte < 127 for byte in head[:4]):
        raise FormatError("not a FAISS index header")
    d, ntotal = struct.unpack_from("<iq", head, 4)
    metric = struct.unpack_from("<i", head, 33)[0]
    plausible = 0 < d <= 1 << 16 and 0 <= ntotal < 1 << 40
    return {"fourcc": head[:4].decode("ascii"), "d": d if plausible else None,
            "ntotal": ntotal if plausible else None, "metric": FAISS_METRICS.get(metric, metric) if plausible else None}


def faiss_header_bytes(d, ntotal, inner_product=True):
    """The first 37 bytes FAISS writes for a flat index (selftest and tests only)."""
    return (b"IxFI" if inner_product else b"IxF2") + struct.pack("<iqqq?i", d, ntotal, 1 << 20, 1 << 20, True,
                                                                 0 if inner_product else 1)


def npy_shape(path):
    """The shape of a .npy file, from its header only."""
    with open(path, "rb") as stream:
        magic = stream.read(8)
        if magic[:6] != b"\x93NUMPY" or magic[6] not in (1, 2, 3):
            raise FormatError("not a supported .npy file")
        length = int.from_bytes(stream.read(2 if magic[6] == 1 else 4), "little")
        header = stream.read(length).decode("latin1" if magic[6] < 3 else "utf-8")
    return tuple(ast.literal_eval(header)["shape"])


def safetensors_summary(path, max_header=100 << 20):
    """{"tensors", "params", "dtypes"} from the JSON header of a safetensors file."""
    with open(path, "rb") as stream:
        raw = stream.read(8)
        if len(raw) < 8:
            raise FormatError("too small for safetensors")
        length = int.from_bytes(raw, "little")
        if not 0 < length <= max_header:
            raise FormatError("implausible safetensors header length")
        header = json.loads(stream.read(length).decode("utf-8"))
    params, dtypes, tensors = 0, {}, 0
    for name, value in header.items():
        if name == "__metadata__" or not isinstance(value, dict):
            continue
        count = 1
        for size in value.get("shape") or []:
            count *= int(size)
        params, tensors = params + count, tensors + 1
        dtypes[str(value.get("dtype"))] = dtypes.get(str(value.get("dtype")), 0) + 1
    return {"tensors": tensors, "params": params, "dtypes": dtypes}


def safetensors_bytes(tensors):
    """A safetensors file whose tensors {name: (dtype, shape)} hold zero bytes (selftest and tests only)."""
    sizes = {"F32": 4, "BF16": 2, "F16": 2}
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        count = 1
        for size in shape:
            count *= size
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + count * sizes[dtype]]}
        offset += count * sizes[dtype]
    text = json.dumps(header).encode()
    return len(text).to_bytes(8, "little") + text + b"\x00" * offset


def count_lines(path, max_bytes):
    """Number of lines (a last line without a newline counts), or None when the file is larger than max_bytes."""
    size = Path(path).stat().st_size
    if size > max_bytes:
        return None
    lines, last = 0, b"\n"
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            lines += block.count(b"\n")
            last = block[-1:]
    return lines + (1 if size and last != b"\n" else 0)


# ----------------------------------------------------------------------------- launch scripts

ASSIGNMENT = re.compile(r"^\s*(?:export\s+|local\s+|readonly\s+|declare\s+(?:-\w+\s+)*)?([A-Za-z_]\w*)=(.*)$")
REFERENCE = re.compile(r"\$\{([A-Za-z_]\w*)(?::?[-=]([^}]*))?\}|\$([A-Za-z_]\w*)")
OVERRIDE = re.compile(r"(?:(?<=[\s\"'])|^)([+~]{0,2}[A-Za-z_]\w*(?:\.\w+)+)="
                      r"(\"[^\"]*\"|'[^']*'|\[[^\]]*\]|[^\s\\;|&\"']+)", re.M)
PATH_SUFFIXES = (".parquet", ".jsonl", ".json", ".index", ".safetensors", ".npy", ".tsv", ".bin", ".pt")


def shell_word(text):
    """The value of an assignment's right-hand side: unquoted, up to the first unquoted blank or semicolon."""
    text = text.strip()
    if text[:1] in ("'", '"'):
        end = text.find(text[0], 1)
        return text[1:end] if end > 0 else text[1:]
    return re.split(r"[\s;]", text, maxsplit=1)[0]


def shell_variables(text):
    """{name: value} of the plain assignments in a shell script (the last assignment wins)."""
    found = {}
    for line in text.splitlines():
        match = ASSIGNMENT.match(line)
        if match:
            found[match.group(1)] = shell_word(match.group(2))
    return found


def expand(text, variables):
    """(text with $NAME, ${NAME} and ${NAME:-default} replaced from `variables`, sorted names left unresolved).
    Values holding a command substitution are never substituted."""

    def replace(match):
        name = match.group(1) or match.group(3)
        value = variables.get(name)
        if value is not None and "$(" not in value and "`" not in value:
            return value
        return match.group(2) if match.group(2) is not None else match.group(0)

    for _ in range(8):
        new = REFERENCE.sub(replace, text)
        if new == text:
            break
        text = new
    unresolved = sorted({match.group(1) or match.group(3) for match in REFERENCE.finditer(text)})
    if "$(" in text or "`" in text:
        unresolved.append("$(...)")
    return text, unresolved


def overrides(text):
    """[(key, value)] of the Hydra-style dotted overrides (data.train_files=..., +trainer.x=...) in a script or
    command line, in order, with line continuations joined and quotes removed."""
    text = text.replace("\\\r\n", " ").replace("\\\n", " ")
    found = []
    for match in OVERRIDE.finditer(text):
        value = match.group(2)
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        found.append((match.group(1), value))
    return found


def path_values(value):
    """The path-like parts of an override value ("[a,b]" lists included)."""
    value = value.strip()
    parts = [part.strip().strip("\"'") for part in value[1:-1].split(",")] if value.startswith("[") else [value]
    return [part for part in parts if part and "://" not in part and (
        part.startswith(("/", "./", "../", "~/")) or ("/" in part and part.endswith(PATH_SUFFIXES)))]


# ----------------------------------------------------------------------------- redaction

SECRET_KEY = re.compile(r"(?i)(token|secret|passw|api[_-]?key|access[_-]?key|credential|auth)")
SECRET_VALUE = re.compile(r"(hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|"
                          r"github_pat_[A-Za-z0-9_]{20,}|xox[abpr]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|"
                          r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})")
URL_CREDENTIALS = re.compile(r"(?<=://)[^/@\s]+@")
REDACTED = "<redacted>"


def redact(text):
    return URL_CREDENTIALS.sub(REDACTED + "@", SECRET_VALUE.sub(REDACTED, text))


def redact_args(args):
    """Command-line arguments with secrets replaced: values of key=value pairs and of options whose name looks like a
    secret, known token shapes anywhere, and credentials inside URLs."""
    out, hide_next = [], False
    for arg in args:
        if hide_next:
            out.append(REDACTED)
            hide_next = False
            continue
        key, equals, _ = arg.partition("=")
        if equals and SECRET_KEY.search(key):
            out.append(key + "=" + REDACTED)
        elif arg.startswith("-") and SECRET_KEY.search(arg):
            out.append(arg)
            hide_next = True
        else:
            out.append(redact(arg))
    return out


# ----------------------------------------------------------------------------- /proc and nvidia-smi

PSEUDO_FS = {"proc", "sysfs", "cgroup", "cgroup2", "devpts", "mqueue", "debugfs", "tracefs", "securityfs", "pstore",
             "bpf", "configfs", "fusectl", "hugetlbfs", "autofs", "binfmt_misc", "nsfs", "rpc_pipefs", "devtmpfs",
             "efivarfs", "selinuxfs", "ramfs"}


def _octal(text):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), text)


def parse_mounts(text):
    """[{"device", "mount", "fstype"}] of /proc/mounts, pseudo filesystems left out."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2] not in PSEUDO_FS:
            rows.append({"device": _octal(parts[0]), "mount": _octal(parts[1]), "fstype": parts[2]})
    return rows


def parse_stat(text):
    """{"comm", "state", "ppid", "start_ticks"} of /proc/<pid>/stat; the command name may hold spaces and
    parentheses."""
    left, right = text.find("("), text.rfind(")")
    if left < 0 or right < left:
        raise FormatError("not a /proc/<pid>/stat line")
    fields = text[right + 2:].split()
    if len(fields) < 20:
        raise FormatError("short /proc/<pid>/stat line")
    return {"comm": text[left + 1:right], "state": fields[0], "ppid": int(fields[1]), "start_ticks": int(fields[19])}


def number(text):
    """An nvidia-smi field as int or float, None for "[N/A]" and the like."""
    text = text.strip()
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return None


def csv_rows(text, fields, name_index=1):
    """Rows of `nvidia-smi --format=csv,noheader,nounits` as dicts; extra commas are kept inside the name field."""
    rows = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < len(fields) or not parts[0]:
            continue
        extra = len(parts) - len(fields)
        if extra:
            parts = parts[:name_index] + [", ".join(parts[name_index:name_index + extra + 1])] + \
                parts[name_index + extra + 1:]
        rows.append(dict(zip(fields, parts)))
    return rows


def smi_versions(text):
    """(driver version, CUDA version) from the nvidia-smi banner."""
    driver = re.search(r"Driver Version:\s*([0-9.]+)", text)
    cuda = re.search(r"CUDA Version:\s*([0-9.]+)", text)
    return (driver.group(1) if driver else None), (cuda.group(1) if cuda else None)
