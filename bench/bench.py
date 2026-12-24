"""Compare ways of turning a pypistats response into Arrow, in Python.

Each method produces the personal-dwh batch (category, date, downloads, system_package)
and is checked against the others. Time is the median of repeated runs in this process;
peak memory is measured in a fresh process per method, as the growth of max RSS while
converting (the response bytes are already loaded).

    python bench.py [FILE...]
"""

import datetime as dt
import io
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

import meteorjson
import nanoarrow as na
import pyarrow as pa
import pyarrow.json as pj

import json2arrow

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
PACKAGE = "requests"

# --- personal-dwh, basic-nanoarrow branch (src/personal_dwh/_pypistats.py) -------------

_EPOCH = dt.date(1970, 1, 1)
PYPISTATS_FIELDS = {
    "category": na.string(),
    "date": na.date32(nullable=False),
    "downloads": na.uint32(nullable=False),
    "system_package": na.string(nullable=False),
}
PYPISTATS_SCHEMA = na.struct(PYPISTATS_FIELDS)


def _days_since_epoch(value: str | None) -> int | None:
    if value is None:
        return None
    return (dt.date.fromisoformat(value) - _EPOCH).days


def build_batch(rows: list, package):
    columns = {
        "category": [row.get("category") for row in rows],
        "date": [_days_since_epoch(row["date"]) for row in rows],
        "downloads": [row["downloads"] for row in rows],
        "system_package": [package] * len(rows),
    }
    children = [
        na.c_array(columns[name], type_) for name, type_ in PYPISTATS_FIELDS.items()
    ]
    return na.c_array_from_buffers(
        PYPISTATS_SCHEMA,
        len(rows),
        buffers=[None],
        children=children,
    )


# --- personal-dwh, main branch (pyarrow) ------------------------------------------------

PYPISTATS_RAW_SCHEMA = pa.schema([
    pa.field("category", pa.string()),
    pa.field("date", pa.string()),
    pa.field("downloads", pa.int64()),
])
PA_SCHEMA = pa.schema([
    pa.field("category", pa.string()),
    pa.field("date", pa.date32(), nullable=False),
    pa.field("downloads", pa.uint32(), nullable=False),
])


def pyarrow_from_pylist(body: str | bytes):
    batch = pa.RecordBatch.from_pylist(
        json.loads(body)["data"],
        schema=PYPISTATS_RAW_SCHEMA,
    )
    batch = batch.cast(PA_SCHEMA)
    return batch.append_column(
        pa.field("system_package", pa.string(), nullable=False),
        pa.repeat(pa.scalar(PACKAGE, pa.string()), batch.num_rows),
    )


# --- pyarrow.json: the document as a one-row table, then flattened ----------------------

# read_json can't parse ISO strings into date32, so "date" is read as a string and cast.
ENVELOPE_FIELDS = [
    pa.field("category", pa.string()),
    pa.field("date", pa.string()),
    pa.field("downloads", pa.uint32()),
]
ENVELOPE_SCHEMA = pa.schema([pa.field("data", pa.list_(pa.struct(ENVELOPE_FIELDS)))])


def pyarrow_envelope(body: bytes):
    envelope = pj.read_json(
        io.BytesIO(body),
        # A row can't span blocks, and here the whole document is one row
        read_options=pj.ReadOptions(block_size=len(body) + 1),
        parse_options=pj.ParseOptions(
            explicit_schema=ENVELOPE_SCHEMA,
            newlines_in_values=True,
            unexpected_field_behavior="ignore",
        ),
    )
    rows = envelope["data"].combine_chunks().flatten()
    table = pa.Table.from_struct_array(rows).cast(PA_SCHEMA)
    return table.append_column(
        pa.field("system_package", pa.string(), nullable=False),
        pa.repeat(pa.scalar(PACKAGE, pa.string()), table.num_rows),
    )


def envelope_supported(body: bytes) -> bool:
    """Whether this pyarrow can read the document (27.0.0 fails above about 1 MB)."""
    try:
        pyarrow_envelope(body)
    except pa.ArrowInvalid as e:
        if "CAPACITY" in str(e):
            return False
        raise
    return True


# --- json2arrow ---------------------------------------------------------------------------

API_SCHEMA = na.struct(
    {
        "category": na.string(),
        "date": na.date32(nullable=False),
        "downloads": na.uint32(nullable=False),
    },
)
CONSTANTS = [("system_package", PACKAGE)]


def consume(stream):
    """Pull every batch through the C stream interface, as DuckDB/ADBC ingest would."""
    rows = 0
    for array in na.c_array_stream(stream):
        rows += array.length
    return rows


def j2a(body):
    return json2arrow.decode(body, "$.data[*]", API_SCHEMA, constants=CONSTANTS)


def j2a_chunks(body):
    step = 64 * 1024
    chunks = (body[i : i + step] for i in range(0, len(body), step))
    return json2arrow.decode_chunks(
        chunks,
        "$.data[*]",
        API_SCHEMA,
        constants=CONSTANTS,
    )


ENVELOPE = "pyarrow read_json envelope"
METHODS = {
    "json.loads + nanoarrow build_batch": lambda b: (
        build_batch(json.loads(b)["data"], PACKAGE).length
    ),
    "meteorjson.loads + nanoarrow build_batch": lambda b: (
        build_batch(meteorjson.loads(b)["data"], PACKAGE).length
    ),
    "json.loads + pyarrow from_pylist": lambda b: pyarrow_from_pylist(b).num_rows,
    ENVELOPE: lambda b: pyarrow_envelope(b).num_rows,
    "json.loads only (for reference)": lambda b: len(json.loads(b)["data"]),
    "json2arrow.decode": lambda b: consume(j2a(b)),
    "json2arrow.decode_chunks (64 KiB)": lambda b: consume(j2a_chunks(b)),
}


def check(body, skip=()):
    expected = pa.table(
        pa.RecordBatchReader.from_stream(
            na.ArrayStream(build_batch(json.loads(body)["data"], PACKAGE)),
        ),
    )
    results = [
        ("pyarrow", pa.table(pyarrow_from_pylist(body))),
        ("json2arrow", pa.table(j2a(body))),
        ("json2arrow chunks", pa.table(j2a_chunks(body))),
    ]
    if ENVELOPE not in skip:
        results.append((ENVELOPE, pyarrow_envelope(body)))
    for name, got in results:
        # Compare values; nullability flags differ between producers.
        got = got.cast(expected.schema)
        assert got.equals(expected), name


def bench_time(fn, body, budget):
    fn(body)
    samples = []
    start = time.perf_counter()
    while time.perf_counter() - start < budget or len(samples) < 5:
        t = time.perf_counter()
        fn(body)
        samples.append(time.perf_counter() - t)
    return statistics.median(samples)


def peak_rss_child(path, method):
    """Run one conversion in a fresh process; return max-RSS growth in bytes."""
    code = f"""
import resource, sys
sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
import bench
body = open({path!r}, 'rb').read()
bench.METHODS[{method!r}](open(bench.os.path.join(bench.DATA, 'requests-overall.json'), 'rb').read())  # warm up
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
bench.METHODS[{method!r}](body)
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(after - before)
"""
    out = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    scale = 1 if sys.platform == "darwin" else 1024  # bytes on macOS, KiB on Linux
    return int(out.stdout) * scale


def human(n):
    return f"{n / 2**20:.1f} MiB" if n >= 2**20 else f"{n / 2**10:.0f} KiB"


def main():
    files = sys.argv[1:] or [
        os.path.join(DATA, f + ".json")
        for f in [
            "requests-overall",
            "requests-system",
            "requests-python_minor",
            "large-1m",
        ]
    ]
    for path in files:
        body = pathlib.Path(path).read_bytes()
        skip = set() if envelope_supported(body) else {ENVELOPE}
        check(body, skip)
        rows = len(meteorjson.loads(body)["data"])
        large = len(body) > 10 * 2**20
        print(f"\n{os.path.basename(path)}: {rows} rows, {human(len(body))}")
        print(
            f"  {'method':<38} {'time':>10} {'MB/s':>8} {'vs json+na':>11} {'peak RSS':>10}",
        )
        baseline = None
        for name, fn in METHODS.items():
            if name in skip:
                print(f"  {name:<38}   fails: too big for pyarrow {pa.__version__}")
                continue
            t = bench_time(fn, body, 3.0 if large else 1.0)
            baseline = baseline or t
            rss = human(peak_rss_child(path, name)) if large else ""
            print(
                f"  {name:<38} {t * 1e3:>8.2f}ms {len(body) / t / 1e6:>8.0f} "
                f"{baseline / t:>10.1f}x {rss:>10}",
            )


if __name__ == "__main__":
    main()
