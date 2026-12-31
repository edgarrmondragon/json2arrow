# json2arrow

Decode the array at a path inside a JSON document straight into Arrow record batches, with
no DOM, no `Vec<Row>` and no Python objects in between.

Not related to the [`json2arrow` crate](https://crates.io/crates/json2arrow) from
[arrow-tools](https://github.com/domoritz/arrow-tools), which converts JSON files to Arrow.

```python
import httpx2
import json2arrow as j2a

schema = j2a.schema([
    j2a.field("id", j2a.uint32()),
    j2a.field("title", j2a.string()),
    j2a.field("price", j2a.float64()),
    j2a.field("tags", j2a.list_(j2a.string())),
    j2a.field(
        "meta",
        j2a.struct([
            j2a.field("createdAt", j2a.timestamp("ms", "UTC")),
        ]),
    ),
])
response = httpx2.get("https://dummyjson.com/products?limit=0")
reader = j2a.decode(response.content, "$.products[*]", schema)
# or, while downloading: j2a.decode_chunks(response.iter_bytes(), ...)
adbc_cursor.adbc_ingest("products", reader)  # anything that takes __arrow_c_stream__
```

## How it works

1. **Scanner** (`rust/core/lib.rs`): walks the document byte by byte only until it reaches the
   target array, matching the keys of the objects on the path and skipping their siblings.
1. **Bracket matcher** (`rust/core/structural.rs`): finds the array's closing `]` 64 bytes at a
   time, using simdjson's stage-1 technique (NEON bitmasks, escape handling, prefix XOR for
   string state). It runs at about 11 GB/s on Apple Silicon, so this extra pass over the
   array takes about 3% of json2arrow's decode time there.
1. **arrow-json `Decoder`** with `with_flatten(true)` gets the array's bytes unchanged and
   decodes each element as a row into builders for the target schema. It parses ISO date
   strings into `date32` and checks ranges (`-1` into `uint32` is an error).
1. Input can be pushed in chunks of any size. Output is a lazy `RecordBatchReader`, which
   holds at most one batch.

See [docs/architecture.md](docs/architecture.md) for diagrams.

## Python

`decode(data, path, schema, *, batch_size=8192)` and
`decode_chunks(chunks, path, schema, ...)` (`rust/python/`, built with pyo3 and pyo3-arrow) need
Python 3.11 or later. The wheel uses the stable ABI (`abi3`), so one wheel per platform
covers every later version. Free-threaded builds (3.14t) can't load abi3 wheels.

- **Input:** `bytes` or any buffer of single bytes, for `data` and for each chunk. `bytes`
  and read-only C-contiguous buffers (a memoryview of `bytes`, an `mmap` opened with
  `ACCESS_READ`) are read in place and must not change until decoding ends. Other buffers
  (`bytearray`, writable `mmap`, strided memoryviews) are copied.
- **Path:** names the array, as a JSON Pointer ([RFC 6901]: `/data`, `/a~1b` for the key
  `a/b`, `""` for the root) or as a JSONPath subset (`$`, `.key` segments, an optional
  `[*]`: `$.data[*]`, `$[*]`), which a Singer SDK `records_jsonpath` usually is. Either
  form only steps through object keys.
- **Schema:** a `json2arrow.Schema`, or any object with `__arrow_c_schema__`, such as a
  nanoarrow struct type or a pyarrow schema.
  `schema([field(name, type, nullable=True, metadata=None), ...])` takes types from `DataType`:
  `bool`, `int8` to `int64`, `uint8` to `uint64`, `float16` to `float64`, `string`, `date32`,
  `decimal128(precision, scale)`, `timestamp(unit, timezone=None)`, `list_(item)` and
  `struct(fields)`. For any other type, pass a nanoarrow or pyarrow one to `field`.
- **Output:** a `json2arrow.RecordBatchReader`, with `__arrow_c_stream__` and `__arrow_c_schema__`,
  readable by nanoarrow, pyarrow, DuckDB and ADBC ingest. Batches are decoded as the consumer reads
  them, without the GIL. Document errors are raised by the consumer; an invalid path or
  schema raises `ValueError` from the call. It can be consumed once, and doesn't cast: a
  schema requested by the consumer is ignored.
- **Types:** hand-written stubs (`src/json2arrow/_native.pyi`, `py.typed`), checked against
  the compiled module by mypy's `stubtest`.

## Results (Apple Silicon, release build)

Real pypistats responses (25–170 KiB) and a synthetic 1M-row response (55 MiB, built by
`data/make_large.py`). Every method's output is checked against the others before timing.

**Python** (`bench/bench.py`): personal-dwh's batch from the response bytes

| method | 25 KiB | 170 KiB | 55 MiB | peak RSS, 55 MiB |
|---|---|---|---|---|
| `json.loads` + nanoarrow `build_batch` (basic-nanoarrow branch) | 0.22 ms | 1.66 ms | 699 ms | 477 MiB |
| `meteorjson.loads` + `build_batch` | 0.15 ms | 1.20 ms | 540 ms | 487 MiB |
| `json.loads` + pyarrow `from_pylist` (main) | 0.18 ms | 1.29 ms | 585 ms | 471 MiB |
| `json.loads` alone, for reference | 0.11 ms | 0.96 ms | 428 ms | 387 MiB |
| **`json2arrow.decode`** | **0.06 ms** | **0.49 ms** | **154 ms** | **2 MiB** |
| **`json2arrow.decode_chunks`** (64 KiB chunks) | 0.06 ms | 0.49 ms | 157 ms | **4 MiB** |

json2arrow takes 0.22–0.3× the time of `json.loads` + `build_batch` and less than
`json.loads` alone. On the 55 MiB response its peak RSS is under 1% of theirs.

**Python, nested data** (`bench/dummyjson.py`): every resource of
[dummyjson](https://dummyjson.com/docs) (`data/dummyjson/`, fetched with `?limit=0`), with
a schema inferred from the whole response: nested structs (`users` has three levels), lists
of structs (`carts`, `products`), floats, booleans

| resource | rows | size | `json.loads` | `json.loads` + pyarrow `from_pylist` | json2arrow |
|---|---|---|---|---|---|
| carts | 208 | 205 KiB | 0.95 ms | 1.22 ms | 0.58 ms |
| comments | 340 | 47 KiB | 0.33 ms | 0.44 ms | 0.15 ms |
| posts | 251 | 106 KiB | 0.42 ms | 0.54 ms | 0.17 ms |
| products | 194 | 299 KiB | 1.32 ms | 1.74 ms | 0.64 ms |
| quotes | 1454 | 184 KiB | 0.74 ms | 0.93 ms | 0.29 ms |
| recipes | 50 | 44 KiB | 0.16 ms | 0.28 ms | 0.12 ms |
| todos | 254 | 19 KiB | 0.09 ms | 0.14 ms | 0.07 ms |
| users | 208 | 282 KiB | 1.24 ms | 1.84 ms | 0.80 ms |

`tests/test_dummyjson.py` checks every decoded value against `json.loads`, and ISO
timestamps (`2024-05-23T08:56:21.618Z`) decoded to `timestamp[ms, UTC]`.

**Rust** (`cargo bench --bench pypistats`): the ADBC driver's batch (dictionary columns)

| method | 170 KiB | 55 MiB | peak heap, 55 MiB |
|---|---|---|---|
| serde → `Vec<ApiRow>` → builders (adbc-driver-pypistats) | 416 µs | 148 ms | 78 MiB |
| serde `DeserializeSeed` straight into builders | 444 µs | 149 ms | 10 MiB |
| arrow-json "envelope" (`{data: list<struct>}`, one row) | 447 µs | 174 ms | 241 MiB |
| json2arrow | 497 µs | 167 ms | 24 MiB |
| json2arrow streaming, batches dropped after use | 466 µs | 154 ms | 16 MiB |

arrow-json and serde_json decode at about the same speed (~380 MB/s), and arrow-json
produces the dictionary column itself. On the 55 MiB response, joining the batches and
adding the package column take a small share of json2arrow's time. The serde methods use a schema
fixed at compile time; json2arrow takes the schema and path at runtime.

## Trade-offs

1. **Brackets are counted, not matched by type.** The scanner keeps one nesting counter
   instead of a stack, so its state stays the same size at any depth, and a 64-byte block
   that can't contain the array's end only needs two popcounts. The cost is that it can't
   tell `]` from `}`. Inside the target array, arrow-json still rejects mismatched brackets.
   The values skipped before it aren't validated at all, so `{"x": [1}, "data": [...]}` and
   `{"x": nope, "data": [...]}` both decode without an error.
1. **Validation is partial.** Bytes after the array aren't checked, and between the array's
   elements arrow-json skips commas without requiring them (`[{…} {…}]` and `[{…},,{…}]`
   decode as two rows). Each element itself is fully parsed.
1. **The array is read twice,** once to find its end and once to decode it. That lets
   arrow-json do the decoding unmodified. Finding the end takes about 3% of json2arrow's
   decode time on Apple Silicon; other platforms haven't been measured.
1. **Fractions are truncated in integer columns.** arrow-json decodes `1.5` into any integer
   type as `1`, without an error. The range check comes after truncation, so `-0.5` into
   `uint32` is `0`, while `-1.5` is an error. Integers written with a decimal point or
   exponent go through `f64`, so they can lose precision above 2^53. Use `float64` or
   `decimal128` with a large enough scale if a field may have fractions.
1. **A schema is required.** There's no inference. It's a bit annoying to supply the schema,
   but it saves a lot of complexity for now.
1. **`batch_size` counts rows.** It defaults to 8192, and arrow-json reserves memory for a
   full batch up front. Measured in Python:
   - speed is flat from 1Ki to 64Ki rows
   - on the 1M-row response peak RSS is 1–2 MiB at 8Ki rows or fewer and 14 MiB at 64Ki
   - 64Ki adds ~20 µs to a 25 KiB response
1. **Only simple paths are supported:** they can't index into arrays, filter or descend
   recursively. Keys are compared as raw bytes, so a key written with escapes in the document
   (`"\u0064ata"`) won't match.

## Limitations

- **Dictionary keys must be integers wide enough for the data:** decoding fails if a
  batch has more distinct values than the key type can index (128 for `int8`). Each batch
  gets its own dictionary.
- **The SIMD classifier is NEON-only.** Other platforms use a portable loop that hasn't
  been benchmarked.

## Development

```sh
cargo test                                   # Rust unit tests
cargo bench --bench pypistats                # Rust benchmark
cargo bench --bench codspeed                 # Rust benchmarks tracked by CodSpeed in CI
uv venv .venv && uv pip install --python .venv/bin/python . nanoarrow pyarrow pytest mypy meteorjson
.venv/bin/pytest && .venv/bin/mypy           # Python tests, strict typing
.venv/bin/python -m mypy.stubtest json2arrow # stubs vs. the compiled module
.venv/bin/python bench/bench.py              # Python benchmark (pypistats)
.venv/bin/python bench/dummyjson.py          # Python benchmark (dummyjson), plus one live request
uvx maturin build --release -o dist          # one cp311-abi3 wheel per platform
uvx abi3audit --strict dist/*.whl
```

`pyproject.toml` and the Python tests are at the root; `rust/core/` holds the core
crate (its manifest is the root `Cargo.toml`), `rust/python/` the binding crate, and `src/`
the `json2arrow` package. Don't run `python -m` from inside `src/`: the source package would
shadow the installed one, which has the compiled module.

## Releasing

`.github/workflows/wheels.yml` builds an abi3 wheel per platform (Linux x86_64/aarch64,
macOS arm64/x86_64, Windows x64) and the sdist on every push and pull request, and tests
each wheel on Python 3.11 and 3.14 (except Linux aarch64, which is cross-compiled). A `v*`
tag also publishes them to PyPI through trusted publishing.

1. Set the version under `[workspace.package]` in the root `Cargo.toml`, in Cargo's form:
   `0.0.1-alpha.1` becomes `0.0.1a1` on PyPI. Both crates inherit it, and `pyproject.toml`
   takes it from there (`dynamic = ["version"]`).
1. Commit, then tag with the PyPI form and push the tag: `git tag v0.0.1a1 && git push origin v0.0.1a1`. The publish job fails if the tag doesn't match the built version.

[rfc 6901]: https://www.rfc-editor.org/rfc/rfc6901
