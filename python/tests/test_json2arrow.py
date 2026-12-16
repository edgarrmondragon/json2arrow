from __future__ import annotations

import datetime as dt
import json
import mmap
import pathlib
from typing import TYPE_CHECKING, Any

import json2arrow
import nanoarrow as na
import pytest
from json2arrow import ArrowStreamExportable

if TYPE_CHECKING:
    from collections.abc import Iterator

DATA = pathlib.Path(__file__).parents[2] / "data"

SCHEMA = na.struct({"id": na.int64(), "name": na.string()})

DOC = b"""{
  "meta": {"data": "not this one", "s": "]}\\"["},
  "data": [
    {"id": 1, "name": "plain", "ignored": {"nested": [1, 2, {"x": "]"}]}},
    {"name": "missing id"},
    {"id": 3, "name": null},
    {"id": 4, "name": "esc\\"aped \\u00e9 \xc3\xa9 ]"}
  ],
  "next": null
}"""

DOC_ROWS = [
    {"id": 1, "name": "plain"},
    {"id": None, "name": "missing id"},
    {"id": 3, "name": None},
    {"id": 4, "name": 'esc"aped é é ]'},
]


def rows(reader: ArrowStreamExportable) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = na.ArrayStream(reader).read_all().to_pylist()
    return result


def batch_lengths(reader: ArrowStreamExportable) -> list[int]:
    return [batch.length for batch in na.c_array_stream(reader)]


def consume(reader: ArrowStreamExportable) -> None:
    for _ in na.c_array_stream(reader):
        pass


def test_decode() -> None:
    assert rows(json2arrow.decode(DOC, "$.data[*]", SCHEMA)) == DOC_ROWS


@pytest.mark.parametrize(
    "make",
    [
        bytearray,
        memoryview,
        lambda b: memoryview(bytearray(b)),
        lambda b: memoryview(b"  " + b)[2:],
    ],
    ids=["bytearray", "memoryview", "memoryview-of-bytearray", "sliced-memoryview"],
)
def test_buffers(make: Any) -> None:
    assert rows(json2arrow.decode(make(DOC), "$.data", SCHEMA)) == DOC_ROWS


def test_strided_buffer_is_copied() -> None:
    doubled = bytes(b for c in DOC for b in (c, 0x20))
    view = memoryview(doubled)[::2]
    assert not view.c_contiguous
    assert rows(json2arrow.decode(view, "$.data", SCHEMA)) == DOC_ROWS


def test_writable_buffer_is_copied() -> None:
    data = bytearray(DOC)
    reader = json2arrow.decode(data, "$.data", SCHEMA)
    data[:] = b'{"data": []}'  # allowed: no export is held, and decoding sees the copy
    assert rows(reader) == DOC_ROWS


def test_read_only_mmap_is_read_in_place(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "doc.json"
    path.write_bytes(DOC)
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        reader = json2arrow.decode(m, "$.data", SCHEMA)
        with pytest.raises(BufferError):
            m.close()  # the reader holds an export of the mapping: no copy was made
        assert rows(reader) == DOC_ROWS
        del reader


def test_writable_mmap_is_copied(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "doc.json"
    path.write_bytes(DOC)
    with path.open("r+b") as f:
        m = mmap.mmap(f.fileno(), 0)
        reader = json2arrow.decode(m, "$.data", SCHEMA)
        m.close()  # no export held
        assert rows(reader) == DOC_ROWS


def test_buffer_chunks() -> None:
    view = memoryview(DOC)
    chunks = [view[i : i + 10] for i in range(0, len(DOC), 10)]
    assert rows(json2arrow.decode_chunks(chunks, "$.data", SCHEMA)) == DOC_ROWS


@pytest.mark.parametrize(
    ("doc", "path"),
    [
        (b'{"data": [{"id": 1}]}', "$.data[*]"),
        (b'{"data": [{"id": 1}]}', "$.data"),
        (b'{"data": [{"id": 1}]}', "/data"),
        (b'{"a": {"skip": [{}], "b": {"rows": [{"id": 1}]}}}', "$.a.b.rows[*]"),
        (b'{"a": {"skip": [{}], "b": {"rows": [{"id": 1}]}}}', "/a/b/rows"),
        (b'{"a/b": [{"id": 1}]}', "/a~1b"),
        (b' [{"id": 1}] ', "$[*]"),
        (b' [{"id": 1}] ', ""),
        (b'{"": [{"id": 1}]}', "/"),
        (b'{"m~n": [{"id": 1}]}', "/m~0n"),
    ],
)
def test_paths(doc: bytes, path: str) -> None:
    assert rows(json2arrow.decode(doc, path, SCHEMA)) == [{"id": 1, "name": None}]


def test_types() -> None:
    schema = na.struct({
        "date": na.date32(),
        "count": na.uint32(),
        "ratio": na.float64(),
        "ok": na.bool_(),
        "tags": na.list_(na.string()),
        "owner": na.struct({"login": na.string()}),
    })
    doc = (
        b'{"data": [{"date": "2026-12-09", "count": 4294967295, "ratio": 0.5, "ok": true,'
        b' "tags": ["a", "b"], "owner": {"login": "me", "id": 7}}]}'
    )
    assert rows(json2arrow.decode(doc, "$.data", schema)) == [
        {
            "date": dt.date(2026, 12, 9),
            "count": 2**32 - 1,
            "ratio": 0.5,
            "ok": True,
            "tags": ["a", "b"],
            "owner": {"login": "me"},
        }
    ]


def test_constants() -> None:
    reader = json2arrow.decode(
        b'{"data": [{"id": 1}, {"id": 2}]}',
        "$.data",
        SCHEMA,
        constants=[("package", "requests"), ("source", "pypistats")],
    )
    stream = na.ArrayStream(reader)
    assert [f.name for f in stream.schema.fields] == ["id", "name", "package", "source"]
    assert [r["package"] for r in stream.read_all().to_pylist()] == ["requests"] * 2


THREE_ROWS = b'{"data": [{"id": 1}, {"id": 2}, {"id": 3}]}'


def constant_columns(
    constants: list[tuple[str, json2arrow.ConstantValue]],
) -> tuple[list[Any], list[dict[str, Any]]]:
    """The constant fields' schemas, and the rows, decoded in batches of 2 so the
    values are repeated across batches of different lengths."""
    reader = json2arrow.decode(
        THREE_ROWS,
        "$.data",
        SCHEMA,
        batch_size=2,
        constants=constants,
    )
    stream = na.ArrayStream(reader)
    fields = list(stream.schema.fields)[2:]
    return fields, stream.read_all().to_pylist()


UTC = dt.UTC


@pytest.mark.parametrize(
    ("value", "type_", "expected"),
    [
        pytest.param("requests", na.Type.STRING, "requests", id="string"),
        pytest.param(-7, na.Type.INT64, -7, id="int63"),
        pytest.param(0.5, na.Type.DOUBLE, 0.5, id="double"),
        pytest.param(
            True,
            na.Type.BOOL,
            True,  # a bool, not the int it subclasses
            id="bool",
        ),
        pytest.param(b"\x00\xff", na.Type.BINARY, b"\x00\xff", id="binary"),
        pytest.param(
            dt.date(2026, 12, 9),
            na.Type.DATE32,
            dt.date(2026, 12, 9),
            id="date",
        ),
        pytest.param(
            dt.date(1969, 12, 31),
            na.Type.DATE32,
            dt.date(1969, 12, 31),
            id="date-pre-epoch",
        ),
        pytest.param(
            dt.datetime(2026, 12, 9, 20, 15, 1, 123456),
            na.Type.TIMESTAMP,
            dt.datetime(2026, 12, 9, 20, 15, 1, 123456),
            id="timestamp",
        ),
        pytest.param(
            # An aware datetime is stored as its UTC instant
            dt.datetime(2026, 12, 9, 15, 0, tzinfo=dt.timezone(dt.timedelta(hours=-6))),
            na.Type.TIMESTAMP,
            dt.datetime(2026, 12, 9, 21, 0, tzinfo=UTC),
            id="timestamp-tz",
        ),
    ],
)
def test_scalar_constants(
    value: json2arrow.ConstantValue,
    type_: Any,
    expected: object,
) -> None:
    [field], rows = constant_columns([("c", value)])
    assert (field.name, field.type, field.nullable) == ("c", type_, False)
    assert [r["c"] for r in rows] == [expected] * 3


def test_timestamp_constants_units_and_zones() -> None:
    naive, aware = constant_columns([
        ("naive", dt.datetime(2026, 1, 1)),
        ("aware", dt.datetime(2026, 1, 1, tzinfo=UTC)),
    ])[0]
    assert (naive.unit, naive.timezone) == (na.TimeUnit.MICRO, None)
    assert (aware.unit, aware.timezone) == (na.TimeUnit.MICRO, "UTC")


def test_arrow_array_constants_keep_type_and_nullability() -> None:
    fields, rows = constant_columns([
        ("downloads", na.c_array([7], na.uint32(nullable=False))),
        ("missing", na.c_array([None], na.string())),
    ])
    assert [(f.name, f.type, f.nullable) for f in fields] == [
        ("downloads", na.Type.UINT32, False),
        ("missing", na.Type.STRING, True),
    ]
    assert [(r["downloads"], r["missing"]) for r in rows] == [(7, None)] * 3


def test_dictionary_constant() -> None:
    pa = pytest.importorskip("pyarrow")
    value = pa.array(["requests"]).dictionary_encode()
    reader = json2arrow.decode(
        THREE_ROWS,
        "$.data",
        SCHEMA,
        batch_size=2,
        constants=[("p", value)],
    )
    table = pa.table(reader)
    assert table.schema.field("p").type == pa.dictionary(pa.int32(), pa.string())
    assert table.column("p").to_pylist() == ["requests"] * 3


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        (None, TypeError, "must be str, int, .* not NoneType"),
        (["a"], TypeError, "not list"),
        (2**63, OverflowError, None),
        (na.c_array([1, 2], na.int64()), ValueError, "one-row array, not 2 rows"),
        (na.c_array([], na.int64()), ValueError, "one-row array, not 0 rows"),
    ],
    ids=["none", "list", "int-overflow", "two-rows", "no-rows"],
)
def test_bad_constant_values(
    value: Any, error: type[Exception], match: str | None
) -> None:
    with pytest.raises(error, match=match):
        json2arrow.decode(DOC, "$.data", SCHEMA, constants=[("c", value)])


def test_batch_size() -> None:
    doc = json.dumps({"data": [{"id": i} for i in range(5)]}).encode()
    assert batch_lengths(json2arrow.decode(doc, "$.data", SCHEMA, batch_size=2)) == [
        2,
        2,
        1,
    ]


@pytest.mark.parametrize("decode", [json2arrow.decode, json2arrow.decode_chunks])
def test_zero_batch_size_is_rejected(decode: Any) -> None:
    # It used to hang the first read, without the GIL, so it couldn't be interrupted
    data = DOC if decode is json2arrow.decode else [DOC]
    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        decode(data, "$.data", SCHEMA, batch_size=0)


@pytest.mark.parametrize(
    "constants",
    [[("id", "x")], [("package", "a"), ("package", "b")]],
    ids=["clashes-with-field", "repeated"],
)
def test_duplicate_constant_names_are_rejected(
    constants: list[tuple[str, str]],
) -> None:
    with pytest.raises(ValueError, match="same name as another column"):
        json2arrow.decode(DOC, "$.data", SCHEMA, constants=constants)


def test_empty_array_keeps_schema() -> None:
    stream = na.ArrayStream(json2arrow.decode(b'{"data": []}', "$.data", SCHEMA))
    assert [f.name for f in stream.schema.fields] == ["id", "name"]
    assert list(stream.iter_py()) == []


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 64, 65, 1000])
def test_chunks_split_anywhere(chunk_size: int) -> None:
    chunks = (DOC[i : i + chunk_size] for i in range(0, len(DOC), chunk_size))
    assert rows(json2arrow.decode_chunks(chunks, "$.data", SCHEMA)) == DOC_ROWS


def test_chunks_are_pulled_lazily() -> None:
    pulled: list[bytes] = []

    def chunks() -> Iterator[bytes]:
        for piece in (b'{"data": [{"id": 1}', b', {"id": 2}]', b"}"):
            pulled.append(piece)
            yield piece

    reader = json2arrow.decode_chunks(chunks(), "$.data", SCHEMA)
    assert pulled == []
    consume(reader)
    assert len(pulled) == 3


def test_real_response() -> None:
    body = (DATA / "requests-system.json").read_bytes()
    schema = na.struct({
        "category": na.string(),
        "date": na.date32(),
        "downloads": na.uint32(),
    })
    got = rows(json2arrow.decode(body, "$.data[*]", schema))
    expected = [
        {**row, "date": dt.date.fromisoformat(row["date"])}
        for row in json.loads(body)["data"]
    ]
    assert got == expected


@pytest.mark.parametrize(
    "path",
    [
        "data",
        "$data",
        "$.data[0]",
        "$..data",
        "$.data[?(@.id)]",
        "$.a..b",
        "/a~2",
        "/a~",
    ],
)
def test_invalid_path(path: str) -> None:
    with pytest.raises(ValueError, match="invalid path"):
        json2arrow.decode(b"{}", path, SCHEMA)


@pytest.mark.parametrize(
    ("doc", "error"),
    [
        (b'{"other": []}', 'no key "data" in \\$'),
        (b'{"data": {"id": 1}}', "expected an array at \\$.data"),
        (b'{"data": [{"id": "one"}]}', "one"),
        (b'{"data": [{"id": 1}, ', "ended inside the array"),
        (b"", "ended before the array"),
    ],
)
def test_document_errors_surface_when_consumed(doc: bytes, error: str) -> None:
    reader = json2arrow.decode(doc, "$.data", SCHEMA)  # doesn't raise: decoding is lazy
    with pytest.raises(Exception, match=error):
        consume(reader)


def test_missing_or_repeated_commas_are_accepted() -> None:
    # Known leniency: arrow-json's flatten mode skips commas between the array's elements
    # without requiring them. Pinned here so a change in behavior is noticed.
    for doc in (
        b'{"data": [{"id": 1} {"id": 2}]}',
        b'{"data": [{"id": 1},, {"id": 2}]}',
    ):
        assert [r["id"] for r in rows(json2arrow.decode(doc, "$.data", SCHEMA))] == [
            1,
            2,
        ]


def test_out_of_range() -> None:
    schema = na.struct({"n": na.uint32()})
    with pytest.raises(Exception, match="-1"):
        consume(json2arrow.decode(b'{"data": [{"n": -1}]}', "$.data", schema))


def test_chunk_iterator_error_is_passed_on() -> None:
    def chunks() -> Iterator[bytes]:
        yield b'{"data": ['
        msg = "connection reset"
        raise ConnectionError(msg)

    with pytest.raises(Exception, match="connection reset"):
        consume(json2arrow.decode_chunks(chunks(), "$.data", SCHEMA))


def test_bad_inputs() -> None:
    with pytest.raises(TypeError, match="not str"):
        json2arrow.decode("a str", "$.data", SCHEMA)  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="buffer of bytes"):
        json2arrow.decode(memoryview(b"\0" * 8).cast("I"), "$.data", SCHEMA)
    with pytest.raises(TypeError):
        json2arrow.decode_chunks(42, "$.data", SCHEMA)  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    with pytest.raises(Exception, match="str"):
        consume(json2arrow.decode_chunks(['{"data": []}'], "$.data", SCHEMA))  # mypy: ignore[list-item]  # ty: ignore[invalid-argument-type]


def test_stream_is_single_use() -> None:
    reader = json2arrow.decode(DOC, "$.data", SCHEMA)
    consume(reader)
    with pytest.raises(Exception, match=r"(?i)closed"):
        consume(reader)


def test_pyarrow() -> None:
    pa = pytest.importorskip("pyarrow")
    schema = pa.schema([("id", pa.int64()), ("name", pa.string())])
    table = pa.table(json2arrow.decode(DOC, "$.data", schema))
    assert table.to_pylist() == DOC_ROWS
