from __future__ import annotations

import datetime as dt
import json
import mmap
import pathlib
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import nanoarrow as na
import pytest

import json2arrow as j2a
from json2arrow import ArrowSchemaExportable, ArrowStreamExportable

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

DATA = pathlib.Path(__file__).parents[1] / "data"
SCHEMA = j2a.schema([
    j2a.field("id", j2a.int64()),
    j2a.field("name", j2a.string()),
])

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
    assert rows(j2a.decode(DOC, "$.data[*]", SCHEMA)) == DOC_ROWS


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
    assert rows(j2a.decode(make(DOC), "$.data", SCHEMA)) == DOC_ROWS


def test_strided_buffer_is_copied() -> None:
    doubled = bytes(b for c in DOC for b in (c, 0x20))
    view = memoryview(doubled)[::2]
    assert not view.c_contiguous
    assert rows(j2a.decode(view, "$.data", SCHEMA)) == DOC_ROWS


def test_writable_buffer_is_copied() -> None:
    data = bytearray(DOC)
    reader = j2a.decode(data, "$.data", SCHEMA)
    data[:] = b'{"data": []}'  # allowed: no export is held, and decoding sees the copy
    assert rows(reader) == DOC_ROWS


def test_read_only_mmap_is_read_in_place(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "doc.json"
    path.write_bytes(DOC)
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        reader = j2a.decode(m, "$.data", SCHEMA)
        with pytest.raises(BufferError):
            m.close()  # the reader holds an export of the mapping: no copy was made
        assert rows(reader) == DOC_ROWS
        del reader


def test_writable_mmap_is_copied(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "doc.json"
    path.write_bytes(DOC)
    with path.open("r+b") as f:
        m = mmap.mmap(f.fileno(), 0)
        reader = j2a.decode(m, "$.data", SCHEMA)
        m.close()  # no export held
        assert rows(reader) == DOC_ROWS


def test_buffer_chunks() -> None:
    view = memoryview(DOC)
    chunks = [view[i : i + 10] for i in range(0, len(DOC), 10)]
    assert rows(j2a.decode_chunks(chunks, "$.data", SCHEMA)) == DOC_ROWS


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
    assert rows(j2a.decode(doc, path, SCHEMA)) == [{"id": 1, "name": None}]


def test_types() -> None:
    schema = j2a.schema([
        j2a.field("date", j2a.date32()),
        j2a.field("count", j2a.uint32()),
        j2a.field("ratio", j2a.float64()),
        j2a.field("ok", j2a.bool_()),
        j2a.field("tags", j2a.list_(j2a.string())),
        j2a.field(
            "owner",
            j2a.struct([j2a.field("login", j2a.string())]),
        ),
    ])
    doc = (
        b'{"data": [{"date": "2026-12-09", "count": 4294967295, "ratio": 0.5, "ok": true,'
        b' "tags": ["a", "b"], "owner": {"login": "me", "id": 7}}]}'
    )
    assert rows(j2a.decode(doc, "$.data", schema)) == [
        {
            "date": dt.date(2026, 12, 9),
            "count": 2**32 - 1,
            "ratio": 0.5,
            "ok": True,
            "tags": ["a", "b"],
            "owner": {"login": "me"},
        }
    ]


def test_field() -> None:
    assert j2a.field("a", j2a.int8()).name == "a"


def json2arrow_dictionary_schema() -> ArrowSchemaExportable:
    return j2a.schema([j2a.field("d", j2a.dictionary(j2a.uint8(), j2a.string()))])


def pyarrow_dictionary_schema() -> ArrowSchemaExportable:
    pa = pytest.importorskip("pyarrow")
    schema: ArrowSchemaExportable = pa.schema([
        ("d", pa.dictionary(pa.uint8(), pa.string()))
    ])
    return schema


@pytest.mark.parametrize(
    "make_schema",
    [
        pytest.param(json2arrow_dictionary_schema, id="json2arrow"),
        pytest.param(pyarrow_dictionary_schema, id="pyarrow"),
    ],
)
def test_dictionary_type(make_schema: Callable[[], ArrowSchemaExportable]) -> None:
    schema = make_schema()
    doc = {
        "data": [
            {"d": "a"},
            {"d": "b"},
            {"d": "a"},
            {"d": "a"},
            {"d": "c"},
            {"d": "b"},
        ]
    }
    assert rows(j2a.decode(json.dumps(doc).encode(), "$.data", schema)) == doc["data"]


def test_constants() -> None:
    reader = j2a.decode(
        b'{"data": [{"id": 1}, {"id": 2}]}',
        "$.data",
        SCHEMA,
        constants=[("package", "requests"), ("source", "pypistats")],
    )
    stream = na.ArrayStream(reader)
    assert [f.name for f in stream.schema.fields] == [
        *SCHEMA.names,
        "package",
        "source",
    ]
    assert [r["package"] for r in stream.read_all().to_pylist()] == ["requests"] * 2


THREE_ROWS = b'{"data": [{"id": 1}, {"id": 2}, {"id": 3}]}'


def constant_columns(
    constants: list[tuple[str, j2a.ConstantValue]],
) -> tuple[list[Any], list[dict[str, Any]]]:
    """The constant fields' schemas, and the rows, decoded in batches of 2 so the
    values are repeated across batches of different lengths."""
    reader = j2a.decode(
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
    value: j2a.ConstantValue,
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
    reader = j2a.decode(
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
    value: Any,
    error: type[Exception],
    match: str | None,
) -> None:
    with pytest.raises(error, match=match):
        j2a.decode(DOC, "$.data", SCHEMA, constants=[("c", value)])


def test_batch_size() -> None:
    doc = json.dumps({"data": [{"id": i} for i in range(5)]}).encode()
    assert batch_lengths(j2a.decode(doc, "$.data", SCHEMA, batch_size=2)) == [
        2,
        2,
        1,
    ]


@pytest.mark.parametrize("decode", [j2a.decode, j2a.decode_chunks])
def test_zero_batch_size_is_rejected(decode: Any) -> None:
    # It used to hang the first read, without the GIL, so it couldn't be interrupted
    data = DOC if decode is j2a.decode else [DOC]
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
        j2a.decode(DOC, "$.data", SCHEMA, constants=constants)


def test_empty_array_keeps_schema() -> None:
    stream = na.ArrayStream(j2a.decode(b'{"data": []}', "$.data", SCHEMA))
    assert [f.name for f in stream.schema.fields] == ["id", "name"]
    assert list(stream.iter_py()) == []


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 64, 65, 1000])
def test_chunks_split_anywhere(chunk_size: int) -> None:
    chunks = (DOC[i : i + chunk_size] for i in range(0, len(DOC), chunk_size))
    assert rows(j2a.decode_chunks(chunks, "$.data", SCHEMA)) == DOC_ROWS


def test_chunks_are_pulled_lazily() -> None:
    pulled: list[bytes] = []

    def chunks() -> Iterator[bytes]:
        for piece in (b'{"data": [{"id": 1}', b', {"id": 2}]', b"}"):
            pulled.append(piece)
            yield piece

    reader = j2a.decode_chunks(chunks(), "$.data", SCHEMA)
    assert pulled == []
    consume(reader)
    assert len(pulled) == 3


def test_real_response() -> None:
    body = (DATA / "requests-system.json").read_bytes()
    schema = j2a.schema([
        j2a.field("category", j2a.string()),
        j2a.field("date", j2a.date32()),
        j2a.field("downloads", j2a.uint32()),
    ])
    got = rows(j2a.decode(body, "$.data[*]", schema))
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
        j2a.decode(b"{}", path, SCHEMA)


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
    reader = j2a.decode(doc, "$.data", SCHEMA)  # doesn't raise: decoding is lazy
    with pytest.raises(Exception, match=error):
        consume(reader)


def test_missing_or_repeated_commas_are_accepted() -> None:
    # Known leniency: arrow-json's flatten mode skips commas between the array's elements
    # without requiring them. Pinned here so a change in behavior is noticed.
    for doc in (
        b'{"data": [{"id": 1} {"id": 2}]}',
        b'{"data": [{"id": 1},, {"id": 2}]}',
    ):
        assert [r["id"] for r in rows(j2a.decode(doc, "$.data", SCHEMA))] == [
            1,
            2,
        ]


@pytest.mark.parametrize("value", ["-1", "-1.5", "4294967296"])
def test_out_of_range(value: str) -> None:
    schema = j2a.schema([j2a.field("n", j2a.uint32())])
    doc = f'{{"data": [{{"n": {value}}}]}}'.encode()
    with pytest.raises(Exception, match=value):
        consume(j2a.decode(doc, "$.data", schema))


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1.5", 1), ("1e2", 100), ("-0.5", 0), ("4294967295.5", 4294967295)],
)
def test_fractions_are_truncated_in_integer_columns(value: str, expected: int) -> None:
    # Known leniency: arrow-json falls back to parsing as f64 and casting. Pinned here so
    # a change in behavior is noticed.
    schema = j2a.schema([j2a.field("n", j2a.uint32())])
    doc = f'{{"data": [{{"n": {value}}}]}}'.encode()
    assert rows(j2a.decode(doc, "$.data", schema)) == [{"n": expected}]


def test_chunk_iterator_error_is_passed_on() -> None:
    def chunks() -> Iterator[bytes]:
        yield b'{"data": ['
        msg = "connection reset"
        raise ConnectionError(msg)

    with pytest.raises(Exception, match="connection reset"):
        consume(j2a.decode_chunks(chunks(), "$.data", SCHEMA))


def test_bad_inputs() -> None:
    with pytest.raises(TypeError, match="not str"):
        j2a.decode("a str", "$.data", SCHEMA)  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="buffer of bytes"):
        j2a.decode(memoryview(b"\0" * 8).cast("I"), "$.data", SCHEMA)
    with pytest.raises(TypeError):
        j2a.decode_chunks(42, "$.data", SCHEMA)  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    chunks: Any = ['{"data": []}']
    with pytest.raises(Exception, match="str"):
        consume(j2a.decode_chunks(chunks, "$.data", SCHEMA))


def test_stream_is_single_use() -> None:
    reader = j2a.decode(DOC, "$.data", SCHEMA)
    consume(reader)
    with pytest.raises(Exception, match=r"(?i)closed"):
        consume(reader)
    with pytest.raises(OSError, match="closed"):
        reader.__arrow_c_schema__()


def test_reader_class() -> None:
    reader = j2a.decode(DOC, "$.data", SCHEMA)
    assert type(reader) is j2a.RecordBatchReader
    assert type(j2a.decode_chunks([DOC], "$.data", SCHEMA)) is j2a.RecordBatchReader
    # Reading the schema doesn't consume the stream
    assert [f.name for f in na.c_schema(reader).children] == ["id", "name"]
    assert rows(reader) == DOC_ROWS


def test_requested_schema_is_ignored() -> None:
    pa = pytest.importorskip("pyarrow")
    requested = pa.schema([("id", pa.int32()), ("name", pa.large_string())])
    capsule = j2a.decode(DOC, "$.data", SCHEMA).__arrow_c_stream__(
        requested.__arrow_c_schema__()
    )
    reader = pa.RecordBatchReader._import_from_c_capsule(capsule)
    assert reader.schema == pa.schema(SCHEMA)
    assert reader.read_all().to_pylist() == DOC_ROWS


def test_pyarrow() -> None:
    pa = pytest.importorskip("pyarrow")
    schema = pa.schema([("id", pa.int64()), ("name", pa.string())])
    table = pa.table(j2a.decode(DOC, "$.data", schema))
    assert table.to_pylist() == DOC_ROWS


def test_schema_builders() -> None:
    pa = pytest.importorskip("pyarrow")
    schema = j2a.schema([
        j2a.field("a", j2a.bool_()),
        j2a.field("b", j2a.int64(), nullable=False),
        j2a.field("c", j2a.uint32()),
        j2a.field("d", j2a.float16()),
        j2a.field("e", j2a.float64()),
        j2a.field("f", j2a.string()),
        j2a.field("g", j2a.date32()),
        j2a.field("h", j2a.list_(pa.int8())),
        j2a.field("i", j2a.timestamp("us", "UTC")),
    ])
    expected = pa.schema([
        pa.field("a", pa.bool_()),
        pa.field("b", pa.int64(), nullable=False),
        pa.field("c", pa.uint32()),
        pa.field("d", pa.float16()),
        pa.field("e", pa.float64()),
        pa.field("f", pa.string()),
        pa.field("g", pa.date32()),
        pa.field("h", pa.list_(pa.int8())),
        pa.field("i", pa.timestamp("us", "UTC")),
    ])
    assert schema.names == list("abcdefghi")
    assert pa.schema(schema) == expected
    assert pa.schema(j2a.Schema.from_arrow(expected)) == expected
    with pytest.raises(ValueError, match="__arrow_c_schema__"):
        j2a.field("a", "int64")  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]pa.field("c", pa.float64()),


def test_nested_schema_builders() -> None:
    pa = pytest.importorskip("pyarrow")
    point = j2a.struct([
        j2a.field("x", j2a.int64(), nullable=False),
        j2a.field("y", j2a.string()),
    ])
    schema = j2a.schema([
        j2a.field("tags", j2a.list_(j2a.string())),
        j2a.field("ids", j2a.list_(j2a.field("id", j2a.int64(), nullable=False))),
        j2a.field("pa", j2a.list_(pa.int64())),
        j2a.field("point", point),
        j2a.field("points", j2a.list_(point)),
    ])
    pa_point = pa.struct([
        pa.field("x", pa.int64(), nullable=False),
        pa.field("y", pa.string()),
    ])
    expected = pa.schema([
        pa.field("tags", pa.list_(pa.string())),
        pa.field("ids", pa.list_(pa.field("id", pa.int64(), nullable=False))),
        pa.field("pa", pa.list_(pa.int64())),
        pa.field("point", pa_point),
        pa.field("points", pa.list_(pa_point)),
    ])
    actual: Any = pa.schema(schema)
    assert actual == expected
    # pyarrow's list equality ignores the item's name
    assert [actual.field(n).type.value_field for n in ("tags", "ids", "pa")] == [
        pa.field("item", pa.string()),
        pa.field("id", pa.int64(), nullable=False),
        pa.field("item", pa.int64()),
    ]

    row = {
        "tags": ["a", None],
        "ids": [1, 2],
        "pa": [None, 3],
        "point": {"x": 1, "y": None},
        "points": [{"x": 2, "y": "b"}, None],
    }
    doc = json.dumps({"data": [row]}).encode()
    assert rows(j2a.decode(doc, "$.data", schema)) == [row]


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("timezone", [None, "UTC", "America/New_York"])
def test_timestamp_builder(unit: Any, timezone: Any) -> None:
    pa = pytest.importorskip("pyarrow")
    schema = j2a.schema([j2a.field("t", j2a.timestamp(unit, timezone))])
    assert pa.schema(schema) == pa.schema([("t", pa.timestamp(unit, timezone))])


def test_timestamp_builder_decodes() -> None:
    schema = j2a.schema([j2a.field("t", j2a.timestamp("ms", timezone="UTC"))])
    doc = b'[{"t": "2024-05-23T08:56:21.618Z"}]'
    assert rows(j2a.decode(doc, "", schema)) == [
        {"t": dt.datetime(2024, 5, 23, 8, 56, 21, 618000, tzinfo=dt.UTC)}
    ]


def test_timestamp_builder_bad_unit() -> None:
    with pytest.raises(ValueError, match="unit must be"):
        j2a.timestamp("min")  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]


def test_decimal_builder() -> None:
    pa = pytest.importorskip("pyarrow")
    schema = j2a.schema([j2a.field("d", j2a.decimal128(8, 2))])
    assert pa.schema(schema) == pa.schema([("d", pa.decimal128(8, 2))])
    for precision, scale in [(0, 0), (39, 0), (2, 3)]:
        with pytest.raises(ValueError, match="precision"):
            j2a.decimal128(precision, scale)


def test_metadata() -> None:
    pa = pytest.importorskip("pyarrow")

    with pytest.raises(
        TypeError,
        match="takes 1 positional arguments but 2 were given",
    ):
        _ = j2a.Schema([], {"source": "dummyjson"})  # mypy: ignore[call-arg] # ty: ignore[too-many-positional-arguments]

    with pytest.raises(
        TypeError,
        match="takes from 2 to 3 positional arguments but 4 were given",
    ):
        _ = j2a.Field(
            "kw_only",
            j2a.uint8(),
            False,
            {"source": "dummyjson"},  # mypy: ignore[call-arg] # ty: ignore[too-many-positional-arguments]
        )

    with pytest.raises(
        TypeError,
        match="'mappingproxy' object is not an instance of 'dict'",
    ):
        _ = j2a.Schema(
            [],
            metadata=MappingProxyType({"a": "b"}),  # mypy: ignore[arg-type] # ty: ignore[invalid-argument-type]
        )

    doc = b"""{
    "data": [
        {"id": 1, "raw": null},
        {"id": 2, "raw": "null"},
        {"id": 3, "raw": "[1, 2, 3]"},
        {"id": 4, "raw": "\\"a string\\""},
        {"id": 5, "raw": "{\\"foo\\": \\"bar\\"}"}
    ]
    }"""

    schema = j2a.schema(
        [
            j2a.field(
                "id",
                j2a.uint32(),
                metadata={"comment": "product id"},
            ),
            j2a.field(
                "raw",
                j2a.string(),
                nullable=True,
                metadata={"ARROW:extension:name": "arrow.json"},
            ),
        ],
        metadata={"source": "dummyjson"},
    )
    stream = j2a.decode(
        doc,
        "$.data",
        schema,
        constants=[("dummy", "value")],
    )
    table = pa.table(stream)

    assert table.schema.metadata is not None
    assert table.schema.metadata[b"source"] == b"dummyjson"

    meta_0 = table.schema.field(0).metadata
    assert meta_0 is not None
    assert meta_0[b"comment"] == b"product id"

    ext_type = table.schema.field(1).type
    assert isinstance(ext_type, pa.JsonType)
    assert ext_type.extension_name == "arrow.json"
