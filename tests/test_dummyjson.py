"""Decode every resource of https://dummyjson.com and compare with `json.loads`.

The responses (`data/dummyjson/*.json`, fetched with `?limit=0`) have the target array under
a different key in each, nested structs, lists of structs, floats, booleans and ISO
timestamps. Each test infers an Arrow schema from the whole response, decodes it, and
checks every value.
"""

from __future__ import annotations

import datetime as dt
import json
import pathlib
from typing import Any, Union

import nanoarrow as na
import pytest

import json2arrow as j2a

DATA = pathlib.Path(__file__).parents[1] / "data" / "dummyjson"
RESOURCES = sorted(p.stem for p in DATA.glob("*.json"))

# A JSON value's type: a scalar name, ("list", item) or ("struct", {key: type}).
Kind = Union[str, tuple[str, Any]]  # ruff: ignore[non-pep604-annotation-union]

SCALARS = {
    "int": na.int64(),
    "float": na.float64(),
    "bool": na.bool_(),
    "str": na.string(),
}


def kind_of(value: Any) -> Kind:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        item: Kind | None = None
        for v in value:
            item = merge(item, kind_of(v))
        return ("list", item or "str")
    if isinstance(value, dict):
        return ("struct", {k: kind_of(v) for k, v in value.items()})
    raise TypeError(value)


def merge(a: Kind | None, b: Kind) -> Kind:
    """The type that holds values of both `a` and `b`."""
    if a is None or a == b:
        return b
    if a in ("int", "float") and b in ("int", "float"):
        return "float"
    if isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0] == "list":
        return ("list", merge(a[1], b[1]))
    if isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0] == "struct":
        fields = dict(a[1])
        for k, v in b[1].items():
            fields[k] = merge(fields.get(k), v)
        return ("struct", fields)
    raise TypeError(f"can't merge {a} and {b}")


def arrow_type(kind: Kind) -> na.Schema:
    if isinstance(kind, str):
        return SCALARS[kind]
    tag, inner = kind
    if tag == "list":
        return na.list_(arrow_type(inner))
    return na.struct({k: arrow_type(v) for k, v in inner.items()})


def expected(value: Any, kind: Kind) -> Any:
    """`value` as Arrow returns it: missing struct fields are None, ints in floats are floats."""
    if value is None or isinstance(kind, str):
        return float(value) if kind == "float" and value is not None else value
    tag, inner = kind
    if tag == "list":
        return [expected(v, inner) for v in value]
    return {k: expected(value.get(k), v) for k, v in inner.items()}


def load(resource: str) -> tuple[bytes, list[dict[str, Any]]]:
    body = (DATA / f"{resource}.json").read_bytes()
    return body, json.loads(body)[resource]


@pytest.mark.parametrize("resource", RESOURCES)
def test_resource(resource: str) -> None:
    body, items = load(resource)
    kind: Kind | None = None
    for item in items:
        kind = merge(kind, kind_of(item))
    assert kind is not None

    reader = j2a.decode(
        body,
        f"$.{resource}[*]",
        arrow_type(kind),
        batch_size=100,
    )
    batches = list(na.ArrayStream(reader))
    assert all(len(batch) <= 100 for batch in batches)
    got = [row for batch in batches for row in batch.to_pylist()]
    assert got == [expected(item, kind) for item in items]


@pytest.mark.parametrize("resource", RESOURCES)
def test_resource_in_chunks(resource: str) -> None:
    body, items = load(resource)
    chunks = (body[i : i + 4096] for i in range(0, len(body), 4096))
    reader = j2a.decode_chunks(
        chunks,
        f"/{resource}",
        na.struct({"id": na.int64()}),
    )
    ids = [row["id"] for batch in na.ArrayStream(reader) for row in batch.to_pylist()]
    assert ids == [item["id"] for item in items]


def test_timestamps_and_selected_fields() -> None:
    """Only some fields, ISO timestamps parsed to Arrow timestamps, nested selection."""
    body, items = load("products")
    utc = dt.UTC
    schema = j2a.Schema([
        j2a.Field(
            "sku",
            j2a.DataType.string(),
        ),
        j2a.Field(
            "dimensions",
            j2a.DataType.struct([j2a.Field("width", j2a.DataType.float64())]),
        ),
        j2a.Field(
            "reviews",
            j2a.DataType.list(
                j2a.DataType.struct([
                    j2a.Field("rating", j2a.DataType.int8()),
                    j2a.Field("date", j2a.DataType.timestamp("ms", timezone="UTC")),
                ])
            ),
        ),
        j2a.Field(
            "meta",
            j2a.DataType.struct([
                j2a.Field(
                    "createdAt",
                    j2a.DataType.timestamp("ms", timezone="UTC"),
                )
            ]),
        ),
    ])
    got = na.ArrayStream(j2a.decode(body, "$.products", schema)).read_all().to_pylist()

    def ts(s: str) -> dt.datetime:
        return dt.datetime.fromisoformat(s).astimezone(utc)

    assert got == [
        {
            "sku": p["sku"],
            "dimensions": {"width": p["dimensions"]["width"]},
            "reviews": [
                {
                    "rating": r["rating"],
                    "date": ts(r["date"]),
                }
                for r in p["reviews"]
            ],
            "meta": {"createdAt": ts(p["meta"]["createdAt"])},
        }
        for p in items
    ]


def test_wrong_type_is_reported() -> None:
    body, _ = load("todos")
    schema = na.struct({"completed": na.int64()})  # it's a bool
    with pytest.raises(Exception, match=r"completed.*false"):
        for _ in na.c_array_stream(j2a.decode(body, "$.todos", schema)):
            pass


@pytest.mark.parametrize("resource", RESOURCES)
def test_polars_from_arrow(resource: str) -> None:
    pl = pytest.importorskip("polars")

    body, items = load(resource)
    kind: Kind | None = None
    for item in items:
        kind = merge(kind, kind_of(item))
    assert kind is not None

    reader = j2a.decode(
        body,
        f"$.{resource}[*]",
        arrow_type(kind),
        batch_size=100,
    )
    df = pl.from_arrow(reader)
    assert df.count() == len(items)


@pytest.mark.parametrize("resource", RESOURCES)
def test_polars_dataframe(resource: str) -> None:
    pl = pytest.importorskip("polars")

    body, items = load(resource)
    kind: Kind | None = None
    for item in items:
        kind = merge(kind, kind_of(item))
    assert kind is not None

    reader = j2a.decode(
        body,
        f"$.{resource}[*]",
        arrow_type(kind),
        batch_size=100,
    )
    df = pl.DataFrame(reader)
    assert df.height == len(items)
    assert set(df.columns) == {key for item in items for key in item}
