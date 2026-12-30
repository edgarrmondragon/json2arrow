"""Protocols for the Arrow PyCapsule interface, as used by json2arrow's signatures.

See https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html
"""

from __future__ import annotations

import datetime
from typing import Protocol, TypeAlias


class ArrowSchemaExportable(Protocol):
    """A schema or type: a nanoarrow/pyarrow/polars schema, or a nanoarrow struct type."""

    def __arrow_c_schema__(self) -> object: ...


class ArrowArrayExportable(Protocol):
    """An array: a nanoarrow/pyarrow array, or anything else with `__arrow_c_array__`."""

    def __arrow_c_array__(
        self,
        requested_schema: object | None = None,
    ) -> tuple[object, object]: ...


ConstantValue: TypeAlias = (
    str
    | int
    | float
    | bool
    | bytes
    | datetime.date
    | datetime.datetime
    | ArrowArrayExportable
)
"""A constant column's value: a Python scalar, or a one-row Arrow array of any type."""


class ArrowStreamExportable(Protocol):
    """A stream of record batches that DuckDB, ADBC, pyarrow, nanoarrow, etc. can read."""

    def __arrow_c_schema__(self) -> object: ...

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...
