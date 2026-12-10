"""Protocols for the Arrow PyCapsule interface, as used by json2arrow's signatures.

See https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html
"""

from __future__ import annotations

from typing import Protocol


class ArrowSchemaExportable(Protocol):
    """A schema or type: a nanoarrow/pyarrow/polars schema, or a nanoarrow struct type."""

    def __arrow_c_schema__(self) -> object: ...


class ArrowStreamExportable(Protocol):
    """A stream of record batches that DuckDB, ADBC, pyarrow, nanoarrow, etc. can read."""

    def __arrow_c_schema__(self) -> object: ...

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...
