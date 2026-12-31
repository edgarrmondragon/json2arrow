import sys
from collections.abc import Iterable, Sequence
from typing import Literal, Self, final

if sys.version_info >= (3, 12):
    from collections.abc import Buffer
else:
    from typing_extensions import Buffer

from ._typing import ArrowSchemaExportable, ConstantValue

__all__ = [
    "DataType",
    "Field",
    "RecordBatchReader",
    "Schema",
    "decode",
    "decode_chunks",
]

def decode(
    data: Buffer,
    path: str,
    schema: ArrowSchemaExportable,
    *,
    batch_size: int = 8192,
    constants: Sequence[tuple[str, ConstantValue]] | None = None,
) -> RecordBatchReader:
    """Decode the array at `path` in `data` (a whole JSON document) into record batches.

    `data` is `bytes` or any buffer of bytes. `bytes` and read-only C-contiguous buffers
    (a memoryview of `bytes`, an `mmap` opened with `ACCESS_READ`) are read in place, so
    they must not change until decoding ends; other buffers, such as `bytearray`, are
    copied.

    `path` names an array, as a JSON Pointer (`/data`, `""` for the root) or as `$`,
    `.key` segments and an optional `[*]` (`$.data[*]`). It can't index into arrays. Each element becomes a row of `schema`;
    keys not in the schema are ignored, and missing keys become nulls.

    `constants` are `(name, value)` columns appended to every row, for values that live
    outside the array. A value is a Python scalar, whose type is inferred and not nullable
    (`str` → `string`, `int` → `int64`, `float` → `float64`, `bool`, `bytes` → `binary`,
    `date` → `date32`, `datetime` → `timestamp[us]`, in UTC if it's aware), or a one-row
    Arrow array (`__arrow_c_array__`) of any type, which keeps its type and nullability:
    `na.c_array([7], na.uint32())`. Names must differ from the schema's fields and each
    other.

    Decoding is lazy: batches of up to `batch_size` rows are produced as the consumer
    reads them, without the GIL. Errors in the document (path not found, a value that
    doesn't fit its type) are raised by the consumer when it reaches them; an invalid
    `path`, `schema`, `batch_size` (below 1) or `constants` raises `ValueError` here, and
    a constant of an unsupported type raises `TypeError`.
    """

def decode_chunks(
    chunks: Iterable[Buffer],
    path: str,
    schema: ArrowSchemaExportable,
    *,
    batch_size: int = 8192,
    constants: Sequence[tuple[str, ConstantValue]] | None = None,
) -> RecordBatchReader:
    """Like `decode`, but from consecutive pieces of the document, such as
    `httpx.Response.iter_bytes()`, so it's decoded while it downloads and never held in
    memory as a whole. Chunks are buffers, handled like `data` in `decode`, and may split
    the document anywhere. An exception raised by
    `chunks` is passed on to the consumer.
    """

@final
class RecordBatchReader:
    """A stream of record batches, decoded as they're read. It can be consumed once."""

    def __arrow_c_schema__(self) -> object: ...
    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
        """Export the stream. `requested_schema` is ignored, as the PyCapsule interface allows:
        batches always have the schema given to `decode`.
        """

@final
class DataType:
    """An Arrow data type."""

    @staticmethod
    def from_arrow(input: ArrowSchemaExportable) -> DataType:
        """Copy a type from any object with `__arrow_c_schema__`."""
    @staticmethod
    def bool() -> DataType: ...
    @staticmethod
    def int8() -> DataType: ...
    @staticmethod
    def int16() -> DataType: ...
    @staticmethod
    def int32() -> DataType: ...
    @staticmethod
    def int64() -> DataType: ...
    @staticmethod
    def uint8() -> DataType: ...
    @staticmethod
    def uint16() -> DataType: ...
    @staticmethod
    def uint32() -> DataType: ...
    @staticmethod
    def uint64() -> DataType: ...
    @staticmethod
    def float16() -> DataType: ...
    @staticmethod
    def float32() -> DataType: ...
    @staticmethod
    def float64() -> DataType: ...
    @staticmethod
    def string() -> DataType: ...
    @staticmethod
    def date32() -> DataType: ...
    @staticmethod
    def decimal128(precision: int, scale: int) -> DataType:
        """A decimal with `precision` digits (1 to 38), `scale` of them after the point."""
    @staticmethod
    def timestamp(
        unit: Literal["s", "ms", "us", "ns"],
        timezone: str | None = None,
    ) -> DataType:
        """A timestamp in `unit`, in `timezone` if given."""
    @staticmethod
    def list(item: ArrowSchemaExportable) -> DataType:
        """A list of `item`, a type or a `Field`. Items are nullable unless a `Field` says
        otherwise.
        """
    @staticmethod
    def struct(fields: Sequence[ArrowSchemaExportable]) -> DataType:
        """A struct of `fields`, given as for `Schema`."""
    @staticmethod
    def dictionary(key_type: DataType, value_type: DataType) -> DataType:
        """Dictionary-encoded `value_type`, with integer `key_type` indices."""
    def __arrow_c_schema__(self) -> object: ...

@final
class Field:
    """A named, typed column. `type` is a `DataType` or any object with `__arrow_c_schema__`."""

    def __new__(
        cls,
        name: str,
        type: ArrowSchemaExportable,
        nullable: bool = True,
        *,
        metadata: dict[str, str] | None = None,
    ) -> Self: ...
    @property
    def name(self) -> str:
        """The name of the field."""
    def __arrow_c_schema__(self) -> object: ...

@final
class Schema:
    """The columns to decode. `fields` are `Field`s or any objects with `__arrow_c_schema__`."""

    def __new__(
        cls,
        fields: Sequence[ArrowSchemaExportable],
        *,
        metadata: dict[str, str] | None = None,
    ) -> Self: ...
    @staticmethod
    def from_arrow(input: ArrowSchemaExportable) -> Schema:
        """Copy a schema from any object with `__arrow_c_schema__`."""
    @property
    def names(self) -> list[str]:
        """The field names, in order."""
    def __arrow_c_schema__(self) -> object: ...
