from collections.abc import Sequence
from typing import Literal

from ._native import DataType, Field, Schema
from ._typing import ArrowSchemaExportable


def schema(
    fields: Sequence[ArrowSchemaExportable],
    *,
    metadata: dict[str, str] | None = None,
) -> Schema:
    return Schema(fields, metadata=metadata)


def field(
    name: str,
    type: ArrowSchemaExportable,
    nullable: bool = True,
    *,
    metadata: dict[str, str] | None = None,
) -> Field:
    return Field(name, type, nullable, metadata=metadata)


def bool_() -> DataType:
    return DataType.bool()


def int8() -> DataType:
    return DataType.int8()


def int16() -> DataType:
    return DataType.int16()


def int32() -> DataType:
    return DataType.int32()


def int64() -> DataType:
    return DataType.int64()


def uint8() -> DataType:
    return DataType.uint8()


def uint16() -> DataType:
    return DataType.uint16()


def uint32() -> DataType:
    return DataType.uint32()


def uint64() -> DataType:
    return DataType.uint64()


def float16() -> DataType:
    return DataType.float16()


def float32() -> DataType:
    return DataType.float32()


def float64() -> DataType:
    return DataType.float64()


def string() -> DataType:
    return DataType.string()


def date32() -> DataType:
    return DataType.date32()


def decimal128(precision: int, scale: int) -> DataType:
    """A decimal with `precision` digits (1 to 38), `scale` of them after the point."""
    return DataType.decimal128(precision, scale)


def timestamp(
    unit: Literal["s", "ms", "us", "ns"],
    timezone: str | None = None,
) -> DataType:
    """A timestamp in `unit`, in `timezone` if given."""
    return DataType.timestamp(unit, timezone)


def list_(item: ArrowSchemaExportable) -> DataType:
    """A list of `item`, a type or a `Field`. Items are nullable unless a `Field` says
    otherwise.
    """
    return DataType.list(item)


def struct(fields: Sequence[ArrowSchemaExportable]) -> DataType:
    """A struct of `fields`, given as for `Schema`."""
    return DataType.struct(fields)


def dictionary(key_type: DataType, value_type: DataType) -> DataType:
    """Dictionary-encoded `value_type`, with integer `key_type` indices."""
    return DataType.dictionary(key_type, value_type)
