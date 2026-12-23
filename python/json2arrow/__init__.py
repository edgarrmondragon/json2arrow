"""Decode the array at a path inside a JSON document straight into Arrow."""

from ._native import DataType, Field, Schema, decode, decode_chunks
from ._typing import (
    ArrowArrayExportable,
    ArrowSchemaExportable,
    ArrowStreamExportable,
    ConstantValue,
)

__all__ = [
    "ArrowArrayExportable",
    "ArrowSchemaExportable",
    "ArrowStreamExportable",
    "ConstantValue",
    "DataType",
    "Field",
    "Schema",
    "decode",
    "decode_chunks",
]
