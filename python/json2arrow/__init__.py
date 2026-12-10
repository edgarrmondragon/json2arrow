"""Decode the array at a path inside a JSON document straight into Arrow."""

from ._native import decode, decode_chunks
from ._typing import ArrowSchemaExportable, ArrowStreamExportable

__all__ = ["ArrowSchemaExportable", "ArrowStreamExportable", "decode", "decode_chunks"]
