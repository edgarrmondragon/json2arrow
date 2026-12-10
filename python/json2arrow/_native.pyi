import sys
from collections.abc import Iterable, Sequence

if sys.version_info >= (3, 12):
    from collections.abc import Buffer
else:
    from typing_extensions import Buffer

from ._typing import ArrowSchemaExportable, ArrowStreamExportable

__all__ = ["decode", "decode_chunks"]

def decode(
    data: Buffer,
    path: str,
    schema: ArrowSchemaExportable,
    *,
    batch_size: int = 8192,
    constants: Sequence[tuple[str, str]] | None = None,
) -> ArrowStreamExportable:
    """Decode the array at `path` in `data` (a whole JSON document) into record batches.

    `data` is `bytes` or any buffer of bytes. `bytes` and read-only C-contiguous buffers
    (a memoryview of `bytes`, an `mmap` opened with `ACCESS_READ`) are read in place, so
    they must not change until decoding ends; other buffers, such as `bytearray`, are
    copied.

    `path` is `$`, then `.key` segments, then an optional `[*]` (`$.data[*]`), or a JSON
    Pointer (`/data`). It must name an array. Each element becomes a row of `schema`;
    keys not in the schema are ignored, and missing keys become nulls.

    `constants` are `(name, value)` string columns appended to every row, for values that
    live outside the array.

    Decoding is lazy: batches of up to `batch_size` rows are produced as the consumer
    reads them, without the GIL. Errors in the document (path not found, a value that
    doesn't fit its type) are raised by the consumer when it reaches them; an invalid
    `path` or `schema` raises `ValueError` here.
    """

def decode_chunks(
    chunks: Iterable[Buffer],
    path: str,
    schema: ArrowSchemaExportable,
    *,
    batch_size: int = 8192,
    constants: Sequence[tuple[str, str]] | None = None,
) -> ArrowStreamExportable:
    """Like `decode`, but from consecutive pieces of the document, such as
    `httpx.Response.iter_bytes()`, so it's decoded while it downloads and never held in
    memory as a whole. Chunks are buffers, handled like `data` in `decode`, and may split
    the document anywhere. An exception raised by
    `chunks` is passed on to the consumer.
    """
