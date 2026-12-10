"""Time json2arrow against json.loads (+ pyarrow from_pylist) on the dummyjson responses,
then stream one live response through decode_chunks."""

import json
import statistics
import sys
import time
import urllib.request

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parents[1] / "python" / "tests")
)
import json2arrow
import nanoarrow as na
import pyarrow as pa
import test_dummyjson as t


def bench(fn, budget=0.7):
    fn()
    s = []
    start = time.perf_counter()
    while time.perf_counter() - start < budget or len(s) < 20:
        a = time.perf_counter()
        fn()
        s.append(time.perf_counter() - a)
    return statistics.median(s)


print(
    f"{'resource':<9} {'rows':>5} {'KiB':>5} {'json.loads':>11} {'+pyarrow':>10} {'json2arrow':>11} {'speedup':>8}"
)


def report(r):
    body, items = t.load(r)
    kind = None
    for it in items:
        kind = t.merge(kind, t.kind_of(it))
    na_type = t.arrow_type(kind)
    pa_schema = pa.schema(na.c_schema(na_type))  # same schema, as pyarrow
    loads = bench(lambda: json.loads(body)[r])
    pyarrow = bench(
        lambda: pa.RecordBatch.from_pylist(json.loads(body)[r], schema=pa_schema)
    )

    def j2a():
        for _ in na.c_array_stream(json2arrow.decode(body, f"$.{r}", na_type)):
            pass

    j = bench(j2a)
    print(
        f"{r:<9} {len(items):>5} {len(body) // 1024:>5} {loads * 1e3:>9.2f}ms {pyarrow * 1e3:>8.2f}ms {j * 1e3:>9.2f}ms {pyarrow / j:>7.1f}x"
    )


for r in t.RESOURCES:
    report(r)

# Live: stream one response straight from the socket.
req = urllib.request.Request(
    "https://dummyjson.com/users?limit=0", headers={"User-Agent": "json2arrow-test"}
)
with urllib.request.urlopen(req) as resp:
    chunks = iter(lambda: resp.read(16 * 1024), b"")
    schema = na.struct({
        "id": na.int64(),
        "address": na.struct({"coordinates": na.struct({"lat": na.float64()})}),
    })
    table = pa.table(json2arrow.decode_chunks(chunks, "$.users", schema, batch_size=64))
print("\nlive /users streamed:", table.num_rows, "rows;", table.slice(0, 2).to_pylist())
