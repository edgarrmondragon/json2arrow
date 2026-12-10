"""Build a large pypistats-shaped response by repeating the rows of a real one."""

import json
import pathlib
import sys

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
doc = json.loads(pathlib.Path(src).read_bytes())
rows = doc["data"]
doc["data"] = [rows[i % len(rows)] for i in range(n)]
# Like the real API: no spaces, sibling keys after "data"
pathlib.Path(dst).write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
