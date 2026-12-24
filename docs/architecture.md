# Architecture

## Pipeline

Everything is pull-based: nothing is read until the consumer asks for a batch.

```mermaid
flowchart TD
    subgraph py["Python binding: rust/python/lib.rs"]
        decode["decode(data)<br/>1 MiB slices of one buffer"]
        chunksfn["decode_chunks(chunks)<br/>any iterator of buffers"]
        out["RecordBatchReader<br/>__arrow_c_stream__"]
    end

    subgraph core["Core crate: rust/core/"]
        cr["ChunkReader<br/>pulls chunks until a batch is ready"]
        subgraph ad["ArrayDecoder"]
            sc["Scanner<br/>finds the array's bytes"]
            br["Brackets (structural.rs)<br/>finds the closing bracket"]
            aj["arrow-json Decoder<br/>with_flatten(true)"]
        end
    end

    consumer["Consumer<br/>ADBC, DuckDB, pyarrow, nanoarrow"]

    decode -->|"chunks"| cr
    chunksfn -->|"chunks"| cr
    cr -->|"push(chunk)"| sc
    sc <-->|"find_close"| br
    sc -->|"the array's bytes, unchanged"| aj
    aj -->|"RecordBatch, up to batch_size rows"| out
    out --> consumer
```

## Scanner

`Scanner::scan` takes one chunk and returns the range of it that belongs to the target
array. All state carries over between chunks, so a chunk can end anywhere, even inside a
key or an escape.

```mermaid
stateDiagram-v2
    state "Seeking: byte by byte" as Seeking
    state "InArray: 64 bytes at a time" as InArray
    state "Done: later bytes ignored" as Done
    state "Error: path not found" as Error

    [*] --> Seeking
    Seeking --> Seeking: skip siblings, step into matching keys
    Seeking --> InArray: opening bracket of the target array
    Seeking --> Error: key missing, wrong type, or document ended
    InArray --> InArray: chunk ended, keep bracket state
    InArray --> Done: matching closing bracket
    InArray --> Error: document ended
    Done --> [*]
```

If the document ends early, the error comes from `ArrayDecoder::finish`, not the scanner.

### Seeking

What `Scanner::seek` does with each byte that is outside strings and isn't whitespace.
"Path level" means directly inside the deepest object matched so far
(`depth == keys_matched`).

```mermaid
flowchart TD
    byte["Next byte"] --> level{"At path level?"}
    level -->|"no"| skip["Inside a sibling:<br/>track only strings and depth"]
    level -->|"yes"| value{"Start of the value<br/>on the path?"}

    value -->|"yes"| all{"All keys matched?"}
    all -->|"yes"| arr{"Is it '['?"}
    all -->|"no"| obj{"Is it '{'?"}
    arr -->|"yes"| found["Switch to InArray"]
    obj -->|"yes"| enter["Step in:<br/>depth and keys_matched + 1"]
    arr -->|"no"| err["Error: path not found"]
    obj -->|"no"| err

    value -->|"no"| tok{"Which byte?"}
    tok -->|"quote, key expected"| cap["Capture the key's raw bytes"]
    tok -->|"colon"| cmp["Compare the key with the path:<br/>if equal, its value is on the path"]
    tok -->|"comma"| next["Expect another key"]
    tok -->|"opening bracket"| sib["Enter a sibling: depth + 1"]
    tok -->|"closing bracket"| err
```

## Bracket matcher

`Brackets::find_close` runs over the array's bytes. Full 64-byte blocks take the path below;
the tail of each chunk goes through a byte-at-a-time version with the same state (`open`,
`in_string`, `escaped`).

```mermaid
flowchart TD
    block["64-byte block"] --> classify["classify<br/>NEON on aarch64, portable loop elsewhere"]
    classify --> bs["backslash mask"]
    classify --> q["quote mask"]
    classify --> oc["open and close masks"]

    bs --> esc["escaped_bytes"]
    esc -->|"drop escaped quotes"| uq["real quotes"]
    q --> uq
    uq --> xor["prefix_xor<br/>gives the in-string mask"]
    esc -->|"drop escaped brackets"| real["brackets outside strings"]
    xor -->|"drop brackets in strings"| real
    oc --> real

    real --> enough{"closes < open count?"}
    enough -->|"yes, the array can't end here"| count["Update the count with popcounts"]
    enough -->|"no"| walk["Walk the brackets one by one"]
    walk -->|"count reaches 0"| close["Return the index of the array's ']'"]
    walk -->|"count stays above 0"| nextb["Next block"]
    count --> nextb
```
