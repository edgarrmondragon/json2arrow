//! Decode the array at a path inside a JSON document straight into Arrow record batches.
//!
//! ```text
//! {"data": [{"id": 1, ...}, {"id": 2, ...}], "next": "..."}
//!           └───────── $.data[*] ────────┘
//! ```
//!
//! A small byte-level [`Scanner`] walks the document until it reaches the array the path
//! names, then hands the array's bytes, unchanged, to an [`arrow_json`] decoder in
//! "flatten top-level arrays" mode, which writes each element into column builders for
//! the target schema. Sibling values are skipped without being parsed into anything, and
//! no per-row structure (DOM, `Vec<Row>`, Python dicts) is ever built.
//!
//! Input can arrive in chunks of any size ([`ArrayDecoder::push`]), so a response can be
//! decoded while it downloads, holding at most one batch of rows at a time.
//!
//! A path names one array, in either of two syntaxes:
//!
//! - JSON Pointer ([RFC 6901]): `/data`, `/a/b/rows`, or `""` for the root. In a key, `~1`
//!   stands for `/` and `~0` for `~`.
//! - A JSONPath subset: `$`, then `.key` segments, then an optional `[*]`: `$.data[*]`, or
//!   `$[*]` for the root. Keys can't contain `.`, `[`, `]`, `*` or quotes.
//!
//! Either way a path only steps through object keys: no array indexes, filters or
//! recursive descent. Keys are compared as raw bytes, so a key written with escapes in the
//! document (`"\u0064ata"`) won't match.
//!
//! [RFC 6901]: https://www.rfc-editor.org/rfc/rfc6901

mod structural;

use std::io::Read;

pub use structural::Brackets;

use arrow_array::{RecordBatch, RecordBatchReader};
use arrow_json::reader::{Decoder, ReaderBuilder};
use arrow_schema::{ArrowError, SchemaRef};

/// A parsed path: the object keys leading to the target array. See the [crate docs](crate).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Path {
    keys: Vec<Vec<u8>>,
    /// Written as a JSON Pointer, so errors show it that way.
    pointer: bool,
}

impl Path {
    pub fn parse(path: &str) -> Result<Self, ArrowError> {
        let bad =
            |why: &str| ArrowError::InvalidArgumentError(format!("invalid path {path:?}: {why}"));
        if path.is_empty() {
            return Ok(Self {
                keys: vec![],
                pointer: true,
            });
        }
        if let Some(pointer) = path.strip_prefix('/') {
            let keys = pointer
                .split('/')
                .map(|seg| {
                    unescape_pointer(seg).ok_or_else(|| bad("'~' must be followed by '0' or '1'"))
                })
                .collect::<Result<_, _>>()?;
            return Ok(Self {
                keys,
                pointer: true,
            });
        }
        let rest = path
            .strip_prefix('$')
            .ok_or_else(|| bad("must be a JSON Pointer ('/key/key') or '$.key.key[*]'"))?;
        let rest = rest.strip_suffix("[*]").unwrap_or(rest);
        if rest.is_empty() {
            return Ok(Self {
                keys: vec![],
                pointer: false,
            });
        }
        let rest = rest
            .strip_prefix('.')
            .ok_or_else(|| bad("expected '.' after '$'"))?;
        let keys = rest
            .split('.')
            .map(|key| {
                if key.is_empty() || key.contains(['[', ']', '*', '\'', '"']) {
                    Err(bad("only '$.key.key[*]' JSONPaths are supported"))
                } else {
                    Ok(key.as_bytes().to_vec())
                }
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            keys,
            pointer: false,
        })
    }

    pub fn keys(&self) -> &[Vec<u8>] {
        &self.keys
    }

    /// The path to the object holding the `n`th key, in the syntax the path was written in.
    fn prefix(&self, n: usize) -> String {
        let keys = self.keys[..n].iter().map(|k| String::from_utf8_lossy(k));
        if self.pointer {
            let s: String = keys
                .map(|k| format!("/{}", k.replace('~', "~0").replace('/', "~1")))
                .collect();
            format!("{s:?}")
        } else {
            keys.fold(String::from("$"), |s, k| s + "." + &k)
        }
    }
}

/// Decode a JSON Pointer segment's `~0` and `~1`. `None` if a `~` starts anything else.
fn unescape_pointer(seg: &str) -> Option<Vec<u8>> {
    let mut out = String::with_capacity(seg.len());
    let mut chars = seg.chars();
    while let Some(c) = chars.next() {
        out.push(match c {
            '~' => match chars.next()? {
                '0' => '~',
                '1' => '/',
                _ => return None,
            },
            c => c,
        });
    }
    Some(out.into_bytes())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Walking the document towards the target array.
    Seeking,
    /// Inside the target array.
    InArray,
    /// The target array has been closed. Anything after it is ignored.
    Done,
}

/// Finds the bytes of the array at a path, one chunk at a time.
///
/// It tracks only what it needs: string/escape state, nesting depth, and while seeking,
/// the keys of the objects on the path. It never validates or materializes other values.
#[derive(Debug)]
pub struct Scanner {
    path: Path,
    phase: Phase,
    /// Inside the array: the bracket matcher.
    brackets: Brackets,
    depth: u32,
    in_string: bool,
    escape: bool,
    // Seeking state. `depth == keys_matched` means "directly inside the deepest object on the path".
    keys_matched: u32,
    expect_key: bool,
    capturing_key: bool,
    key_buf: Vec<u8>,
    /// The next value at the current depth is the one the path continues into.
    on_path_value: bool,
}

impl Scanner {
    pub fn new(path: Path) -> Self {
        Self {
            path,
            phase: Phase::Seeking,
            brackets: Brackets::new(),
            depth: 0,
            in_string: false,
            escape: false,
            keys_matched: 0,
            expect_key: false,
            capturing_key: false,
            key_buf: Vec::new(),
            on_path_value: true, // the root value
        }
    }

    pub fn is_done(&self) -> bool {
        self.phase == Phase::Done
    }

    pub fn is_in_array(&self) -> bool {
        matches!(self.phase, Phase::InArray)
    }

    /// Scan `chunk` and return the range of it that belongs to the target array (from its
    /// `[` to its `]`, inclusive), if any part of it does.
    pub fn scan(&mut self, chunk: &[u8]) -> Result<Option<(usize, usize)>, ArrowError> {
        let start;
        let i;
        match self.phase {
            Phase::Done => return Ok(None),
            Phase::InArray => {
                start = 0;
                i = 0;
            }
            Phase::Seeking => match self.seek(chunk)? {
                Some(open) => {
                    start = open;
                    i = open + 1;
                }
                None => return Ok(None),
            },
        }
        match self.brackets.find_close(&chunk[i..]) {
            Some(close) => {
                self.phase = Phase::Done;
                Ok(Some((start, i + close + 1)))
            }
            None => Ok(Some((start, chunk.len()))),
        }
    }

    /// Walk towards the target. Returns the index of the target array's `[` if it's in `chunk`.
    fn seek(&mut self, chunk: &[u8]) -> Result<Option<usize>, ArrowError> {
        let not_found = |why: String| ArrowError::JsonError(format!("path not found: {why}"));
        for (i, &b) in chunk.iter().enumerate() {
            if self.in_string {
                if self.escape {
                    self.escape = false;
                } else if b == b'\\' {
                    self.escape = true;
                } else if b == b'"' {
                    self.in_string = false;
                    self.capturing_key = false;
                    continue;
                }
                if self.capturing_key {
                    self.key_buf.push(b);
                }
                continue;
            }
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                continue;
            }
            let at_path_level = self.depth == self.keys_matched;
            if at_path_level && self.on_path_value {
                self.on_path_value = false;
                let all_matched = self.keys_matched as usize == self.path.keys.len();
                match (b, all_matched) {
                    (b'[', true) => {
                        self.phase = Phase::InArray;
                        self.brackets = Brackets::new();
                        return Ok(Some(i));
                    }
                    (b'{', false) => {
                        self.depth += 1;
                        self.keys_matched += 1;
                        self.expect_key = true;
                        continue;
                    }
                    _ => {
                        let want = if all_matched { "an array" } else { "an object" };
                        return Err(not_found(format!(
                            "expected {want} at {}, found {:?}",
                            self.path.prefix(self.keys_matched as usize),
                            b as char
                        )));
                    }
                }
            }
            match b {
                b'"' => {
                    self.in_string = true;
                    if at_path_level && self.expect_key {
                        self.expect_key = false;
                        self.capturing_key = true;
                        self.key_buf.clear();
                    }
                }
                b':' if at_path_level => {
                    self.on_path_value =
                        self.key_buf == self.path.keys[self.keys_matched as usize - 1];
                }
                b',' if at_path_level => self.expect_key = true,
                b'{' | b'[' => self.depth += 1,
                b'}' | b']' => {
                    if at_path_level {
                        let n = self.keys_matched as usize - 1;
                        let key = String::from_utf8_lossy(&self.path.keys[n]);
                        return Err(not_found(format!(
                            "no key {key:?} in {}",
                            self.path.prefix(n)
                        )));
                    }
                    self.depth -= 1;
                }
                _ => {}
            }
        }
        Ok(None)
    }
}

/// Push-based decoder: feed it chunks, collect record batches.
pub struct ArrayDecoder {
    scanner: Scanner,
    decoder: Decoder,
    schema: SchemaRef,
}

impl ArrayDecoder {
    /// `batch_size` caps the rows per batch. arrow-json reserves space for a full batch up
    /// front, so keep it modest (say 8Ki–64Ki rows) rather than "everything". It must be at
    /// least 1.
    pub fn new(path: &str, schema: SchemaRef, batch_size: usize) -> Result<Self, ArrowError> {
        // arrow-json's decoder never fills a batch of 0 rows, so the reader would loop
        // forever without making progress
        if batch_size == 0 {
            return Err(ArrowError::InvalidArgumentError(
                "batch_size must be at least 1".into(),
            ));
        }
        let decoder = ReaderBuilder::new(schema.clone())
            .with_batch_size(batch_size)
            .with_flatten(true)
            .build_decoder()?;
        Ok(Self {
            scanner: Scanner::new(Path::parse(path)?),
            decoder,
            schema,
        })
    }

    pub fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    /// Feed the next chunk of the document. Full batches are appended to `out`.
    pub fn push(&mut self, chunk: &[u8], out: &mut Vec<RecordBatch>) -> Result<(), ArrowError> {
        let Some((start, end)) = self.scanner.scan(chunk)? else {
            return Ok(());
        };
        let mut buf = &chunk[start..end];
        while !buf.is_empty() {
            let read = self.decoder.decode(buf)?;
            buf = &buf[read..];
            // `decode` stops before the end of `buf` only when it has a full batch. (A
            // full count at the end of `buf` may include a row that isn't complete yet.)
            if !buf.is_empty() {
                out.extend(self.decoder.flush()?);
            }
        }
        Ok(())
    }

    /// Signal the end of the document and flush the last batch.
    pub fn finish(&mut self, out: &mut Vec<RecordBatch>) -> Result<(), ArrowError> {
        if !self.scanner.is_done() {
            let why = if self.scanner.is_in_array() {
                "document ended inside the array"
            } else {
                "document ended before the array"
            };
            return Err(ArrowError::JsonError(format!("path not found: {why}")));
        }
        out.extend(self.decoder.flush()?);
        Ok(())
    }
}

/// Decode a whole document held in memory.
pub fn decode_slice(
    json: &[u8],
    path: &str,
    schema: SchemaRef,
    batch_size: usize,
) -> Result<Vec<RecordBatch>, ArrowError> {
    let mut decoder = ArrayDecoder::new(path, schema, batch_size)?;
    let mut out = Vec::new();
    decoder.push(json, &mut out)?;
    decoder.finish(&mut out)?;
    Ok(out)
}

/// A lazy [`RecordBatchReader`] over any source of chunks, such as an HTTP body.
pub struct ChunkReader<I> {
    chunks: Option<I>,
    decoder: ArrayDecoder,
    ready: std::collections::VecDeque<RecordBatch>,
}

impl<I, B> ChunkReader<I>
where
    I: Iterator<Item = Result<B, ArrowError>>,
    B: AsRef<[u8]>,
{
    pub fn new(chunks: I, decoder: ArrayDecoder) -> Self {
        Self {
            chunks: Some(chunks),
            decoder,
            ready: Default::default(),
        }
    }

    fn fill(&mut self) -> Result<(), ArrowError> {
        let mut out = Vec::new();
        while out.is_empty() {
            let Some(chunks) = self.chunks.as_mut() else {
                break;
            };
            match chunks.next().transpose()? {
                Some(chunk) => self.decoder.push(chunk.as_ref(), &mut out)?,
                None => {
                    self.chunks = None;
                    self.decoder.finish(&mut out)?;
                }
            }
        }
        self.ready.extend(out);
        Ok(())
    }
}

impl<I, B> Iterator for ChunkReader<I>
where
    I: Iterator<Item = Result<B, ArrowError>>,
    B: AsRef<[u8]>,
{
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.ready.is_empty()
            && let Err(e) = self.fill()
        {
            self.chunks = None;
            return Some(Err(e));
        }
        self.ready.pop_front().map(Ok)
    }
}

impl<I, B> RecordBatchReader for ChunkReader<I>
where
    I: Iterator<Item = Result<B, ArrowError>>,
    B: AsRef<[u8]>,
{
    fn schema(&self) -> SchemaRef {
        self.decoder.schema()
    }
}

/// Read from `reader` in chunks of `chunk_size` bytes.
pub fn read_chunks<R: Read>(
    mut reader: R,
    chunk_size: usize,
) -> impl Iterator<Item = Result<Vec<u8>, ArrowError>> {
    let mut done = false;
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        let mut buf = vec![0; chunk_size];
        match reader.read(&mut buf) {
            Ok(0) => {
                done = true;
                None
            }
            Ok(n) => {
                buf.truncate(n);
                Some(Ok(buf))
            }
            Err(e) => {
                done = true;
                Some(Err(ArrowError::IoError(e.to_string(), e)))
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Date32Type, Int8Type, UInt32Type};
    use arrow_array::{Array, ArrayAccessor, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use std::sync::Arc;

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new(
                "category",
                DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
                true,
            ),
            Field::new("date", DataType::Date32, false),
            Field::new("downloads", DataType::UInt32, false),
        ]))
    }

    const DOC: &str = r#"{"meta": {"data": [1, 2], "s": "a]\"}{["},
        "data": [
          {"category": "3.12", "date": "2026-01-01", "downloads": 7, "extra": {"x": [1]}},
          {"date": "1970-01-02", "downloads": 0, "category": null},
          {"category": "with \"quotes\" and ]", "date": "2026-01-02", "downloads": 4294967295}
        ],
        "package": "requests"}"#;

    /// (category, date, downloads) for every row of every batch.
    fn rows(batches: &[RecordBatch]) -> Vec<(Option<String>, i32, u32)> {
        let mut out = Vec::new();
        for b in batches {
            let c = b.column(0).as_dictionary::<Int8Type>();
            let c = c.downcast_dict::<StringArray>().expect("utf8 dictionary");
            let d = b.column(1).as_primitive::<Date32Type>();
            let n = b.column(2).as_primitive::<UInt32Type>();
            for i in 0..b.num_rows() {
                out.push((
                    c.is_valid(i).then(|| c.value(i).into()),
                    d.value(i),
                    n.value(i),
                ));
            }
        }
        out
    }

    fn check(batches: &[RecordBatch]) {
        let rows = rows(batches);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], (Some("3.12".into()), 20454, 7));
        assert_eq!(rows[1], (None, 1, 0));
        assert_eq!(rows[2].0.as_deref(), Some("with \"quotes\" and ]"));
        assert_eq!(rows[2].2, u32::MAX);
    }

    #[test]
    fn whole_document() {
        check(&decode_slice(DOC.as_bytes(), "$.data[*]", schema(), 1024).unwrap());
        check(&decode_slice(DOC.as_bytes(), "/data", schema(), 2).unwrap());
    }

    #[test]
    fn every_chunk_size_and_batch_size() {
        for chunk_size in 1..=DOC.len() {
            for batch_size in [1, 2, 1024] {
                let chunks = DOC.as_bytes().chunks(chunk_size).map(Ok::<_, ArrowError>);
                let decoder = ArrayDecoder::new("$.data", schema(), batch_size).unwrap();
                let batches: Vec<_> = ChunkReader::new(chunks, decoder)
                    .collect::<Result<_, _>>()
                    .unwrap();
                assert!(batches.iter().all(|b| b.num_rows() <= batch_size));
                check(&batches);
            }
        }
    }

    #[test]
    fn nested_and_root_paths() {
        let nested =
            r#"{"a": {"skip": [{}], "b": {"rows": [{"date": "2026-01-01", "downloads": 1}]}}}"#;
        let b = decode_slice(nested.as_bytes(), "$.a.b.rows[*]", schema(), 10).unwrap();
        assert_eq!(rows(&b).len(), 1);
        let root =
            r#" [{"date": "2026-01-01", "downloads": 1}, {"date": "2026-01-01", "downloads": 2}] "#;
        for path in ["$[*]", "$", ""] {
            let b = decode_slice(root.as_bytes(), path, schema(), 10).unwrap();
            assert_eq!(rows(&b).len(), 2);
        }
    }

    #[test]
    fn pointers() {
        let keys = |p: &str| Path::parse(p).unwrap().keys;
        assert_eq!(keys(""), Vec::<Vec<u8>>::new());
        assert_eq!(keys("/"), vec![b"".to_vec()]);
        assert_eq!(keys("/a/b"), vec![b"a".to_vec(), b"b".to_vec()]);
        assert_eq!(
            keys("/a~1b/m~0n/~01"),
            vec![b"a/b".to_vec(), b"m~n".to_vec(), b"~1".to_vec()]
        );
        assert!(Path::parse("/a~2").is_err());
        assert!(Path::parse("/a~").is_err());
        let doc = r#"{"": [{"date": "2026-01-01", "downloads": 1}]}"#;
        assert_eq!(
            rows(&decode_slice(doc.as_bytes(), "/", schema(), 10).unwrap()).len(),
            1
        );
    }

    #[test]
    fn empty_array_gives_no_rows() {
        let b = decode_slice(br#"{"data": []}"#, "$.data", schema(), 10).unwrap();
        assert!(rows(&b).is_empty());
    }

    #[test]
    fn errors() {
        let err = |doc: &str, path: &str| {
            decode_slice(doc.as_bytes(), path, schema(), 10)
                .unwrap_err()
                .to_string()
        };
        assert!(err(r#"{"other": []}"#, "$.data").contains(r#"no key "data" in $"#));
        assert!(err(r#"{"data": {}}"#, "$.data").contains("expected an array at $.data"));
        assert!(err(r#"{"data": [{"date": "x", "downloads": 1}]}"#, "$.data").contains("x"));
        assert!(
            err(
                r#"{"data": [{"date": "2026-01-01", "downloads": -1}]}"#,
                "$.data"
            )
            .contains("-1")
        );
        assert!(err(r#"{"data": [{"date""#, "$.data").contains("inside the array"));
        assert!(err(r#"{"a": {}}"#, "/a/b").contains(r#"no key "b" in "/a""#));
        assert!(err(r#"{"a/b": {}}"#, "/a~1b").contains(r#"expected an array at "/a~1b""#));
        assert!(err(r#"{}"#, "/a").contains(r#"no key "a" in """#));
        assert!(Path::parse("data").is_err());
        assert!(Path::parse("$.data[0]").is_err());
    }

    #[test]
    fn zero_batch_size_is_rejected() {
        let err = ArrayDecoder::new("$.data", schema(), 0).err().unwrap();
        assert!(err.to_string().contains("batch_size must be at least 1"));
    }
}
