//! Compare ways of turning a pypistats response into the ADBC driver's record batch.
//!
//! Every method produces the driver's `CATEGORY_SCHEMA` batch (package and category as
//! `dictionary<int8, utf8>`, a JSON null category becomes "null"), and the results are
//! checked to be equal before timing.
//!
//!   cargo bench --bench pypistats [-- FILE...]

use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::fmt;
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use arrow_array::builder::{Date32Builder, StringDictionaryBuilder, UInt32Builder};
use arrow_array::cast::AsArray;
use arrow_array::types::Int8Type;
use arrow_array::{
    Array, ArrayAccessor, ArrayRef, DictionaryArray, Int8Array, RecordBatch, StringArray,
};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};

// ---------------------------------------------------------------------------------------
// Peak heap tracking
// ---------------------------------------------------------------------------------------

struct Counting;
static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        PEAK.fetch_max(now, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > layout.size() {
            let now = CURRENT.fetch_add(new_size - layout.size(), Ordering::Relaxed) + new_size
                - layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        } else {
            CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Peak heap allocated by `f` beyond what was live when it started.
fn peak_extra<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let base = CURRENT.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let out = f();
    (out, PEAK.load(Ordering::Relaxed) - base)
}

// ---------------------------------------------------------------------------------------
// Schemas
// ---------------------------------------------------------------------------------------

fn dict() -> DataType {
    DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8))
}

/// The driver's output schema.
fn category_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("package", dict(), false),
        Field::new("category", dict(), false),
        Field::new("date", DataType::Date32, false),
        Field::new("downloads", DataType::UInt32, false),
    ]))
}

/// What json2arrow decodes: the API's columns, with types arrow-json can produce.
fn api_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("category", dict(), true),
        Field::new("date", DataType::Date32, false),
        Field::new("downloads", DataType::UInt32, false),
    ]))
}

// ---------------------------------------------------------------------------------------
// 1. serde into Vec<ApiRow>, then builders: the driver today (src/client.rs, src/reader.rs)
// ---------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct ApiRow {
    category: Option<String>,
    date: String,
    downloads: u32,
}

#[derive(Deserialize)]
struct ApiResponse {
    data: Vec<ApiRow>,
}

fn serde_vec(json: &[u8], pkg: &str) -> RecordBatch {
    let resp: ApiResponse = serde_json::from_slice(json).unwrap();
    let rows = &resp.data;
    let mut pkg_b = StringDictionaryBuilder::<Int8Type>::with_capacity(rows.len(), 1, pkg.len());
    let mut cat_b = StringDictionaryBuilder::<Int8Type>::with_capacity(rows.len(), 15, 64);
    let mut date_b = Date32Builder::with_capacity(rows.len());
    let mut dl_b = UInt32Builder::with_capacity(rows.len());
    for row in rows {
        pkg_b.append_value(pkg);
        cat_b.append_value(row.category.as_deref().unwrap_or("null"));
        date_b.append_value(parse_date(&row.date).unwrap());
        dl_b.append_value(row.downloads);
    }
    finish(&mut pkg_b, &mut cat_b, &mut date_b, &mut dl_b)
}

fn finish(
    pkg_b: &mut StringDictionaryBuilder<Int8Type>,
    cat_b: &mut StringDictionaryBuilder<Int8Type>,
    date_b: &mut Date32Builder,
    dl_b: &mut UInt32Builder,
) -> RecordBatch {
    let cols: Vec<ArrayRef> = vec![
        Arc::new(pkg_b.finish()),
        Arc::new(cat_b.finish()),
        Arc::new(date_b.finish()),
        Arc::new(dl_b.finish()),
    ];
    RecordBatch::try_new(category_schema(), cols).unwrap()
}

/// The driver's date parser (src/reader.rs).
fn parse_date(s: &str) -> Option<i32> {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let num = |r: std::ops::Range<usize>| s.get(r)?.parse::<i32>().ok();
    let (y, m, d) = (num(0..4)?, num(5..7)?, num(8..10)?);
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let month_len = [
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if !(1..=12).contains(&m) || d < 1 || d > month_len[(m - 1) as usize] {
        return None;
    }
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

// ---------------------------------------------------------------------------------------
// 2. serde streaming straight into the builders: no Vec, strings borrowed from the input
// ---------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct RowRef<'a> {
    #[serde(borrow)]
    category: Option<Cow<'a, str>>,
    #[serde(borrow)]
    date: Cow<'a, str>,
    downloads: u32,
}

struct Builders<'p> {
    pkg: &'p str,
    pkg_b: StringDictionaryBuilder<Int8Type>,
    cat_b: StringDictionaryBuilder<Int8Type>,
    date_b: Date32Builder,
    dl_b: UInt32Builder,
}

/// Visits the top-level object, sending `data` to `RowsSeed` and skipping everything else.
struct EnvelopeSeed<'b, 'p>(&'b mut Builders<'p>);
struct RowsSeed<'b, 'p>(&'b mut Builders<'p>);

impl<'de> DeserializeSeed<'de> for EnvelopeSeed<'_, '_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for EnvelopeSeed<'_, '_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("an object")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            if key == "data" {
                map.next_value_seed(RowsSeed(self.0))?;
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(())
    }
}

impl<'de> DeserializeSeed<'de> for RowsSeed<'_, '_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for RowsSeed<'_, '_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("an array of rows")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let b = self.0;
        while let Some(row) = seq.next_element::<RowRef<'de>>()? {
            b.pkg_b.append_value(b.pkg);
            b.cat_b
                .append_value(row.category.as_deref().unwrap_or("null"));
            let days = parse_date(&row.date)
                .ok_or_else(|| serde::de::Error::custom(format!("bad date {:?}", row.date)))?;
            b.date_b.append_value(days);
            b.dl_b.append_value(row.downloads);
        }
        Ok(())
    }
}

fn serde_seed(json: &[u8], pkg: &str) -> RecordBatch {
    let mut b = Builders {
        pkg,
        pkg_b: StringDictionaryBuilder::new(),
        cat_b: StringDictionaryBuilder::new(),
        date_b: Date32Builder::new(),
        dl_b: UInt32Builder::new(),
    };
    let mut de = serde_json::Deserializer::from_slice(json);
    EnvelopeSeed(&mut b).deserialize(&mut de).unwrap();
    de.end().unwrap();
    finish(&mut b.pkg_b, &mut b.cat_b, &mut b.date_b, &mut b.dl_b)
}

// ---------------------------------------------------------------------------------------
// 3/4. arrow-json, then the columns arrow-json can't produce
// ---------------------------------------------------------------------------------------

/// Turn a decoded `api_schema` batch into the driver's batch: prepend the package as a
/// one-value dictionary and fill null categories with "null". Category is already
/// dictionary-encoded; it's only re-encoded if nulls were filled.
fn to_driver_batch(batch: &RecordBatch, pkg: &str) -> RecordBatch {
    let n = batch.num_rows();
    let package = DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![0; n]),
        Arc::new(StringArray::from(vec![pkg])),
    )
    .unwrap();
    let mut category = batch.column(0).clone();
    if category.null_count() > 0 {
        let c = category.as_dictionary::<Int8Type>();
        let c = c.downcast_dict::<StringArray>().expect("utf8 dictionary");
        category = Arc::new(StringArray::from_iter_values(
            (0..n).map(|i| if c.is_valid(i) { c.value(i) } else { "null" }),
        ));
    }
    let category = arrow_cast::cast(&category, &dict()).unwrap();
    RecordBatch::try_new(
        category_schema(),
        vec![
            Arc::new(package),
            category,
            batch.column(1).clone(),
            batch.column(2).clone(),
        ],
    )
    .unwrap()
}

const BATCH_SIZE: usize = 64 * 1024;

fn json2arrow_decode_only(json: &[u8]) -> Vec<RecordBatch> {
    json2arrow::decode_slice(json, "$.data[*]", api_schema(), BATCH_SIZE).unwrap()
}

/// One batch per response, like the driver.
fn json2arrow_slice(json: &[u8], pkg: &str) -> RecordBatch {
    let batches = json2arrow_decode_only(json);
    let batch = match batches.as_slice() {
        [one] => one.clone(),
        many => arrow_select::concat::concat_batches(&api_schema(), many).unwrap(),
    };
    to_driver_batch(&batch, pkg)
}

/// Feed the body in network-sized chunks, emit 64Ki-row batches, and drop each one after
/// use (as an ingest would): the whole result never exists at once.
fn json2arrow_stream(json: &[u8], pkg: &str) -> usize {
    let chunks = json.chunks(64 * 1024).map(Ok::<_, ArrowError>);
    let decoder = json2arrow::ArrayDecoder::new("$.data[*]", api_schema(), 64 * 1024).unwrap();
    json2arrow::ChunkReader::new(chunks, decoder)
        .map(|b| black_box(to_driver_batch(&b.unwrap(), pkg)).num_rows())
        .sum()
}

/// The envelope trick: describe the whole document (`{data: list<struct>}`), decode it as
/// one row, and take the list's values. No scanner, but no streaming either.
fn envelope(json: &[u8], pkg: &str) -> RecordBatch {
    let row = DataType::Struct(api_schema().fields().clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "data",
        DataType::List(Arc::new(Field::new_list_field(row, false))),
        false,
    )]));
    let mut decoder = arrow_json::ReaderBuilder::new(schema)
        .build_decoder()
        .unwrap();
    assert_eq!(decoder.decode(json).unwrap(), json.len());
    let doc = decoder.flush().unwrap().unwrap();
    let rows = doc.column(0).as_list::<i32>().values().as_struct().clone();
    to_driver_batch(&RecordBatch::from(rows), pkg)
}

// ---------------------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------------------

/// Run `f` repeatedly for about `budget`, return the median time per call.
fn time<T>(budget: Duration, mut f: impl FnMut() -> T) -> Duration {
    for _ in 0..3 {
        black_box(f());
    }
    let mut samples = Vec::new();
    let start = Instant::now();
    while start.elapsed() < budget || samples.len() < 5 {
        let t = Instant::now();
        black_box(f());
        samples.push(t.elapsed());
    }
    samples.sort();
    samples[samples.len() / 2]
}

fn human_bytes(n: usize) -> String {
    match n {
        n if n >= 1 << 20 => format!("{:.1} MiB", n as f64 / (1 << 20) as f64),
        n if n >= 1 << 10 => format!("{:.0} KiB", n as f64 / (1 << 10) as f64),
        n => format!("{n} B"),
    }
}

fn main() {
    let mut files: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();
    if files.is_empty() {
        files = [
            "requests-overall",
            "requests-system",
            "requests-python_minor",
            "boto3-python_minor",
            "large-1m",
        ]
        .iter()
        .map(|f| format!("{}/data/{f}.json", env!("CARGO_MANIFEST_DIR")))
        .collect();
    }
    let pkg = "requests";
    for file in files {
        let json = std::fs::read(&file).unwrap();
        let name = std::path::Path::new(&file)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();

        // All methods must agree.
        let expected = serde_vec(&json, pkg);
        for (method, got) in [
            ("serde_seed", serde_seed(&json, pkg)),
            ("json2arrow", json2arrow_slice(&json, pkg)),
            ("envelope", envelope(&json, pkg)),
        ] {
            assert_eq!(got, expected, "{method} differs on {name}");
        }
        assert_eq!(json2arrow_stream(&json, pkg), expected.num_rows());

        let rows = expected.num_rows();
        let budget = Duration::from_millis(if json.len() > 10 << 20 { 3000 } else { 1000 });
        println!("\n{name}: {} rows, {}", rows, human_bytes(json.len()));
        println!(
            "  {:<34} {:>10} {:>10} {:>10} {:>14}",
            "method", "time", "MB/s", "Mrows/s", "peak heap"
        );
        let report = |label: &str, f: &mut dyn FnMut() -> usize| {
            let (_, peak) = peak_extra(&mut *f);
            let t = time(budget, &mut *f);
            let secs = t.as_secs_f64();
            println!(
                "  {:<34} {:>10} {:>10.0} {:>10.1} {:>14}",
                label,
                format!("{:.3?}", t),
                json.len() as f64 / secs / 1e6,
                rows as f64 / secs / 1e6,
                human_bytes(peak)
            );
        };
        report("serde → Vec<ApiRow> → builders", &mut || {
            serde_vec(&json, pkg).num_rows()
        });
        report("serde seed → builders", &mut || {
            serde_seed(&json, pkg).num_rows()
        });
        report("arrow-json envelope", &mut || {
            envelope(&json, pkg).num_rows()
        });
        report("json2arrow", &mut || {
            json2arrow_slice(&json, pkg).num_rows()
        });
        report("json2arrow streaming (64 KiB in)", &mut || {
            json2arrow_stream(&json, pkg)
        });
        report("  json2arrow decode only", &mut || {
            json2arrow_decode_only(&json)
                .iter()
                .map(|b| b.num_rows())
                .sum()
        });
        report("  scanner only", &mut || {
            let path = json2arrow::Path::parse("$.data").unwrap();
            let range = json2arrow::Scanner::new(path).scan(&json).unwrap().unwrap();
            range.1 - range.0
        });
        report("  scanner only (byte at a time)", &mut || {
            let open = json.iter().position(|&b| b == b'[').unwrap();
            json2arrow::Brackets::new()
                .scalar(&json[open + 1..])
                .unwrap()
        });
    }
}
