//! Benchmarks tracked by CodSpeed in CI (`.github/workflows/codspeed.yml`).
//!
//! These watch json2arrow for regressions, on the small responses checked in under `data/`.
//! To compare it with other ways of decoding the same response, see `pypistats.rs`.
//!
//!   cargo bench --bench codspeed

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{ArrowError, DataType, Field, Fields, Schema, SchemaRef};
use divan::counter::BytesCount;
use divan::{Bencher, black_box};
use json2arrow::{ArrayDecoder, ChunkReader, Path, Scanner, decode_slice};

/// 174 KB, small flat rows: a string, a date and an integer.
const FLAT: &[u8] = include_bytes!("../data/requests-python_minor.json");
/// 306 KB, 194 large rows with nested structs, lists and long strings.
const NESTED: &[u8] = include_bytes!("../data/dummyjson/products.json");

/// The Python API's default.
const BATCH_SIZE: usize = 8192;
const CHUNK_SIZE: usize = 16 * 1024;

fn main() {
    divan::main();
}

fn flat_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("category", DataType::Utf8, true),
        Field::new("date", DataType::Date32, false),
        Field::new("downloads", DataType::UInt32, false),
    ]))
}

/// Some of a product's fields: the rest are skipped, as they would be by most callers.
fn nested_schema() -> SchemaRef {
    let float = |name: &str| Field::new(name, DataType::Float64, true);
    let string = |name: &str| Field::new(name, DataType::Utf8, true);
    let dimensions = Fields::from(vec![float("width"), float("height"), float("depth")]);
    let review = Fields::from(vec![
        Field::new("rating", DataType::Int64, true),
        string("comment"),
        string("date"),
        string("reviewerName"),
    ]);
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        string("title"),
        string("description"),
        float("price"),
        Field::new_list("tags", Field::new_list_field(DataType::Utf8, true), true),
        Field::new_struct("dimensions", dimensions, true),
        Field::new_list(
            "reviews",
            Field::new_list_field(DataType::Struct(review), true),
            true,
        ),
    ]))
}

/// A whole document in memory, flat rows.
#[divan::bench]
fn decode_flat(bencher: Bencher) {
    let schema = flat_schema();
    bencher
        .counter(BytesCount::of_slice(FLAT))
        .bench(|| decode_slice(black_box(FLAT), "$.data[*]", schema.clone(), BATCH_SIZE).unwrap());
}

/// A whole document in memory, nested rows.
#[divan::bench]
fn decode_nested(bencher: Bencher) {
    let schema = nested_schema();
    bencher.counter(BytesCount::of_slice(NESTED)).bench(|| {
        decode_slice(
            black_box(NESTED),
            "$.products[*]",
            schema.clone(),
            BATCH_SIZE,
        )
        .unwrap()
    });
}

/// The same document as `decode_flat`, arriving in chunks as from an HTTP response.
#[divan::bench]
fn decode_chunks(bencher: Bencher) {
    let schema = flat_schema();
    bencher.counter(BytesCount::of_slice(FLAT)).bench(|| {
        let chunks = black_box(FLAT).chunks(CHUNK_SIZE).map(Ok::<_, ArrowError>);
        let decoder = ArrayDecoder::new("$.data[*]", schema.clone(), BATCH_SIZE).unwrap();
        ChunkReader::new(chunks, decoder)
            .collect::<Result<Vec<RecordBatch>, _>>()
            .unwrap()
    });
}

/// Only finding the array's bytes: json2arrow's own code, without arrow-json. It's a few
/// percent of the decode time, so a regression here would hardly show in the others.
#[divan::bench]
fn scan(bencher: Bencher) {
    bencher.counter(BytesCount::of_slice(NESTED)).bench(|| {
        let path = Path::parse("$.products[*]").unwrap();
        Scanner::new(path).scan(black_box(NESTED)).unwrap().unwrap()
    });
}
