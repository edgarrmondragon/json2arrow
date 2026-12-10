//! Python bindings: decode JSON bytes (or a stream of chunks) into an Arrow C stream.

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchReader, StringArray};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use json2arrow::{ArrayDecoder, ChunkReader};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyIterator};
use pyo3_arrow::{PyRecordBatchReader, PySchema};

/// Columns with the same string in every row, appended after the decoded ones. (For
/// values that live outside the array, such as the package a response is about.)
struct Constants(Vec<(String, String)>);

impl Constants {
    fn schema(&self, decoded: &SchemaRef) -> SchemaRef {
        let mut fields: Vec<_> = decoded.fields().iter().cloned().collect();
        for (name, _) in &self.0 {
            fields.push(Arc::new(Field::new(name, DataType::Utf8, false)));
        }
        Arc::new(Schema::new_with_metadata(
            fields,
            decoded.metadata().clone(),
        ))
    }

    fn apply(&self, batch: RecordBatch, schema: &SchemaRef) -> Result<RecordBatch, ArrowError> {
        if self.0.is_empty() {
            return Ok(batch);
        }
        let n = batch.num_rows();
        let mut columns = batch.columns().to_vec();
        for (_, value) in &self.0 {
            let column = StringArray::from_iter_values(std::iter::repeat_n(value, n));
            columns.push(Arc::new(column) as ArrayRef);
        }
        RecordBatch::try_new(schema.clone(), columns)
    }
}

/// Wraps a reader to append the constant columns to each batch.
struct WithConstants<R> {
    inner: R,
    constants: Constants,
    schema: SchemaRef,
}

impl<R: Iterator<Item = Result<RecordBatch, ArrowError>>> Iterator for WithConstants<R> {
    type Item = Result<RecordBatch, ArrowError>;
    fn next(&mut self) -> Option<Self::Item> {
        Some(
            self.inner
                .next()?
                .and_then(|b| self.constants.apply(b, &self.schema)),
        )
    }
}

impl<R: Iterator<Item = Result<RecordBatch, ArrowError>>> RecordBatchReader for WithConstants<R> {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

fn reader<I, B>(
    chunks: I,
    path: &str,
    schema: PySchema,
    batch_size: usize,
    constants: Option<Vec<(String, String)>>,
) -> PyResult<PyRecordBatchReader>
where
    I: Iterator<Item = Result<B, ArrowError>> + Send + 'static,
    B: AsRef<[u8]> + 'static,
{
    let decoded = schema.into_inner();
    let decoder = ArrayDecoder::new(path, decoded.clone(), batch_size)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let constants = Constants(constants.unwrap_or_default());
    let reader = WithConstants {
        schema: constants.schema(&decoded),
        inner: ChunkReader::new(chunks, decoder),
        constants,
    };
    Ok(PyRecordBatchReader::new(Box::new(reader)))
}

/// Decode the array at `path` in `data` (a whole JSON document) into record batches.
///
/// `data` is `bytes` or any buffer of bytes. `bytes` and read-only C-contiguous buffers
/// (a memoryview of `bytes`, an `mmap` opened with `ACCESS_READ`) are read in place, so
/// they must not change until decoding ends; other buffers, such as `bytearray`, are
/// copied.
///
/// `path` is `$`, then `.key` segments, then an optional `[*]` (`$.data[*]`), or a JSON
/// Pointer (`/data`). It must name an array. Each element becomes a row of `schema`;
/// keys not in the schema are ignored, and missing keys become nulls.
///
/// `constants` are `(name, value)` string columns appended to every row, for values that
/// live outside the array.
///
/// Decoding is lazy: batches of up to `batch_size` rows are produced as the consumer
/// reads them, without the GIL. Errors in the document (path not found, a value that
/// doesn't fit its type) are raised by the consumer when it reaches them; an invalid
/// `path` or `schema` raises `ValueError` here.
#[pyfunction]
#[pyo3(signature = (data, path, schema, *, batch_size = 8192, constants = None))]
fn decode(
    data: &Bound<PyAny>,
    path: &str,
    schema: PySchema,
    batch_size: usize,
    constants: Option<Vec<(String, String)>>,
) -> PyResult<PyRecordBatchReader> {
    // Hand the decoder 1 MiB at a time, so batches come out as they're decoded.
    const STEP: usize = 1 << 20;
    let data = Arc::new(Data::extract(data)?);
    let len = (*data).as_ref().len();
    let chunks = (0..len.div_ceil(STEP)).map(move |i| {
        Ok::<_, ArrowError>(Slice(data.clone(), i * STEP..((i + 1) * STEP).min(len)))
    });
    reader(chunks, path, schema, batch_size, constants)
}

/// Bytes to decode, from `bytes` or any object with the buffer protocol.
///
/// Decoding runs without the GIL, possibly while other Python code runs, so only buffers
/// that Python code can't change are read in place: `bytes`, and read-only C-contiguous
/// buffers (a memoryview of `bytes`, an `mmap` opened with `ACCESS_READ`). Anything else,
/// such as a `bytearray` or a strided memoryview, is copied.
enum Data {
    Bytes(PyBackedBytes),
    /// Read-only and C-contiguous, checked in `extract`.
    Shared(PyBuffer<u8>),
    Owned(Vec<u8>),
}

impl Data {
    fn extract(obj: &Bound<PyAny>) -> PyResult<Self> {
        if let Ok(bytes) = obj.cast::<PyBytes>() {
            return Ok(Data::Bytes(bytes.clone().into()));
        }
        let buffer = PyBuffer::<u8>::get(obj).map_err(|e| {
            let type_name = obj
                .get_type()
                .name()
                .map_or_else(|_| "?".to_string(), |n| n.to_string());
            PyTypeError::new_err(format!(
                "expected bytes or a buffer of bytes, not {type_name} ({e})"
            ))
        })?;
        if buffer.readonly() && buffer.as_slice_ptr().is_some() {
            Ok(Data::Shared(buffer))
        } else {
            Ok(Data::Owned(buffer.to_vec(obj.py())?))
        }
    }
}

impl AsRef<[u8]> for Data {
    fn as_ref(&self) -> &[u8] {
        match self {
            Data::Bytes(bytes) => bytes,
            // SAFETY: the buffer is C-contiguous (so `as_slice_ptr` is `Some`), stays exported
            // while `self` holds it, and is read-only, so Python code can't change it.
            Data::Shared(buffer) => unsafe { buffer.as_slice_ptr().unwrap().as_ref() },
            Data::Owned(bytes) => bytes,
        }
    }
}

struct Slice(Arc<Data>, std::ops::Range<usize>);

impl AsRef<[u8]> for Slice {
    fn as_ref(&self) -> &[u8] {
        &(*self.0).as_ref()[self.1.clone()]
    }
}

/// Like `decode`, but from consecutive pieces of the document, such as
/// `httpx.Response.iter_bytes()`, so it's decoded while it downloads and never held in
/// memory as a whole. Chunks are buffers, handled like `data` in `decode`, and may split
/// the document anywhere. An exception raised by
/// `chunks` is passed on to the consumer.
#[pyfunction]
#[pyo3(signature = (chunks, path, schema, *, batch_size = 8192, constants = None))]
fn decode_chunks(
    chunks: &Bound<PyAny>,
    path: &str,
    schema: PySchema,
    batch_size: usize,
    constants: Option<Vec<(String, String)>>,
) -> PyResult<PyRecordBatchReader> {
    let iter: Py<PyIterator> = chunks.try_iter()?.unbind();
    let chunks = std::iter::from_fn(move || {
        Python::attach(|py| match iter.bind(py).clone().next()? {
            Ok(chunk) => Some(Data::extract(&chunk).map_err(py_to_arrow)),
            Err(e) => Some(Err(py_to_arrow(e))),
        })
    });
    reader(chunks, path, schema, batch_size, constants)
}

fn py_to_arrow(e: PyErr) -> ArrowError {
    ArrowError::ExternalError(Box::new(e))
}

#[pymodule]
mod _native {
    #[pymodule_export]
    use super::{decode, decode_chunks};
}
