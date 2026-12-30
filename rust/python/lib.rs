//! Python bindings: decode JSON bytes (or a stream of chunks) into an Arrow C stream.

mod schema;
mod stream;

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Date32Array, Float64Array, Int64Array, RecordBatch,
    RecordBatchReader, StringArray, TimestampMicrosecondArray, UInt32Array,
};
use arrow_schema::{ArrowError, Field, FieldRef, Schema, SchemaRef};
use arrow_select::take::take;
use json2arrow::{ArrayDecoder, ChunkReader};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBool, PyBytes, PyFloat, PyInt, PyIterator, PyString};
use pyo3_arrow::{PyArray, PySchema};

use stream::Reader;

/// Columns with the same value in every row, appended after the decoded ones. (For values
/// that live outside the array, such as the package a response is about.) Each value is a
/// one-row array, repeated to the length of each batch.
struct Constants(Vec<(FieldRef, ArrayRef)>);

/// Days from 0001-01-01 (`date.toordinal()` 1) to 1970-01-01.
const EPOCH_ORDINAL: i64 = 719_163;

impl Constants {
    /// Convert `(name, value)` pairs. A value is a one-row Arrow array (any object with
    /// `__arrow_c_array__`), which keeps its type and nullability, or a Python scalar,
    /// whose type is inferred and not nullable.
    fn extract(pairs: Option<Vec<(String, Bound<PyAny>)>>) -> PyResult<Self> {
        let mut constants = Vec::new();
        for (name, value) in pairs.unwrap_or_default() {
            let (field, array) = constant(&name, &value)?;
            constants.push((Arc::new(field), array));
        }
        Ok(Self(constants))
    }

    /// The decoded schema with the constant columns appended. A constant named like a
    /// schema field or another constant is an error: duplicate names are valid Arrow, but
    /// most consumers keep only one of the columns.
    fn schema(&self, decoded: &SchemaRef) -> PyResult<SchemaRef> {
        let mut fields: Vec<_> = decoded.fields().iter().cloned().collect();
        for (field, _) in &self.0 {
            if fields.iter().any(|f| f.name() == field.name()) {
                return Err(PyValueError::new_err(format!(
                    "constant {:?} has the same name as another column",
                    field.name()
                )));
            }
            fields.push(field.clone());
        }
        Ok(Arc::new(Schema::new_with_metadata(
            fields,
            decoded.metadata().clone(),
        )))
    }

    fn apply(&self, batch: RecordBatch, schema: &SchemaRef) -> Result<RecordBatch, ArrowError> {
        if self.0.is_empty() {
            return Ok(batch);
        }
        let n = batch.num_rows();
        let zeros = UInt32Array::from(vec![0; n]);
        let mut columns = batch.columns().to_vec();
        for (_, value) in &self.0 {
            columns.push(take(value, &zeros, None)?);
        }
        RecordBatch::try_new(schema.clone(), columns)
    }
}

/// One constant column: its field and its value as a one-row array.
fn constant(name: &str, value: &Bound<PyAny>) -> PyResult<(Field, ArrayRef)> {
    let py = value.py();
    let scalar = |array: ArrayRef| {
        let field = Field::new(name, array.data_type().clone(), false);
        Ok((field, array))
    };
    // Checked before the scalars: pyo3-arrow would also read a `bytes` value as an array
    if value.hasattr(intern!(py, "__arrow_c_array__"))? {
        let (array, field) = value.extract::<PyArray>()?.into_inner();
        if array.len() != 1 {
            return Err(PyValueError::new_err(format!(
                "constant {name:?} must be a one-row array, not {} rows",
                array.len()
            )));
        }
        return Ok((field.as_ref().clone().with_name(name), array));
    }
    // `bool` before `int`, which it subclasses
    if let Ok(b) = value.cast::<PyBool>() {
        return scalar(Arc::new(BooleanArray::from(vec![b.is_true()])));
    }
    if value.is_instance_of::<PyInt>() {
        return scalar(Arc::new(Int64Array::from(vec![value.extract::<i64>()?])));
    }
    if value.is_instance_of::<PyFloat>() {
        return scalar(Arc::new(Float64Array::from(vec![value.extract::<f64>()?])));
    }
    if let Ok(s) = value.cast::<PyString>() {
        return scalar(Arc::new(StringArray::from(vec![s.to_str()?])));
    }
    if let Ok(b) = value.cast::<PyBytes>() {
        return scalar(Arc::new(BinaryArray::from_vec(vec![b.as_bytes()])));
    }
    // The limited API has no datetime types, so these go through the `datetime` module
    let datetime = py.import(intern!(py, "datetime"))?;
    // `datetime` before `date`, which it subclasses
    if value.is_instance(&datetime.getattr(intern!(py, "datetime"))?)? {
        let aware = !value.getattr(intern!(py, "tzinfo"))?.is_none();
        let wall = if aware {
            let utc = datetime
                .getattr(intern!(py, "timezone"))?
                .getattr(intern!(py, "utc"))?;
            value.call_method1(intern!(py, "astimezone"), (utc,))?
        } else {
            value.clone()
        };
        let attr = |n: &Bound<PyString>| wall.getattr(n)?.extract::<i64>();
        let ordinal: i64 = wall.call_method0(intern!(py, "toordinal"))?.extract()?;
        let seconds = (ordinal - EPOCH_ORDINAL) * 86_400
            + attr(intern!(py, "hour"))? * 3_600
            + attr(intern!(py, "minute"))? * 60
            + attr(intern!(py, "second"))?;
        let micros = seconds * 1_000_000 + attr(intern!(py, "microsecond"))?;
        let array = TimestampMicrosecondArray::from(vec![micros]);
        let array = if aware {
            array.with_timezone("UTC")
        } else {
            array
        };
        return scalar(Arc::new(array));
    }
    if value.is_instance(&datetime.getattr(intern!(py, "date"))?)? {
        let ordinal: i64 = value.call_method0(intern!(py, "toordinal"))?.extract()?;
        let days = i32::try_from(ordinal - EPOCH_ORDINAL).expect("dates span ±3.7M days");
        return scalar(Arc::new(Date32Array::from(vec![days])));
    }
    let type_name = value.get_type().name()?;
    Err(PyTypeError::new_err(format!(
        "constant {name:?} must be str, int, float, bool, bytes, date, datetime or a \
         one-row Arrow array, not {type_name}"
    )))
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
    constants: Constants,
) -> PyResult<Reader>
where
    I: Iterator<Item = Result<B, ArrowError>> + Send + 'static,
    B: AsRef<[u8]> + 'static,
{
    let decoded = schema.into_inner();
    let decoder = ArrayDecoder::new(path, decoded.clone(), batch_size)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let reader = WithConstants {
        schema: constants.schema(&decoded)?,
        inner: ChunkReader::new(chunks, decoder),
        constants,
    };
    Ok(Reader::new(Box::new(reader)))
}

/// Decode the array at `path` in `data` (a whole JSON document) into record batches.
///
/// `data` is `bytes` or any buffer of bytes. `bytes` and read-only C-contiguous buffers
/// (a memoryview of `bytes`, an `mmap` opened with `ACCESS_READ`) are read in place, so
/// they must not change until decoding ends; other buffers, such as `bytearray`, are
/// copied.
///
/// `path` names an array, as a JSON Pointer (`/data`, `""` for the root) or as `$`,
/// `.key` segments and an optional `[*]` (`$.data[*]`). It can't index into arrays. Each element becomes a row of `schema`;
/// keys not in the schema are ignored, and missing keys become nulls.
///
/// `constants` are `(name, value)` columns appended to every row, for values that live
/// outside the array. A value is a Python scalar, whose type is inferred and not nullable
/// (`str` → `string`, `int` → `int64`, `float` → `float64`, `bool`, `bytes` → `binary`,
/// `date` → `date32`, `datetime` → `timestamp[us]`, in UTC if it's aware), or a one-row
/// Arrow array (`__arrow_c_array__`) of any type, which keeps its type and nullability:
/// `na.c_array([7], na.uint32())`. Names must differ from the schema's fields and each
/// other.
///
/// Decoding is lazy: batches of up to `batch_size` rows are produced as the consumer
/// reads them, without the GIL. Errors in the document (path not found, a value that
/// doesn't fit its type) are raised by the consumer when it reaches them; an invalid
/// `path`, `schema`, `batch_size` (below 1) or `constants` raises `ValueError` here, and
/// a constant of an unsupported type raises `TypeError`.
#[pyfunction]
#[pyo3(signature = (data, path, schema, *, batch_size = 8192, constants = None))]
fn decode(
    data: &Bound<PyAny>,
    path: &str,
    schema: PySchema,
    batch_size: usize,
    constants: Option<Vec<(String, Bound<PyAny>)>>,
) -> PyResult<Reader> {
    let constants = Constants::extract(constants)?;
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
    constants: Option<Vec<(String, Bound<PyAny>)>>,
) -> PyResult<Reader> {
    let constants = Constants::extract(constants)?;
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

    #[pymodule_export]
    use super::schema::{DataTypeBuilder, FieldBuilder, SchemaBuilder};

    #[pymodule_export]
    use super::stream::Reader;
}
