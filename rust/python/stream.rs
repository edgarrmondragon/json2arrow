//! The reader returned by `decode`. pyo3-arrow's own class isn't used because it casts to
//! the schema a consumer requests, which links arrow-cast, and because most of its methods
//! return `arro3.core` objects, which would need that package at runtime.

use std::sync::Mutex;

use arrow_array::RecordBatchReader;
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use pyo3::exceptions::PyIOError;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use pyo3_arrow::error::PyArrowResult;
use pyo3_arrow::ffi::to_schema_pycapsule;

/// A stream of record batches, decoded as they're read. It can be consumed once.
#[pyclass(module = "json2arrow", name = "RecordBatchReader", frozen)]
pub struct Reader(Mutex<Option<Box<dyn RecordBatchReader + Send>>>);

impl Reader {
    pub fn new(reader: Box<dyn RecordBatchReader + Send>) -> Self {
        Self(Mutex::new(Some(reader)))
    }
}

fn closed() -> PyErr {
    PyIOError::new_err("Cannot read from closed stream")
}

#[pymethods]
impl Reader {
    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyArrowResult<Bound<'py, PyCapsule>> {
        let schema = self.0.lock().unwrap().as_ref().ok_or_else(closed)?.schema();
        to_schema_pycapsule(py, schema.as_ref())
    }

    /// Export the stream. `requested_schema` is ignored, as the PyCapsule interface allows:
    /// batches always have the schema given to `decode`.
    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = requested_schema;
        let reader = self.0.lock().unwrap().take().ok_or_else(closed)?;
        PyCapsule::new_with_value(py, FFI_ArrowArrayStream::new(reader), c"arrow_array_stream")
    }
}
