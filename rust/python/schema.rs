//! Minimal schema builders. pyo3-arrow's own classes aren't exported because most of their
//! methods return `arro3.core` objects, which would need that package at runtime.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{
    DECIMAL128_MAX_PRECISION, DataType, Field, FieldRef, Schema, SchemaRef, TimeUnit,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use pyo3_arrow::error::PyArrowResult;
use pyo3_arrow::ffi::to_schema_pycapsule;
use pyo3_arrow::{PyDataType, PyField, PySchema};

/// An Arrow data type.
#[pyclass(module = "json2arrow", name = "DataType", frozen)]
pub struct DataTypeBuilder(DataType);

#[pymethods]
impl DataTypeBuilder {
    /// Copy a type from any object with `__arrow_c_schema__`.
    #[staticmethod]
    fn from_arrow(input: PyDataType) -> Self {
        Self(input.into_inner())
    }

    #[staticmethod]
    fn bool() -> Self {
        Self(DataType::Boolean)
    }

    #[staticmethod]
    fn int8() -> Self {
        Self(DataType::Int8)
    }

    #[staticmethod]
    fn int16() -> Self {
        Self(DataType::Int16)
    }

    #[staticmethod]
    fn int32() -> Self {
        Self(DataType::Int32)
    }

    #[staticmethod]
    fn int64() -> Self {
        Self(DataType::Int64)
    }

    #[staticmethod]
    fn uint8() -> Self {
        Self(DataType::UInt8)
    }

    #[staticmethod]
    fn uint16() -> Self {
        Self(DataType::UInt16)
    }

    #[staticmethod]
    fn uint32() -> Self {
        Self(DataType::UInt32)
    }

    #[staticmethod]
    fn uint64() -> Self {
        Self(DataType::UInt64)
    }

    #[staticmethod]
    fn float16() -> Self {
        Self(DataType::Float16)
    }

    #[staticmethod]
    fn float32() -> Self {
        Self(DataType::Float32)
    }

    #[staticmethod]
    fn float64() -> Self {
        Self(DataType::Float64)
    }

    #[staticmethod]
    fn string() -> Self {
        Self(DataType::Utf8)
    }

    #[staticmethod]
    fn date32() -> Self {
        Self(DataType::Date32)
    }

    /// A decimal with `precision` digits (1 to 38), `scale` of them after the point.
    #[staticmethod]
    fn decimal128(precision: u8, scale: i8) -> PyResult<Self> {
        if !(1..=DECIMAL128_MAX_PRECISION).contains(&precision) {
            return Err(PyValueError::new_err(format!(
                "precision must be from 1 to {DECIMAL128_MAX_PRECISION}, not {precision}"
            )));
        }
        if i16::from(scale) > i16::from(precision) {
            return Err(PyValueError::new_err(format!(
                "scale {scale} is greater than precision {precision}"
            )));
        }
        Ok(Self(DataType::Decimal128(precision, scale)))
    }

    /// A timestamp in `unit` (`"s"`, `"ms"`, `"us"` or `"ns"`), in `timezone` if given.
    #[staticmethod]
    #[pyo3(signature = (unit, timezone = None))]
    fn timestamp(unit: &str, timezone: Option<String>) -> PyResult<Self> {
        let unit = match unit {
            "s" => TimeUnit::Second,
            "ms" => TimeUnit::Millisecond,
            "us" => TimeUnit::Microsecond,
            "ns" => TimeUnit::Nanosecond,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unit must be \"s\", \"ms\", \"us\" or \"ns\", not {unit:?}"
                )));
            }
        };
        Ok(Self(DataType::Timestamp(unit, timezone.map(Into::into))))
    }

    /// A list of `item`, a type or a `Field`. Items are nullable unless a (named) field
    /// says otherwise: a bare type has no nullability of its own, but imports as a field
    /// with an empty name and flags that depend on the library that exported it.
    #[staticmethod]
    fn list(item: PyField) -> Self {
        let item = item.into_inner();
        Self(DataType::List(if item.name().is_empty() {
            Arc::new(Field::new_list_field(item.data_type().clone(), true))
        } else {
            item
        }))
    }

    /// A struct of `fields`, given as for `Schema`.
    #[staticmethod]
    fn r#struct(fields: Vec<PyField>) -> Self {
        Self(DataType::Struct(
            fields.into_iter().map(PyField::into_inner).collect(),
        ))
    }

    /// Dictionary-encoded `value_type`, with integer `key_type` indices.
    #[staticmethod]
    fn dictionary(key_type: PyDataType, value_type: PyDataType) -> Self {
        Self(DataType::Dictionary(
            Box::new(key_type.into()),
            Box::new(value_type.into()),
        ))
    }

    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyArrowResult<Bound<'py, PyCapsule>> {
        to_schema_pycapsule(py, &self.0)
    }
}

/// A named, typed column. `type` is a `DataType` or any object with `__arrow_c_schema__`.
#[pyclass(module = "json2arrow", name = "Field", frozen)]
pub struct FieldBuilder(FieldRef);

#[pymethods]
impl FieldBuilder {
    #[new]
    #[pyo3(signature = (name, r#type, nullable = true, *, metadata = None))]
    fn new(
        name: String,
        r#type: PyDataType,
        nullable: bool,
        metadata: Option<HashMap<String, String>>,
    ) -> Self {
        let mut field = Field::new(name, r#type.into_inner(), nullable);
        if let Some(metadata) = metadata {
            field.set_metadata(metadata);
        }
        Self(Arc::new(field))
    }

    #[getter]
    fn name(&self) -> String {
        self.0.name().clone()
    }

    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyArrowResult<Bound<'py, PyCapsule>> {
        to_schema_pycapsule(py, self.0.as_ref())
    }
}

/// The columns to decode. `fields` are `Field`s or any objects with `__arrow_c_schema__`.
#[pyclass(module = "json2arrow", name = "Schema", frozen)]
pub struct SchemaBuilder(SchemaRef);

#[pymethods]
impl SchemaBuilder {
    #[new]
    #[pyo3(signature = (fields, *, metadata = None))]
    fn new(fields: Vec<PyField>, metadata: Option<HashMap<String, String>>) -> Self {
        let fields: Vec<_> = fields.into_iter().map(PyField::into_inner).collect();
        Self(Arc::new(Schema::new_with_metadata(
            fields,
            metadata.unwrap_or_default(),
        )))
    }

    /// Copy a schema from any object with `__arrow_c_schema__`.
    #[staticmethod]
    fn from_arrow(input: PySchema) -> Self {
        Self(input.into_inner())
    }

    /// The field names, in order.
    #[getter]
    fn names(&self) -> Vec<String> {
        self.0.fields().iter().map(|f| f.name().clone()).collect()
    }

    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyArrowResult<Bound<'py, PyCapsule>> {
        to_schema_pycapsule(py, self.0.as_ref())
    }
}
