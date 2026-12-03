use std::fmt;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::PyErr;

#[derive(Debug)]
pub enum PKBoostError {
    ModelNotFitted,
    ModelNotInitialized,
    InvalidInput(String),
    TrainingFailed(String),
    PredictionFailed(String),
    SerializationFailed(String),
    DeserializationFailed(String),
    FileReadFailed(String),
    FileWriteFailed(String),
}

impl fmt::Display for PKBoostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PKBoostError::ModelNotFitted => write!(f, "Model not fitted. Call fit() or fit_initial() first."),
            PKBoostError::ModelNotInitialized => write!(f, "Model not initialized."),
            PKBoostError::InvalidInput(msg) => write!(f, "Invalid input: {}", msg),
            PKBoostError::TrainingFailed(msg) => write!(f, "Training failed: {}", msg),
            PKBoostError::PredictionFailed(msg) => write!(f, "Prediction failed: {}", msg),
            PKBoostError::SerializationFailed(msg) => write!(f, "Serialization failed: {}", msg),
            PKBoostError::DeserializationFailed(msg) => write!(f, "Deserialization failed: {}", msg),
            PKBoostError::FileReadFailed(msg) => write!(f, "Failed to read file: {}", msg),
            PKBoostError::FileWriteFailed(msg) => write!(f, "Failed to write file: {}", msg),
        }
    }
}

impl std::error::Error for PKBoostError {}

impl From<String> for PKBoostError {
    fn from(msg: String) -> Self {
        PKBoostError::TrainingFailed(msg)
    }
}

impl From<PKBoostError> for PyErr {
    fn from(err: PKBoostError) -> PyErr {
        match err {
            PKBoostError::ModelNotFitted | PKBoostError::ModelNotInitialized => {
                PyRuntimeError::new_err(err.to_string())
            }
            _ => PyValueError::new_err(err.to_string()),
        }
    }
}
