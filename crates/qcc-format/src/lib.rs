//! Lossless machine-readable serialization for qcc circuits (M6).
//!
//! Two complementary formats cover every operation in the arena IR —
//! including measurements, resets, barriers, and arbitrary nested
//! `if ... endif` regions:
//!
//! * **JSON** ([`to_json`], [`to_json_pretty`], [`from_json`]): human-readable
//!   canonical schema with shortest round-tripping float literals. Non-finite
//!   gate parameters are rejected (JSON has no NaN/Infinity literal).
//! * **Binary** ([`to_binary`], [`from_binary`]): compact deterministic
//!   little-endian format with a magic header (`QCCB`), version, dimensions,
//!   and explicitly tagged nodes. It preserves every `f64` bit pattern
//!   (including `-0.0` and non-finite values).
//!
//! Both decoders validate through the [`Circuit`] builder and run
//! [`Circuit::validate`], so malformed or out-of-range inputs fail with a
//! [`FormatError`] instead of constructing an invalid circuit.

pub mod binary;
pub mod json;

pub use binary::{from_binary, from_binary_reader, to_binary, write_binary};
pub use json::{from_json, from_json_reader, to_json, to_json_pretty, write_json};

use qcc_core::CircuitError;
use std::fmt;

/// Errors from encoding or decoding a lossless circuit.
#[derive(Clone, Debug, PartialEq)]
pub enum FormatError {
    /// JSON syntax error (message includes a byte offset).
    Json(String),
    /// JSON cannot represent a non-finite gate parameter.
    NonFiniteNumber(f64),
    /// JSON or binary schema/type error.
    Schema(String),
    /// Binary input has the wrong magic bytes.
    InvalidMagic,
    /// Binary input has an unsupported format version.
    UnsupportedVersion(u32),
    /// Binary input ended prematurely.
    Truncated,
    /// Binary input has extra bytes after the declared nodes.
    TrailingBytes,
    /// Binary input contains an unknown node tag.
    UnknownNodeTag(u8),
    /// Binary input contains an unknown gate-kind discriminant.
    UnknownGateKind(u16),
    /// JSON input names an unknown gate.
    UnknownGateName(String),
    /// An I/O error occurred while reading or writing a stream.
    Io(String),
    /// A circuit operation was rejected by the IR builder or validation.
    Circuit(CircuitError),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FormatError::Json(msg) => write!(f, "JSON error: {msg}"),
            FormatError::NonFiniteNumber(value) => {
                write!(f, "non-finite number cannot be encoded as JSON: {value}")
            }
            FormatError::Schema(msg) => write!(f, "schema error: {msg}"),
            FormatError::InvalidMagic => write!(f, "invalid qcc binary magic"),
            FormatError::UnsupportedVersion(v) => {
                write!(f, "unsupported qcc circuit format version {v}")
            }
            FormatError::Truncated => write!(f, "truncated qcc binary input"),
            FormatError::TrailingBytes => write!(f, "trailing bytes after qcc binary circuit"),
            FormatError::UnknownNodeTag(tag) => write!(f, "unknown binary node tag {tag:#x}"),
            FormatError::UnknownGateKind(kind) => {
                write!(f, "unknown binary gate kind {kind}")
            }
            FormatError::UnknownGateName(name) => write!(f, "unknown gate name `{name}`"),
            FormatError::Io(msg) => write!(f, "I/O error: {msg}"),
            FormatError::Circuit(e) => write!(f, "invalid circuit: {e}"),
        }
    }
}

impl std::error::Error for FormatError {}

impl From<CircuitError> for FormatError {
    fn from(e: CircuitError) -> Self {
        FormatError::Circuit(e)
    }
}
