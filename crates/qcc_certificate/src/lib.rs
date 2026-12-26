//! Certificate-carrying decoder records (M11+).
//!
//! A decoder certificate is a small fixed-width record that accompanies a
//! correction and states what is known about it: a cost interval, a logical
//! class margin, optional statistical confidence, model/decoder identifiers,
//! integrity checksums, and a status. The certificate never changes the
//! correction; it only labels trust. Escalation (a separate decision) may
//! change the correction.
//!
//! * [`certificate`] defines the 48-byte hot record, its little-endian
//!   layout, invariants, fixed-point helpers, and CRC-32 integrity checks.
//! * [`exact`] enumerates all Pauli errors of small codes to compute exact
//!   logical-class probabilities, the exact ML class and margin, and
//!   [`exact::CertifiedDecoder`], which attaches such a certificate to any
//!   [`qcc_decode::Decoder`] correction.
//!
//! This is the C1–C4 slice of the certificate design: record, invariants,
//! residual/class certificates from exact enumeration. Dual bounds from
//! matching, statistical reliability intervals, fault-event records, and
//! escalation policies are future work.

pub mod certificate;
pub mod dual;
pub mod exact;
pub mod harness;
pub mod manifest;
pub mod queue;

pub use certificate::{
    CERT_SIZE, CERT_VERSION, Certificate, CertificateError, KNOWN_FLAGS, LEVEL_CLASS, LEVEL_DUAL,
    LEVEL_FAULT, LEVEL_RELIABILITY, LEVEL_RESIDUAL, STATUS_AMBIGUOUS, STATUS_BOUNDED, STATUS_FAULT,
    STATUS_OK, STATUS_OPTIMAL, STATUS_TIMEOUT, STATUS_UNVERIFIED, correction_crc, crc32, flags,
    from_q0_16, from_q16_16, q0_16, q16_16, syndrome_crc,
};
pub use dual::DualCertifiedDecoder;
pub use exact::{
    CertifiedDecoder, ExactSummary, MAX_EXACT_QUBITS, PauliChannel, exact_class_weights,
    logical_class,
};
pub use harness::{
    CoverageReport, FaultClass, FaultSweep, IntervalCertificate, coverage_experiment,
    record_fault_sweep, sampled_interval_certificate,
};
pub use manifest::{CertManifest, ManifestDecodePoint, parse_manifest};
pub use queue::{QueueConfig, QueueReport, simulate_queue};
