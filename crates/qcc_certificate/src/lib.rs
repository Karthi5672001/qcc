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
//!   [`exact::CertifiedDecoder`], which attaches a level-2 certificate to any
//!   [`qcc_decode::Decoder`] correction.
//! * [`dual`] attaches level-1 certificates from a feasible dual of the
//!   matching relaxation (weight cost interval and certified gap).
//! * [`harness`] provides level-3 statistical intervals and the record fault
//!   sweep; [`fault`] provides level-4 fault-event records and summaries.
//! * [`manifest`] parses the CLI `--certify` sidecar; [`queue`] is a
//!   deterministic decode queue for latency-tail and backlog experiments.
//! * [`spacetime`] wraps the class-aware repeated-round decoder and attaches
//!   level-2 class certificates with tie/ambiguity flags.
//! * [`campaign`] runs a seeded decoder-state fault-injection campaign
//!   (memory, message, stale data, control, queue timeout, interface) that
//!   emits level-4 fault events; [`budget`] composes logical risk, the fault
//!   rate upper bound and queue timeout rate into one union-bound budget.

pub mod budget;
pub mod campaign;
pub mod certificate;
pub mod dual;
pub mod exact;
pub mod fault;
pub mod harness;
pub mod manifest;
pub mod queue;
pub mod spacetime;

pub use budget::{FailureBudget, compose_failure_budget};
pub use campaign::{FaultCampaignConfig, FaultCampaignReport, run_fault_campaign};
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
pub use fault::{
    FAULT_EVENT_SIZE, FaultClass, FaultDetection, FaultError, FaultEvent, FaultImpact,
    FaultSummary, fault_events_from_record_sweep, wilson_interval,
};
pub use harness::{
    ClassInterval, CoverageReport, FaultSweep, INTERVAL_ENTRY_SIZE, INTERVAL_TABLE_HEADER_SIZE,
    INTERVAL_TABLE_MAGIC, INTERVAL_TABLE_VERSION, IntervalCertificate, IntervalSideTable,
    RecordFaultClass, SideTableError, coverage_experiment, interval_certificate_record,
    interval_certificate_record_with_table, record_fault_sweep, sampled_interval_certificate,
};
pub use manifest::{CertManifest, ManifestDecodePoint, parse_manifest};
pub use queue::{JobOutcome, QueueConfig, QueueReport, simulate_queue, simulate_queue_jobs};
pub use spacetime::{
    CssCertifiedDecision, CssSpacetimeCertifiedDecoder, SpacetimeCertifiedDecoder,
    flatten_detector_slices, spacetime_interval_record, spacetime_statistical_record,
};
