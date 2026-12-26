//! Level-4 fault events: fixed 32-byte records for classical decoder faults.
//!
//! A fault event records one classical fault affecting the decoding stack:
//! where it happened (record memory, message passing, stale data, control,
//! timeout, interface), whether it was detected or silent, and its impact
//! (none, corrected, or a wrong logical decision). Event records are
//! independent of the 48-byte certificate record and can be logged alongside
//! it.
//!
//! Layout (little-endian, 32 bytes):
//!
//! | offset | field | type |
//! |---|---|---|
//! | 0 | event_id | u64 |
//! | 8 | round_id | u32 |
//! | 12 | fault_class | u8 |
//! | 13 | location | u8 |
//! | 14 | detection | u8 |
//! | 15 | impact | u8 |
//! | 16 | latency_delta | u16 |
//! | 18 | reserved | u16 |
//! | 20 | gap_before | i32 (Q16.16) |
//! | 24 | gap_after | i32 (Q16.16) |
//! | 28 | syndrome_crc | u32 |

use crate::certificate::Certificate;
use qcc_qec::PauliString;
use std::fmt;

/// Size of a serialized fault-event record.
pub const FAULT_EVENT_SIZE: usize = 32;

/// Class of classical fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum FaultClass {
    /// Bit flip or corruption in decoder/record memory.
    #[default]
    Memory = 0,
    /// Corrupted belief-propagation messages or LLRs.
    Message = 1,
    /// Stale syndrome/correction data from an earlier round.
    StaleData = 2,
    /// Control/FSM corruption.
    Control = 3,
    /// Missed deadline / timeout.
    Timeout = 4,
    /// Transport or interface corruption.
    Interface = 5,
}

impl FaultClass {
    /// All fault classes in discriminant order.
    pub const ALL: [FaultClass; 6] = [
        FaultClass::Memory,
        FaultClass::Message,
        FaultClass::StaleData,
        FaultClass::Control,
        FaultClass::Timeout,
        FaultClass::Interface,
    ];

    /// Decode a discriminant.
    pub fn from_u8(value: u8) -> Option<Self> {
        Self::ALL.get(value as usize).copied()
    }

    /// Discriminant value.
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            FaultClass::Memory => "memory",
            FaultClass::Message => "message",
            FaultClass::StaleData => "stale_data",
            FaultClass::Control => "control",
            FaultClass::Timeout => "timeout",
            FaultClass::Interface => "interface",
        }
    }
}

/// Whether the fault was detected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum FaultDetection {
    /// Caught by an invariant, checksum, timeout check, or other mechanism.
    #[default]
    Detected = 0,
    /// Not detected; the corrupted output was accepted.
    Silent = 1,
}

impl FaultDetection {
    /// Decode a discriminant.
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(FaultDetection::Detected),
            1 => Some(FaultDetection::Silent),
            _ => None,
        }
    }

    /// Discriminant value.
    pub fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Effect of the fault on the decoder decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum FaultImpact {
    /// No effect on the committed decision (caught, masked, or harmless).
    #[default]
    None = 0,
    /// The fault changed something but the outcome was corrected.
    Corrected = 1,
    /// The fault silently corrupted a decision-relevant output.
    Logical = 2,
}

impl FaultImpact {
    /// Decode a discriminant.
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(FaultImpact::None),
            1 => Some(FaultImpact::Corrected),
            2 => Some(FaultImpact::Logical),
            _ => None,
        }
    }

    /// Discriminant value.
    pub fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Errors from fault-event construction or decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FaultError {
    /// Unknown fault-class discriminant.
    UnknownFaultClass(u8),
    /// Unknown detection discriminant.
    UnknownDetection(u8),
    /// Unknown impact discriminant.
    UnknownImpact(u8),
}

impl fmt::Display for FaultError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FaultError::UnknownFaultClass(v) => write!(f, "unknown fault class {v}"),
            FaultError::UnknownDetection(v) => write!(f, "unknown fault detection {v}"),
            FaultError::UnknownImpact(v) => write!(f, "unknown fault impact {v}"),
        }
    }
}

impl std::error::Error for FaultError {}

/// Fixed-width 32-byte fault-event record.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FaultEvent {
    /// Monotone event identifier.
    pub event_id: u64,
    /// Syndrome round in which the fault occurred.
    pub round_id: u32,
    /// Fault class.
    pub fault_class: FaultClass,
    /// Location within the decoder pipeline / memory region.
    pub location: u8,
    /// Detection status.
    pub detection: FaultDetection,
    /// Impact on the decision.
    pub impact: FaultImpact,
    /// Additional latency caused by the fault, in cycles.
    pub latency_delta: u16,
    /// Reserved (alignment).
    pub reserved: u16,
    /// Certificate gap before the fault, Q16.16.
    pub gap_before: i32,
    /// Certificate gap after the fault (or after rejection), Q16.16.
    pub gap_after: i32,
    /// CRC of the syndrome the fault applies to.
    pub syndrome_crc: u32,
}

const _: () = assert!(std::mem::size_of::<FaultEvent>() == FAULT_EVENT_SIZE);

impl FaultEvent {
    /// Serialize explicitly as 32 little-endian bytes.
    pub fn to_le_bytes(&self) -> [u8; FAULT_EVENT_SIZE] {
        let mut out = [0u8; FAULT_EVENT_SIZE];
        out[0..8].copy_from_slice(&self.event_id.to_le_bytes());
        out[8..12].copy_from_slice(&self.round_id.to_le_bytes());
        out[12] = self.fault_class.as_u8();
        out[13] = self.location;
        out[14] = self.detection.as_u8();
        out[15] = self.impact.as_u8();
        out[16..18].copy_from_slice(&self.latency_delta.to_le_bytes());
        out[18..20].copy_from_slice(&self.reserved.to_le_bytes());
        out[20..24].copy_from_slice(&self.gap_before.to_le_bytes());
        out[24..28].copy_from_slice(&self.gap_after.to_le_bytes());
        out[28..32].copy_from_slice(&self.syndrome_crc.to_le_bytes());
        out
    }

    /// Decode a 32-byte little-endian record, rejecting unknown enums.
    pub fn try_from_le_bytes(bytes: &[u8; FAULT_EVENT_SIZE]) -> Result<Self, FaultError> {
        let u16_at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]);
        let u32_at =
            |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        let i32_at =
            |i: usize| i32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        let event_id = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let fault_class =
            FaultClass::from_u8(bytes[12]).ok_or(FaultError::UnknownFaultClass(bytes[12]))?;
        let detection =
            FaultDetection::from_u8(bytes[14]).ok_or(FaultError::UnknownDetection(bytes[14]))?;
        let impact = FaultImpact::from_u8(bytes[15]).ok_or(FaultError::UnknownImpact(bytes[15]))?;
        Ok(Self {
            event_id,
            round_id: u32_at(8),
            fault_class,
            location: bytes[13],
            detection,
            impact,
            latency_delta: u16_at(16),
            reserved: u16_at(18),
            gap_before: i32_at(20),
            gap_after: i32_at(24),
            syndrome_crc: u32_at(28),
        })
    }

    /// Validate the record. All enum fields are typed, so this currently
    /// only checks that the serialized enum discriminants round-trip.
    pub fn validate(&self) -> Result<(), FaultError> {
        if FaultClass::from_u8(self.fault_class.as_u8()).is_none() {
            return Err(FaultError::UnknownFaultClass(self.fault_class.as_u8()));
        }
        if FaultDetection::from_u8(self.detection.as_u8()).is_none() {
            return Err(FaultError::UnknownDetection(self.detection.as_u8()));
        }
        if FaultImpact::from_u8(self.impact.as_u8()).is_none() {
            return Err(FaultError::UnknownImpact(self.impact.as_u8()));
        }
        Ok(())
    }
}

fn decision_relevant_change(original: &Certificate, mutated: &Certificate) -> bool {
    original.level != mutated.level
        || original.status != mutated.status
        || original.flags != mutated.flags
        || original.decoder_id != mutated.decoder_id
        || original.primal_cost != mutated.primal_cost
        || original.dual_bound != mutated.dual_bound
        || original.class_margin != mutated.class_margin
        || original.confidence != mutated.confidence
        || original.ess != mutated.ess
        || original.model_id != mutated.model_id
}

/// Turn a single-bit corruption sweep of the 48-byte certificate record into
/// a [`FaultEvent`] log.
///
/// Bit 0 of every byte of the serialized record is flipped; the detection
/// verdict comes from [`crate::harness::record_fault_sweep`]. Every event is
/// `FaultClass::Memory` (record memory), with `location` = byte offset.
/// Detected corruptions have `FaultImpact::None` (rejected before use).
/// Silent corruptions have `FaultImpact::Logical` if a decision-relevant
/// certificate field changed (status, level, flags, cost bounds, margin,
/// confidence, ESS, decoder/model ids), otherwise `FaultImpact::None`.
pub fn fault_events_from_record_sweep(
    cert: &Certificate,
    syndrome: &[bool],
    correction: &PauliString,
    deadline_cycles: u16,
    round_id: u32,
) -> Vec<FaultEvent> {
    let sweep = crate::harness::record_fault_sweep(cert, syndrome, correction, deadline_cycles);
    let original = cert.to_le_bytes();
    let mut events = Vec::with_capacity(sweep.outcomes.len());
    for (offset, bit, verdict) in sweep.outcomes {
        let mut bytes = original;
        bytes[offset] ^= 1 << bit;
        let mutated = Certificate::from_le_bytes(&bytes);
        let (detection, impact, gap_after) = match verdict {
            crate::harness::RecordFaultClass::Detected => {
                (FaultDetection::Detected, FaultImpact::None, cert.gap())
            }
            crate::harness::RecordFaultClass::Silent => {
                let impact = if decision_relevant_change(cert, &mutated) {
                    FaultImpact::Logical
                } else {
                    FaultImpact::None
                };
                (FaultDetection::Silent, impact, mutated.gap())
            }
        };
        events.push(FaultEvent {
            event_id: offset as u64,
            round_id,
            fault_class: FaultClass::Memory,
            location: offset as u8,
            detection,
            impact,
            latency_delta: 0,
            reserved: 0,
            gap_before: cert.gap(),
            gap_after,
            syndrome_crc: cert.syndrome_crc,
        });
    }
    events
}

/// Aggregate counts of a fault-event log.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FaultSummary {
    /// Total number of events.
    pub total: usize,
    /// Number of detected events.
    pub detected: usize,
    /// Number of silent events.
    pub silent: usize,
    /// Counts per fault class, indexed by `FaultClass::as_u8`.
    pub by_class: [usize; 6],
    /// Events with `Impact::None`.
    pub impact_none: usize,
    /// Events with `Impact::Corrected`.
    pub impact_corrected: usize,
    /// Events with `Impact::Logical`.
    pub impact_logical: usize,
    /// Silent events with `Impact::Logical`.
    pub silent_logical: usize,
}

impl FaultSummary {
    /// Summarize a list of fault events.
    pub fn from_events(events: &[FaultEvent]) -> Self {
        let mut out = Self::default();
        for event in events {
            out.total += 1;
            out.by_class[event.fault_class.as_u8() as usize] += 1;
            match event.detection {
                FaultDetection::Detected => out.detected += 1,
                FaultDetection::Silent => out.silent += 1,
            }
            match event.impact {
                FaultImpact::None => out.impact_none += 1,
                FaultImpact::Corrected => out.impact_corrected += 1,
                FaultImpact::Logical => out.impact_logical += 1,
            }
            if event.detection == FaultDetection::Silent && event.impact == FaultImpact::Logical {
                out.silent_logical += 1;
            }
        }
        out
    }

    /// Wilson 95% score interval for the fraction of silent faults.
    pub fn silent_rate_interval(&self) -> Option<(f64, f64)> {
        (self.total > 0).then(|| wilson_interval(self.silent, self.total, 1.96))
    }

    /// Wilson 95% score interval for the fraction of silent logical-impact
    /// faults among all events.
    pub fn silent_logical_rate_interval(&self) -> Option<(f64, f64)> {
        (self.total > 0).then(|| wilson_interval(self.silent_logical, self.total, 1.96))
    }
}

/// Wilson score interval for a binomial proportion `successes / trials`.
pub fn wilson_interval(successes: usize, trials: usize, z: f64) -> (f64, f64) {
    if trials == 0 {
        return (0.0, 1.0);
    }
    let n = trials as f64;
    let p = successes as f64 / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = z * ((p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt()) / denom;
    ((center - half).max(0.0), (center + half).min(1.0))
}
