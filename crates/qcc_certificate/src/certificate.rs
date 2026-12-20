//! The 48-byte certificate hot record and its invariants.
//!
//! A certificate accompanies a decoder correction and states what is known
//! about it: the cost interval `[dual_bound, primal_cost]`, a class margin,
//! optional statistical confidence, model/decoder identifiers, integrity
//! checksums, and a status. The certificate never changes the correction.
//!
//! Field layout (little-endian, fixed width, 48 bytes total):
//!
//! | offset | field | type |
//! |---|---|---|
//! | 0 | version | u8 |
//! | 1 | level | u8 |
//! | 2 | status | u8 |
//! | 3 | decoder_id | u8 |
//! | 4 | flags | u16 |
//! | 6 | latency_cycles | u16 |
//! | 8 | block_id | u32 |
//! | 12 | round_id | u32 |
//! | 16 | primal_cost | i32 (Q16.16) |
//! | 20 | dual_bound | i32 (Q16.16) |
//! | 24 | class_margin | i32 (Q16.16) |
//! | 28 | confidence | u16 (Q0.16) |
//! | 30 | ess | u16 |
//! | 32 | model_id | u32 |
//! | 36 | syndrome_crc | u32 |
//! | 40 | correction_crc | u32 |
//! | 44 | parent_id | u32 |

use qcc_qec::PauliString;

/// Schema version understood by this crate.
pub const CERT_VERSION: u8 = 1;
/// Size of the serialized hot record.
pub const CERT_SIZE: usize = 48;

/// Certificate level: how much was established.
pub const LEVEL_RESIDUAL: u8 = 0;
/// Level 1: a dual bound was computed.
pub const LEVEL_DUAL: u8 = 1;
/// Level 2: class information (margin/intervals) was computed.
pub const LEVEL_CLASS: u8 = 2;
/// Level 3: statistical reliability information.
pub const LEVEL_RELIABILITY: u8 = 3;
/// Level 4: fault information from the decoder itself.
pub const LEVEL_FAULT: u8 = 4;

/// Status: unverified.
pub const STATUS_UNVERIFIED: u8 = 0;
/// Status: verified at the available level.
pub const STATUS_OK: u8 = 1;
/// Status: proved optimal (zero gap, residual valid).
pub const STATUS_OPTIMAL: u8 = 2;
/// Status: bounded (interval valid, gap may be nonzero).
pub const STATUS_BOUNDED: u8 = 3;
/// Status: class information is ambiguous.
pub const STATUS_AMBIGUOUS: u8 = 4;
/// Status: the deadline was missed.
pub const STATUS_TIMEOUT: u8 = 5;
/// Status: a decoder fault was detected.
pub const STATUS_FAULT: u8 = 6;

/// Bit flags stored in [`Certificate::flags`].
pub mod flags {
    /// The correction reproduces the syndrome.
    pub const RESIDUAL_OK: u16 = 1 << 0;
    /// The dual bound was feasible for the relaxation.
    pub const DUAL_FEASIBLE: u16 = 1 << 1;
    /// The gap was saturated (primal < dual is allowed for this record).
    pub const GAP_SATURATED: u16 = 1 << 2;
    /// The correction's logical class is not the best class.
    pub const CLASS_AMBIGUOUS: u16 = 1 << 3;
    /// The decode missed its deadline.
    pub const DEADLINE_MISS: u16 = 1 << 4;
    /// An escalation changed the correction.
    pub const ESCALATED: u16 = 1 << 5;
    /// Input was stale relative to the current frame.
    pub const STALE_INPUT: u16 = 1 << 6;
    /// A checksum did not match.
    pub const CHECKSUM_FAIL: u16 = 1 << 7;
    /// A decoder fault was detected.
    pub const FAULT_DETECTED: u16 = 1 << 8;
    /// A decoder fault occurred silently.
    pub const FAULT_SILENT: u16 = 1 << 9;
    /// The certificate's model does not match the runtime model.
    pub const MODEL_MISMATCH: u16 = 1 << 10;
}

/// All flags defined by this schema version.
pub const KNOWN_FLAGS: u16 = (1 << 11) - 1;

/// Errors from certificate construction, serialization, or validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CertificateError {
    /// Unknown schema version.
    UnsupportedVersion(u8),
    /// Unknown level value.
    UnknownLevel(u8),
    /// Unknown status value.
    UnknownStatus(u8),
    /// Flags outside [`KNOWN_FLAGS`].
    UnknownFlags(u16),
    /// Primal cost below the dual bound without saturation/fault.
    PrimalBelowDual { primal: i32, dual: i32 },
    /// `Optimal` status with a nonzero gap.
    OptimalGap { gap: i32 },
    /// `Optimal` status without a valid residual flag.
    OptimalWithoutResidual,
    /// Confidence set at a level below 3.
    ConfidenceBeforeLevel3 { level: u8, confidence: u16 },
    /// Latency exceeds the deadline without a timeout status.
    DeadlineExceeded { latency: u16, deadline: u16 },
    /// Syndrome checksum mismatch.
    SyndromeCrcMismatch { expected: u32, actual: u32 },
    /// Correction checksum mismatch.
    CorrectionCrcMismatch { expected: u32, actual: u32 },
    /// A field value was out of range.
    InvalidField(&'static str),
    /// Exact enumeration is limited to small codes.
    TooManyQubits { n: usize, limit: usize },
    /// The wrapped decoder failed.
    DecodeFailed(String),
}

impl std::fmt::Display for CertificateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CertificateError::UnsupportedVersion(v) => {
                write!(f, "unsupported certificate version {v}")
            }
            CertificateError::UnknownLevel(l) => write!(f, "unknown certificate level {l}"),
            CertificateError::UnknownStatus(s) => write!(f, "unknown certificate status {s}"),
            CertificateError::UnknownFlags(x) => write!(f, "unknown certificate flags {x:#x}"),
            CertificateError::PrimalBelowDual { primal, dual } => write!(
                f,
                "primal cost {primal} is below the dual bound {dual} without saturation or fault"
            ),
            CertificateError::OptimalGap { gap } => {
                write!(f, "optimal certificate has nonzero gap {gap}")
            }
            CertificateError::OptimalWithoutResidual => {
                write!(f, "optimal certificate lacks a valid residual")
            }
            CertificateError::ConfidenceBeforeLevel3 { level, confidence } => {
                write!(f, "confidence {confidence} is meaningless at level {level}")
            }
            CertificateError::DeadlineExceeded { latency, deadline } => write!(
                f,
                "latency {latency} exceeds deadline {deadline} without a timeout status"
            ),
            CertificateError::SyndromeCrcMismatch { expected, actual } => write!(
                f,
                "syndrome checksum mismatch (certificate {expected:#x}, data {actual:#x})"
            ),
            CertificateError::CorrectionCrcMismatch { expected, actual } => write!(
                f,
                "correction checksum mismatch (certificate {expected:#x}, data {actual:#x})"
            ),
            CertificateError::InvalidField(name) => write!(f, "invalid certificate field {name}"),
            CertificateError::TooManyQubits { n, limit } => {
                write!(
                    f,
                    "exact enumeration supports at most {limit} qubits, got {n}"
                )
            }
            CertificateError::DecodeFailed(msg) => write!(f, "decoder failed: {msg}"),
        }
    }
}

impl std::error::Error for CertificateError {}

/// The fixed-width certificate record. Exactly 48 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Certificate {
    pub version: u8,
    pub level: u8,
    pub status: u8,
    pub decoder_id: u8,
    pub flags: u16,
    pub latency_cycles: u16,
    pub block_id: u32,
    pub round_id: u32,
    pub primal_cost: i32,
    pub dual_bound: i32,
    pub class_margin: i32,
    pub confidence: u16,
    pub ess: u16,
    pub model_id: u32,
    pub syndrome_crc: u32,
    pub correction_crc: u32,
    pub parent_id: u32,
}

const _: () = assert!(std::mem::size_of::<Certificate>() == CERT_SIZE);

impl Certificate {
    /// A zeroed certificate with the current schema version.
    pub fn new() -> Self {
        Self {
            version: CERT_VERSION,
            ..Self::default()
        }
    }

    /// `primal_cost - dual_bound` (saturating).
    pub fn gap(&self) -> i32 {
        self.primal_cost.saturating_sub(self.dual_bound)
    }

    /// Explicit little-endian serialization into the 48-byte record.
    pub fn to_le_bytes(&self) -> [u8; CERT_SIZE] {
        let mut out = [0u8; CERT_SIZE];
        out[0] = self.version;
        out[1] = self.level;
        out[2] = self.status;
        out[3] = self.decoder_id;
        out[4..6].copy_from_slice(&self.flags.to_le_bytes());
        out[6..8].copy_from_slice(&self.latency_cycles.to_le_bytes());
        out[8..12].copy_from_slice(&self.block_id.to_le_bytes());
        out[12..16].copy_from_slice(&self.round_id.to_le_bytes());
        out[16..20].copy_from_slice(&self.primal_cost.to_le_bytes());
        out[20..24].copy_from_slice(&self.dual_bound.to_le_bytes());
        out[24..28].copy_from_slice(&self.class_margin.to_le_bytes());
        out[28..30].copy_from_slice(&self.confidence.to_le_bytes());
        out[30..32].copy_from_slice(&self.ess.to_le_bytes());
        out[32..36].copy_from_slice(&self.model_id.to_le_bytes());
        out[36..40].copy_from_slice(&self.syndrome_crc.to_le_bytes());
        out[40..44].copy_from_slice(&self.correction_crc.to_le_bytes());
        out[44..48].copy_from_slice(&self.parent_id.to_le_bytes());
        out
    }

    /// Decode the 48-byte little-endian record.
    pub fn from_le_bytes(bytes: &[u8; CERT_SIZE]) -> Self {
        let u16_at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]);
        let u32_at =
            |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        let i32_at =
            |i: usize| i32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        Self {
            version: bytes[0],
            level: bytes[1],
            status: bytes[2],
            decoder_id: bytes[3],
            flags: u16_at(4),
            latency_cycles: u16_at(6),
            block_id: u32_at(8),
            round_id: u32_at(12),
            primal_cost: i32_at(16),
            dual_bound: i32_at(20),
            class_margin: i32_at(24),
            confidence: u16_at(28),
            ess: u16_at(30),
            model_id: u32_at(32),
            syndrome_crc: u32_at(36),
            correction_crc: u32_at(40),
            parent_id: u32_at(44),
        }
    }

    /// Structural invariants of the record (does not check checksums, which
    /// need the syndrome and correction; see [`Certificate::check_integrity`]).
    pub fn validate(&self, deadline_cycles: u16) -> Result<(), CertificateError> {
        if self.version != CERT_VERSION {
            return Err(CertificateError::UnsupportedVersion(self.version));
        }
        if self.level > LEVEL_FAULT {
            return Err(CertificateError::UnknownLevel(self.level));
        }
        if self.status > STATUS_FAULT {
            return Err(CertificateError::UnknownStatus(self.status));
        }
        if self.flags & !KNOWN_FLAGS != 0 {
            return Err(CertificateError::UnknownFlags(self.flags));
        }
        let saturated = self.flags & flags::GAP_SATURATED != 0;
        let faulted = self.status == STATUS_FAULT;
        if self.primal_cost < self.dual_bound && !saturated && !faulted {
            return Err(CertificateError::PrimalBelowDual {
                primal: self.primal_cost,
                dual: self.dual_bound,
            });
        }
        if self.status == STATUS_OPTIMAL {
            if self.gap() != 0 {
                return Err(CertificateError::OptimalGap { gap: self.gap() });
            }
            if self.flags & flags::RESIDUAL_OK == 0 {
                return Err(CertificateError::OptimalWithoutResidual);
            }
        }
        if self.level < LEVEL_RELIABILITY && self.confidence != 0 {
            return Err(CertificateError::ConfidenceBeforeLevel3 {
                level: self.level,
                confidence: self.confidence,
            });
        }
        if self.latency_cycles > deadline_cycles && self.status != STATUS_TIMEOUT {
            return Err(CertificateError::DeadlineExceeded {
                latency: self.latency_cycles,
                deadline: deadline_cycles,
            });
        }
        Ok(())
    }

    /// Check the stored checksums against the syndrome and correction.
    pub fn check_integrity(
        &self,
        syndrome: &[bool],
        correction: &PauliString,
    ) -> Result<(), CertificateError> {
        let actual = syndrome_crc(syndrome);
        if self.syndrome_crc != actual {
            return Err(CertificateError::SyndromeCrcMismatch {
                expected: self.syndrome_crc,
                actual,
            });
        }
        let actual = correction_crc(correction);
        if self.correction_crc != actual {
            return Err(CertificateError::CorrectionCrcMismatch {
                expected: self.correction_crc,
                actual,
            });
        }
        Ok(())
    }
}

/// Encode a real number as a signed Q16.16 fixed-point value (saturating).
pub fn q16_16(x: f64) -> i32 {
    if x.is_nan() {
        return 0;
    }
    let scaled = (x * 65536.0).round();
    if scaled >= i32::MAX as f64 {
        i32::MAX
    } else if scaled <= i32::MIN as f64 {
        i32::MIN
    } else {
        scaled as i32
    }
}

/// Decode a signed Q16.16 fixed-point value.
pub fn from_q16_16(v: i32) -> f64 {
    v as f64 / 65536.0
}

/// Encode a real number in `[0, 1]` as an unsigned Q0.16 value (saturating).
pub fn q0_16(x: f64) -> u16 {
    if x.is_nan() {
        return 0;
    }
    let scaled = (x.clamp(0.0, 1.0) * 65535.0).round();
    scaled as u16
}

/// Decode an unsigned Q0.16 value.
pub fn from_q0_16(v: u16) -> f64 {
    v as f64 / 65535.0
}

/// CRC-32 (IEEE 802.3, reflected polynomial `0xEDB88320`).
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// CRC of a syndrome, packing bit `i` into bit `i % 8` of byte `i / 8`.
pub fn syndrome_crc(syndrome: &[bool]) -> u32 {
    let mut bytes = vec![0u8; syndrome.len().div_ceil(8)];
    for (i, &b) in syndrome.iter().enumerate() {
        if b {
            bytes[i / 8] |= 1 << (i % 8);
        }
    }
    crc32(&bytes)
}

/// CRC of a correction, packing (x, z) of qubit `q` as two bits.
pub fn correction_crc(correction: &PauliString) -> u32 {
    let n = correction.num_qubits();
    let mut bytes = vec![0u8; (2 * n).div_ceil(8)];
    for q in 0..n {
        let (x, z) = (correction.x(q), correction.z(q));
        for (offset, bit) in [(0usize, x), (1, z)] {
            if bit {
                let idx = 2 * q + offset;
                bytes[idx / 8] |= 1 << (idx % 8);
            }
        }
    }
    crc32(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Certificate {
        Certificate {
            version: CERT_VERSION,
            level: LEVEL_CLASS,
            status: STATUS_OK,
            decoder_id: 3,
            flags: flags::RESIDUAL_OK | flags::DUAL_FEASIBLE,
            latency_cycles: 12,
            block_id: 7,
            round_id: 42,
            primal_cost: q16_16(1.5),
            dual_bound: q16_16(0.5),
            class_margin: q16_16(2.25),
            confidence: 0,
            ess: 1000,
            model_id: 0xDEAD_BEEF,
            syndrome_crc: 0x1234_5678,
            correction_crc: 0x9ABC_DEF0,
            parent_id: 6,
        }
    }

    #[test]
    fn record_is_exactly_48_bytes_and_round_trips() {
        assert_eq!(std::mem::size_of::<Certificate>(), CERT_SIZE);
        let c = sample();
        let bytes = c.to_le_bytes();
        assert_eq!(bytes.len(), CERT_SIZE);
        assert_eq!(Certificate::from_le_bytes(&bytes), c);
        // Spot-check the documented layout.
        assert_eq!(bytes[0], CERT_VERSION);
        assert_eq!(bytes[1], LEVEL_CLASS);
        assert_eq!(bytes[2], STATUS_OK);
        assert_eq!(bytes[3], 3);
        assert_eq!(
            &bytes[4..6],
            &(flags::RESIDUAL_OK | flags::DUAL_FEASIBLE).to_le_bytes()
        );
        assert_eq!(&bytes[8..12], &7u32.to_le_bytes());
        assert_eq!(&bytes[44..48], &6u32.to_le_bytes());
        // Field offsets match the documented layout.
        assert_eq!(std::mem::offset_of!(Certificate, flags), 4);
        assert_eq!(std::mem::offset_of!(Certificate, block_id), 8);
        assert_eq!(std::mem::offset_of!(Certificate, primal_cost), 16);
        assert_eq!(std::mem::offset_of!(Certificate, confidence), 28);
        assert_eq!(std::mem::offset_of!(Certificate, parent_id), 44);
    }

    #[test]
    fn fixed_point_helpers_round_trip() {
        for x in [0.0, 0.5, -1.25, 2.25, 100.0] {
            assert!((from_q16_16(q16_16(x)) - x).abs() < 1e-4);
        }
        assert_eq!(q16_16(f64::NAN), 0);
        assert_eq!(q16_16(1e30), i32::MAX);
        assert_eq!(q16_16(-1e30), i32::MIN);
        assert_eq!(q0_16(0.0), 0);
        assert_eq!(q0_16(1.0), 65535);
        assert_eq!(q0_16(2.0), 65535);
        assert!((from_q0_16(q0_16(0.25)) - 0.25).abs() < 1e-4);
    }

    #[test]
    fn invariants_reject_malformed_records() {
        let deadline = 100;
        sample().validate(deadline).unwrap();

        let mut c = sample();
        c.version = 2;
        assert_eq!(
            c.validate(deadline),
            Err(CertificateError::UnsupportedVersion(2))
        );

        let mut c = sample();
        c.level = 9;
        assert_eq!(c.validate(deadline), Err(CertificateError::UnknownLevel(9)));

        let mut c = sample();
        c.status = 9;
        assert_eq!(
            c.validate(deadline),
            Err(CertificateError::UnknownStatus(9))
        );

        let mut c = sample();
        c.flags |= 1 << 15;
        assert!(matches!(
            c.validate(deadline),
            Err(CertificateError::UnknownFlags(_))
        ));

        let mut c = sample();
        c.primal_cost = q16_16(0.1);
        c.dual_bound = q16_16(0.2);
        assert!(matches!(
            c.validate(deadline),
            Err(CertificateError::PrimalBelowDual { .. })
        ));
        c.flags |= flags::GAP_SATURATED;
        c.validate(deadline).unwrap();
        c.flags &= !flags::GAP_SATURATED;
        c.status = STATUS_FAULT;
        c.validate(deadline).unwrap();

        let mut c = sample();
        c.status = STATUS_OPTIMAL;
        assert!(matches!(
            c.validate(deadline),
            Err(CertificateError::OptimalGap { .. })
        ));
        c.primal_cost = c.dual_bound;
        c.flags &= !flags::RESIDUAL_OK;
        assert_eq!(
            c.validate(deadline),
            Err(CertificateError::OptimalWithoutResidual)
        );
        c.flags |= flags::RESIDUAL_OK;
        c.validate(deadline).unwrap();

        let mut c = sample();
        c.level = LEVEL_DUAL;
        c.confidence = 123;
        assert!(matches!(
            c.validate(deadline),
            Err(CertificateError::ConfidenceBeforeLevel3 { .. })
        ));
        c.level = LEVEL_RELIABILITY;
        c.validate(deadline).unwrap();

        let mut c = sample();
        c.latency_cycles = 101;
        assert!(matches!(
            c.validate(deadline),
            Err(CertificateError::DeadlineExceeded { .. })
        ));
        c.status = STATUS_TIMEOUT;
        c.validate(deadline).unwrap();
    }

    #[test]
    fn integrity_checksums_detect_corruption() {
        let syndrome = [true, false, true, true, false, false, true];
        let correction = PauliString::parse("XIZYIII").unwrap();
        let mut c = Certificate::new();
        c.syndrome_crc = syndrome_crc(&syndrome);
        c.correction_crc = correction_crc(&correction);
        c.check_integrity(&syndrome, &correction).unwrap();

        let mut wrong = syndrome;
        wrong[2] = false;
        assert!(matches!(
            c.check_integrity(&wrong, &correction),
            Err(CertificateError::SyndromeCrcMismatch { .. })
        ));
        let other = PauliString::parse("XIZXIII").unwrap();
        assert!(matches!(
            c.check_integrity(&syndrome, &other),
            Err(CertificateError::CorrectionCrcMismatch { .. })
        ));
    }

    #[test]
    fn crc32_known_vector() {
        // IEEE CRC-32 of "123456789" is 0xCBF43926.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }
}
