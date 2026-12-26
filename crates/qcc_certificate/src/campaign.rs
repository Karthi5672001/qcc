//! Seeded decoder-state fault-injection campaign.
//!
//! Extends the level-4 record sweep to a small simulated decoding pipeline.
//! Each round samples a reference error, computes the fault-free decision and
//! certificate, and then injects one fault of every [`FaultClass`] at a
//! seeded location. Detection and impact are decided by the pipeline's own
//! checks, not hand-labelled:
//!
//! * **Memory** — a logical-class bit in the decoder's internal decision
//!   register flips. No syndrome bit or record checksum changes, so the fault
//!   is silent; the committed class changes, so the impact is logical.
//! * **Message** — a bit of the correction travelling from decoder to
//!   controller flips. The controller verifies that the received correction
//!   reproduces the syndrome; a mismatch is detected and nothing is committed
//!   (a syndrome-preserving flip would be silent and logical).
//! * **StaleData** — the previous round's certificate and correction are
//!   presented as current. Certificate integrity against the current
//!   syndrome rejects the mismatch (`SyndromeCrcMismatch`); if the integrity
//!   check passes the stale correction is accepted.
//! * **Control** — the controller's commit gate drops the correction, so the
//!   post-commit residual check sees a syndrome mismatch unless the syndrome
//!   was already zero.
//! * **Timeout** — a service-time spike is injected into that round's job and
//!   simulated with the deterministic FIFO queue (`simulate_queue_jobs`);
//!   a missed deadline is detected and the controller declines to commit.
//! * **Interface** — the 48-byte certificate record is corrupted byte by byte
//!   with [`fault_events_from_record_sweep`] and logged with
//!   [`FaultClass::Interface`] (its detection/impact classification is the
//!   sweep's).
//!
//! All randomness comes from the caller's seeded RNG, so a campaign is
//! deterministic for a given code, configuration and seed.

use crate::certificate::{Certificate, CertificateError, q16_16};
use crate::dual::DualCertifiedDecoder;
use crate::exact::logical_class;
use crate::fault::{
    FaultClass, FaultDetection, FaultEvent, FaultImpact, FaultSummary,
    fault_events_from_record_sweep,
};
use crate::queue::{QueueConfig, QueueReport, simulate_queue_jobs};
use qcc_decode::{DecoderGraph, ErrorType, GreedyMatchingDecoder, syndrome_of};
use qcc_qec::{PauliString, StabilizerCode};
use rand::Rng;

/// Configuration for [`run_fault_campaign`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultCampaignConfig {
    /// Number of syndrome rounds simulated (> 0).
    pub rounds: usize,
    /// Controller deadline per round, in cycles.
    pub deadline_cycles: u16,
    /// Fault-free decode service time in cycles.
    pub service_base_cycles: u32,
    /// Additional service cycles per set syndrome bit.
    pub service_per_bit_cycles: u32,
    /// Syndrome-round arrival interval in cycles (> 0).
    pub arrival_interval: u32,
    /// Cycles added to the round's service time for the timeout injection (> 0).
    pub timeout_extra_cycles: u32,
}

impl Default for FaultCampaignConfig {
    fn default() -> Self {
        Self {
            rounds: 24,
            deadline_cycles: 250,
            service_base_cycles: 4,
            service_per_bit_cycles: 1,
            arrival_interval: 12,
            timeout_extra_cycles: 400,
        }
    }
}

impl FaultCampaignConfig {
    /// Check that the configuration can run a campaign.
    pub fn validate(&self) -> Result<(), CertificateError> {
        if self.rounds == 0 {
            return Err(CertificateError::InvalidField("rounds"));
        }
        if self.arrival_interval == 0 {
            return Err(CertificateError::InvalidField("arrival_interval"));
        }
        if self.timeout_extra_cycles == 0 {
            return Err(CertificateError::InvalidField("timeout_extra_cycles"));
        }
        Ok(())
    }
}

/// Result of a seeded decoder-state fault campaign.
#[derive(Clone, Debug)]
pub struct FaultCampaignReport {
    /// Fault events in creation order, with monotone `event_id`s.
    pub events: Vec<FaultEvent>,
    /// Aggregate counts and Wilson intervals over `events`.
    pub summary: FaultSummary,
    /// Queue report for the fault-free service times of the campaign rounds.
    pub queue: QueueReport,
}

struct RoundData {
    syndrome: Vec<bool>,
    correction: PauliString,
    cert: Certificate,
    class: u32,
}

struct GapOracle {
    code: StabilizerCode,
    graph: DecoderGraph,
}

impl GapOracle {
    fn new(code: &StabilizerCode) -> Result<Self, CertificateError> {
        let graph = DecoderGraph::from_css(code, ErrorType::X)
            .map_err(|e| CertificateError::DecodeFailed(e.to_string()))?;
        Ok(Self {
            code: code.clone(),
            graph,
        })
    }

    /// Certified gap (Q16.16) of an arbitrary syndrome-valid correction.
    fn gap_q16(&self, correction: &PauliString) -> i32 {
        let syndrome = syndrome_of(&self.code, correction);
        match self.graph.dual_lower_bound(&syndrome) {
            Ok(lower) => q16_16(correction.weight() as f64) - q16_16(lower),
            Err(_) => 0,
        }
    }
}

fn push_event(events: &mut Vec<FaultEvent>, mut event: FaultEvent) {
    event.event_id = events.len() as u64;
    events.push(event);
}

/// Run a seeded fault campaign on `code` (must be graphlike CSS for the
/// greedy matching decoder, with at least one logical qubit).
pub fn run_fault_campaign(
    code: &StabilizerCode,
    config: &FaultCampaignConfig,
    rng: &mut impl Rng,
) -> Result<FaultCampaignReport, CertificateError> {
    config.validate()?;
    let n = code.n();
    let m = code.stabilizers().len();
    let k = code.k();
    if k == 0 {
        return Err(CertificateError::InvalidField("code has no logical qubits"));
    }
    let inner = GreedyMatchingDecoder::new(code)
        .map_err(|e| CertificateError::DecodeFailed(e.to_string()))?;
    let decoder = DualCertifiedDecoder::new(code, ErrorType::X, vec![1; n], inner, 1)?;
    let gap_oracle = GapOracle::new(code)?;

    // One single-qubit X operator per qubit, used to flip one correction bit.
    let x_ops: Vec<PauliString> = (0..n)
        .map(|q| {
            let mut e = PauliString::identity(n);
            e.set_label(q, 'X').expect("qubit index is valid");
            e
        })
        .collect();

    // Fault-free decisions for every round.
    let mut rounds: Vec<RoundData> = Vec::with_capacity(config.rounds);
    for _ in 0..config.rounds {
        let weight = 1 + rng.random_range(0..2usize);
        let mut err = PauliString::identity(n);
        let mut chosen: Vec<usize> = Vec::with_capacity(weight);
        while chosen.len() < weight {
            let q = rng.random_range(0..n);
            if !chosen.contains(&q) {
                chosen.push(q);
                err.set_label(q, 'X').expect("qubit index is valid");
            }
        }
        let syndrome = syndrome_of(code, &err);
        let (correction, cert) = decoder.decode_certified(&syndrome, config.deadline_cycles)?;
        let class = logical_class(code, &correction);
        rounds.push(RoundData {
            syndrome,
            correction,
            cert,
            class,
        });
    }

    let service_for = |syndrome: &[bool]| -> u32 {
        let weight = syndrome.iter().filter(|&&b| b).count() as u32;
        config.service_base_cycles + config.service_per_bit_cycles * weight
    };
    let base_services: Vec<u32> = rounds.iter().map(|r| service_for(&r.syndrome)).collect();
    let (base_outcomes, base_report) = simulate_queue_jobs(
        &base_services,
        QueueConfig::new(
            config.arrival_interval,
            1,
            u32::from(config.deadline_cycles),
        ),
    );

    let mut events: Vec<FaultEvent> = Vec::new();
    for (r, round) in rounds.iter().enumerate() {
        let round_id = r as u32;
        let gap_before = round.cert.gap();
        let syndrome_crc = round.cert.syndrome_crc;

        // 1. Memory: decoder decision-register bit flip (logical class).
        {
            let logical_index = rng.random_range(0..k);
            let faulty = round
                .correction
                .mul(&code.logical_x()[logical_index])
                .map_err(|_| CertificateError::InvalidField("correction multiplication failed"))?;
            let class_after = logical_class(code, &faulty);
            let impact = if class_after != round.class {
                FaultImpact::Logical
            } else {
                FaultImpact::None
            };
            push_event(
                &mut events,
                FaultEvent {
                    event_id: 0,
                    round_id,
                    fault_class: FaultClass::Memory,
                    location: (2 * logical_index) as u8,
                    detection: FaultDetection::Silent,
                    impact,
                    latency_delta: 0,
                    reserved: 0,
                    gap_before,
                    gap_after: gap_oracle.gap_q16(&faulty),
                    syndrome_crc,
                },
            );
        }

        // 2. Message: one bit of the transmitted correction flips.
        {
            let q = rng.random_range(0..n);
            let corrupted = round
                .correction
                .mul(&x_ops[q])
                .map_err(|_| CertificateError::InvalidField("correction multiplication failed"))?;
            let received_syndrome = syndrome_of(code, &corrupted);
            let (detection, impact, gap_after) = if received_syndrome != round.syndrome {
                (FaultDetection::Detected, FaultImpact::None, gap_before)
            } else {
                let class_after = logical_class(code, &corrupted);
                let impact = if class_after != round.class {
                    FaultImpact::Logical
                } else {
                    FaultImpact::None
                };
                (
                    FaultDetection::Silent,
                    impact,
                    gap_oracle.gap_q16(&corrupted),
                )
            };
            push_event(
                &mut events,
                FaultEvent {
                    event_id: 0,
                    round_id,
                    fault_class: FaultClass::Message,
                    location: q as u8,
                    detection,
                    impact,
                    latency_delta: 0,
                    reserved: 0,
                    gap_before,
                    gap_after,
                    syndrome_crc,
                },
            );
        }

        // 3. StaleData: previous round's certificate/correction is presented.
        {
            let (stale_corr, stale_cert) = if r == 0 {
                let zero = vec![false; m];
                decoder.decode_certified(&zero, config.deadline_cycles)?
            } else {
                (rounds[r - 1].correction.clone(), rounds[r - 1].cert)
            };
            let integrity_ok = stale_cert
                .check_integrity(&round.syndrome, &stale_corr)
                .is_ok();
            let (detection, impact, gap_after) = if integrity_ok {
                let class_after = logical_class(code, &stale_corr);
                let impact = if class_after != round.class {
                    FaultImpact::Logical
                } else {
                    FaultImpact::None
                };
                (
                    FaultDetection::Silent,
                    impact,
                    gap_oracle.gap_q16(&stale_corr),
                )
            } else {
                (FaultDetection::Detected, FaultImpact::None, gap_before)
            };
            push_event(
                &mut events,
                FaultEvent {
                    event_id: 0,
                    round_id,
                    fault_class: FaultClass::StaleData,
                    location: 0,
                    detection,
                    impact,
                    latency_delta: 0,
                    reserved: 0,
                    gap_before,
                    gap_after,
                    syndrome_crc,
                },
            );
        }

        // 4. Control: the commit gate drops the correction.
        {
            let committed = PauliString::identity(n);
            let committed_syndrome = syndrome_of(code, &committed);
            let (detection, impact, gap_after) = if committed_syndrome != round.syndrome {
                (FaultDetection::Detected, FaultImpact::None, gap_before)
            } else {
                let class_after = logical_class(code, &committed);
                let impact = if class_after != round.class {
                    FaultImpact::Logical
                } else {
                    FaultImpact::None
                };
                (
                    FaultDetection::Silent,
                    impact,
                    gap_oracle.gap_q16(&committed),
                )
            };
            push_event(
                &mut events,
                FaultEvent {
                    event_id: 0,
                    round_id,
                    fault_class: FaultClass::Control,
                    location: 0,
                    detection,
                    impact,
                    latency_delta: 0,
                    reserved: 0,
                    gap_before,
                    gap_after,
                    syndrome_crc,
                },
            );
        }

        // 5. Timeout: service-time spike on this round's queue job.
        {
            let mut services = base_services.clone();
            services[r] = services[r].saturating_add(config.timeout_extra_cycles);
            let (outcomes, _) = simulate_queue_jobs(
                &services,
                QueueConfig::new(
                    config.arrival_interval,
                    1,
                    u32::from(config.deadline_cycles),
                ),
            );
            let job = outcomes[r];
            let latency_delta = job
                .latency
                .saturating_sub(base_outcomes[r].latency)
                .min(u32::from(u16::MAX)) as u16;
            let (detection, impact) = if job.missed_deadline {
                (FaultDetection::Detected, FaultImpact::None)
            } else {
                (FaultDetection::Silent, FaultImpact::None)
            };
            push_event(
                &mut events,
                FaultEvent {
                    event_id: 0,
                    round_id,
                    fault_class: FaultClass::Timeout,
                    location: 0,
                    detection,
                    impact,
                    latency_delta,
                    reserved: 0,
                    gap_before,
                    gap_after: gap_before,
                    syndrome_crc,
                },
            );
        }

        // 6. Interface: full certificate-record bit-flip sweep.
        {
            let sweep = fault_events_from_record_sweep(
                &round.cert,
                &round.syndrome,
                &round.correction,
                config.deadline_cycles,
                round_id,
            );
            for mut event in sweep {
                // Record/interface corruption is logged as `Interface`; the
                // sweep itself classifies these as record-memory events.
                event.fault_class = FaultClass::Interface;
                push_event(&mut events, event);
            }
        }
    }

    let summary = FaultSummary::from_events(&events);
    Ok(FaultCampaignReport {
        events,
        summary,
        queue: base_report,
    })
}
