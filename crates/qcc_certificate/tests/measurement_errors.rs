//! Repeated-round memory with measurement errors and spacetime decoding.
//!
//! The circuit is the same CSS Z-check memory as `repeated_round.rs`, but an
//! ancilla X gate right before its measurement models a measurement error:
//! in the syndrome record it is indistinguishable from a flipped reported
//! outcome, and the next round's reset clears the ancilla. A final `decode`
//! node after the data readout gives the controller the perfect final
//! syndrome.
//!
//! Two controllers are compared on identical faults:
//! * `SpatialController` decodes each round's raw syndrome with the
//!   code-capacity `GreedyMatchingDecoder` and corrects data immediately
//!   (measurement errors look like data errors).
//! * `SpacetimeController` runs `SpacetimeDecoder` on the detection-event
//!   slices (noisy rounds plus final perfect readout), diagnosing timelike
//!   measurement errors and spacelike data errors together; its data
//!   correction is committed at the final accounting decode point.
//! * `CertifiedSpacetimeController` runs `SpacetimeCertifiedDecoder`, the
//!   class-aware degenerate minimum-weight decoder, and attaches a level-2
//!   class certificate to the final decision (optimal vs ambiguous). It breaks
//!   equal-weight class ties by matching multiplicity.

use qcc_certificate::{
    Certificate, CertifiedDecoder, LEVEL_CLASS, PauliChannel, STATUS_AMBIGUOUS, STATUS_OPTIMAL,
    SpacetimeCertifiedDecoder, flags,
};
use qcc_core::{CertPolicy, Circuit, GateKind};
use qcc_decode::{Decoder, ErrorType, GreedyMatchingDecoder, SpacetimeDecoder, detection_events};
use qcc_qec::noise::{NoiseModel, run_noisy_segment_with};
use qcc_qec::{PauliString, StabilizerCode};
use qcc_sim::{CorrectionGate, DecodeEvent, DecodeHandler, SimError, StateVector};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

fn z_checks(code: &StabilizerCode) -> Vec<(usize, Vec<usize>)> {
    let n = code.n();
    code.stabilizers()
        .iter()
        .enumerate()
        .filter_map(|(idx, s)| {
            if (0..n).all(|q| !s.x(q)) {
                Some((idx, (0..n).filter(|&q| s.z(q)).collect()))
            } else {
                None
            }
        })
        .collect()
}

struct MemoryLayout {
    z_indices: Vec<usize>,
    z_supports: Vec<Vec<usize>>,
    rounds: usize,
    readout_start: usize,
    num_qubits: usize,
    num_clbits: usize,
}

fn policy() -> CertPolicy {
    CertPolicy {
        block_id: 0,
        decoder_id: 1,
        escalate_to: 2,
        model_id: 7,
        deadline_cycles: 250,
        gap_threshold_q16: 0,
    }
}

/// Build the memory circuit. `data_x` lists `(round, data qubit)` X errors
/// at the start of a round; `meas_flips` lists `(round, check index)` ancilla
/// X gates before that round's ancilla measurement.
fn build_memory(
    code: &StabilizerCode,
    rounds: usize,
    data_x: &[(usize, usize)],
    meas_flips: &[(usize, usize)],
) -> (Circuit, MemoryLayout) {
    let n = code.n();
    let zc = z_checks(code);
    let m = zc.len();
    let nq = n + m;
    let readout_start = rounds * m;
    let nc = readout_start + n;
    let mut c = Circuit::new(nq as u32, nc as u32);
    let p = c.add_cert_policy(policy());
    let all_qubits: Vec<u32> = (0..nq as u32).collect();

    for r in 0..rounds {
        for q in 0..n {
            if data_x.contains(&(r, q)) {
                c.add_gate(GateKind::X, &[q as u32], &[]);
            }
        }
        for j in 0..m {
            c.add_reset((n + j) as u32);
        }
        for (j, (_, support)) in zc.iter().enumerate() {
            for &q in support {
                c.add_gate(GateKind::Cx, &[q as u32, (n + j) as u32], &[]);
            }
        }
        // Ancilla X before measurement == flipped syndrome outcome.
        for (j, _) in zc.iter().enumerate() {
            if meas_flips.contains(&(r, j)) {
                c.add_gate(GateKind::X, &[(n + j) as u32], &[]);
            }
        }
        for j in 0..m {
            c.add_measure((n + j) as u32, (r * m + j) as u32);
        }
        c.add_decode(p, &all_qubits);
    }
    for q in 0..n {
        c.add_measure(q as u32, (readout_start + q) as u32);
    }
    // Final accounting decode point: its outcomes are the data readout.
    c.add_decode(p, &all_qubits);

    let layout = MemoryLayout {
        z_indices: zc.iter().map(|(i, _)| *i).collect(),
        z_supports: zc.iter().map(|(_, s)| s.clone()).collect(),
        rounds,
        readout_start,
        num_qubits: nq,
        num_clbits: nc,
    };
    (c, layout)
}

fn correction_gates(correction: &PauliString) -> Vec<CorrectionGate> {
    (0..correction.num_qubits())
        .filter_map(|q| match correction.label(q) {
            'X' => Some((GateKind::X, vec![q as u32], Vec::new())),
            'Z' => Some((GateKind::Z, vec![q as u32], Vec::new())),
            'Y' => Some((GateKind::Y, vec![q as u32], Vec::new())),
            _ => None,
        })
        .collect()
}

fn run(
    code: &StabilizerCode,
    rounds: usize,
    data_x: &[(usize, usize)],
    meas_flips: &[(usize, usize)],
    controller: Option<&mut dyn DecodeHandler>,
) -> (Vec<bool>, MemoryLayout) {
    let (circuit, layout) = build_memory(code, rounds, data_x, meas_flips);
    let mut state = StateVector::zero_state(layout.num_qubits as u32);
    let mut clbits = vec![false; layout.num_clbits];
    let mut rng = ChaCha8Rng::seed_from_u64(13);
    run_noisy_segment_with(
        &mut state,
        &mut clbits,
        &circuit,
        &NoiseModel::none(),
        &mut rng,
        controller,
    )
    .unwrap();
    (clbits, layout)
}

/// Logical failure after applying `correction` (accounting-only at the end).
fn fails(
    code: &StabilizerCode,
    clbits: &[bool],
    layout: &MemoryLayout,
    correction: Option<&PauliString>,
) -> bool {
    let lz = &code.logical_z()[0];
    let measured = (0..code.n())
        .filter(|&q| lz.z(q) && clbits[layout.readout_start + q])
        .count()
        % 2
        == 1;
    let logical_bit = correction.is_some_and(|c| !c.commutes_with(lz));
    measured ^ logical_bit
}

/// Reconstruct full detector slices from the noisy round history plus the
/// final data-readout syndrome at a final accounting decode point.
fn final_detector_slices(
    history: &[Vec<bool>],
    z_indices: &[usize],
    z_supports: &[Vec<usize>],
    total_bits: usize,
    n: usize,
    rounds: usize,
    event: &DecodeEvent,
) -> Vec<Vec<bool>> {
    let bits: Vec<bool> = (0..n)
        .map(|q| {
            event
                .outcomes
                .iter()
                .find(|o| o.qubit == q as u32)
                .map(|o| o.outcome)
                .expect("data readout outcome")
        })
        .collect();
    let final_z: Vec<bool> = z_supports
        .iter()
        .map(|support| support.iter().filter(|&&q| bits[q]).count() % 2 == 1)
        .collect();
    let mut all_rounds = history.to_vec();
    all_rounds.push(final_z);
    let m = z_indices.len();
    let flat = detection_events(&all_rounds, &vec![false; m]);
    (0..=rounds)
        .map(|r| {
            let mut s = vec![false; total_bits];
            for j in 0..m {
                s[z_indices[j]] = flat[r * m + j];
            }
            s
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Spacetime controller

struct SpacetimeController {
    n: usize,
    m: usize,
    rounds: usize,
    z_indices: Vec<usize>,
    z_supports: Vec<Vec<usize>>,
    total_bits: usize,
    decoder: SpacetimeDecoder,
    history: Vec<Vec<bool>>,
    correction: Option<PauliString>,
    measurement_flips: Option<Vec<Vec<bool>>>,
    detectors: usize,
    rounds_seen: usize,
    finalised: bool,
}

impl SpacetimeController {
    fn new(code: &StabilizerCode, layout: &MemoryLayout) -> Self {
        let data_costs = vec![1; code.n()];
        Self::with_costs(code, layout, &data_costs, 1)
    }

    fn with_costs(
        code: &StabilizerCode,
        layout: &MemoryLayout,
        data_costs: &[u32],
        meas_cost: u32,
    ) -> Self {
        let m = layout.z_indices.len();
        Self {
            n: code.n(),
            m,
            rounds: layout.rounds,
            z_indices: layout.z_indices.clone(),
            z_supports: layout.z_supports.clone(),
            total_bits: code.stabilizers().len(),
            decoder: SpacetimeDecoder::with_costs(
                code,
                ErrorType::X,
                layout.rounds,
                data_costs,
                meas_cost,
            )
            .unwrap(),
            history: Vec::new(),
            correction: None,
            measurement_flips: None,
            detectors: 0,
            rounds_seen: 0,
            finalised: false,
        }
    }
}

impl DecodeHandler for SpacetimeController {
    fn on_decode(&mut self, event: &DecodeEvent) -> Result<Vec<CorrectionGate>, SimError> {
        if !self.finalised && self.rounds_seen < self.rounds {
            let z: Vec<bool> = event.outcomes.iter().map(|o| o.outcome).collect();
            assert_eq!(z.len(), self.m, "one ancilla measurement per Z check");
            self.history.push(z);
            self.rounds_seen += 1;
            return Ok(Vec::new());
        }
        assert!(!self.finalised, "final decode point called twice");
        let slices = final_detector_slices(
            &self.history,
            &self.z_indices,
            &self.z_supports,
            self.total_bits,
            self.n,
            self.rounds,
            event,
        );
        let out = self
            .decoder
            .decode_detectors(&slices)
            .expect("spacetime decode must succeed");
        self.detectors = out.detectors;
        self.measurement_flips = Some(out.measurement_flips.clone());
        self.correction = Some(out.data.clone());
        self.finalised = true;
        Ok(correction_gates(&out.data))
    }
}

// ---------------------------------------------------------------------------
// Class-aware certified spacetime controller

struct CertifiedSpacetimeController {
    n: usize,
    z_indices: Vec<usize>,
    z_supports: Vec<Vec<usize>>,
    total_bits: usize,
    rounds: usize,
    decoder: SpacetimeCertifiedDecoder,
    history: Vec<Vec<bool>>,
    correction: Option<PauliString>,
    certificates: Vec<Certificate>,
    rounds_seen: usize,
    finalised: bool,
}

impl CertifiedSpacetimeController {
    fn new(
        code: &StabilizerCode,
        layout: &MemoryLayout,
        data_costs: &[u32],
        meas_cost: u32,
    ) -> Self {
        Self {
            n: code.n(),
            z_indices: layout.z_indices.clone(),
            z_supports: layout.z_supports.clone(),
            total_bits: code.stabilizers().len(),
            rounds: layout.rounds,
            decoder: SpacetimeCertifiedDecoder::new(
                code,
                ErrorType::X,
                layout.rounds,
                data_costs,
                meas_cost,
                1,
            )
            .unwrap(),
            history: Vec::new(),
            correction: None,
            certificates: Vec::new(),
            rounds_seen: 0,
            finalised: false,
        }
    }
}

impl DecodeHandler for CertifiedSpacetimeController {
    fn on_decode(&mut self, event: &DecodeEvent) -> Result<Vec<CorrectionGate>, SimError> {
        if !self.finalised && self.rounds_seen < self.rounds {
            let z: Vec<bool> = event.outcomes.iter().map(|o| o.outcome).collect();
            assert_eq!(z.len(), self.z_indices.len());
            self.history.push(z);
            self.rounds_seen += 1;
            return Ok(Vec::new());
        }
        assert!(!self.finalised, "final decode point called twice");
        let slices = final_detector_slices(
            &self.history,
            &self.z_indices,
            &self.z_supports,
            self.total_bits,
            self.n,
            self.rounds,
            event,
        );
        let (classified, cert) = self
            .decoder
            .decode_certified(&slices, 250)
            .expect("certified spacetime decode must succeed");
        cert.validate(250).unwrap();
        assert_eq!(cert.level, LEVEL_CLASS);
        assert!(cert.flags & flags::RESIDUAL_OK != 0);
        self.certificates.push(cert);
        self.correction = Some(classified.correction.data.clone());
        self.finalised = true;
        Ok(correction_gates(&classified.correction.data))
    }
}

// ---------------------------------------------------------------------------
// Naive per-round code-capacity controller

struct SpatialController {
    n: usize,
    m: usize,
    rounds: usize,
    z_indices: Vec<usize>,
    z_supports: Vec<Vec<usize>>,
    total_bits: usize,
    decoder: GreedyMatchingDecoder,
    rounds_seen: usize,
    final_correction: Option<PauliString>,
}

impl SpatialController {
    fn new(code: &StabilizerCode, layout: &MemoryLayout) -> Self {
        Self {
            n: code.n(),
            m: layout.z_indices.len(),
            rounds: layout.rounds,
            z_indices: layout.z_indices.clone(),
            z_supports: layout.z_supports.clone(),
            total_bits: code.stabilizers().len(),
            decoder: GreedyMatchingDecoder::new(code).expect("graphlike code"),
            rounds_seen: 0,
            final_correction: None,
        }
    }

    fn decode_x(&self, z: &[bool]) -> PauliString {
        let mut syn = vec![false; self.total_bits];
        for (j, &sidx) in self.z_indices.iter().enumerate() {
            syn[sidx] = z[j];
        }
        self.decoder.decode(&syn).expect("greedy decode")
    }
}

impl DecodeHandler for SpatialController {
    fn on_decode(&mut self, event: &DecodeEvent) -> Result<Vec<CorrectionGate>, SimError> {
        if self.rounds_seen < self.rounds {
            // Code-capacity assumption: this round's raw syndrome is treated
            // as a data-error syndrome; correct the data immediately.
            let z: Vec<bool> = event.outcomes.iter().map(|o| o.outcome).collect();
            assert_eq!(z.len(), self.m);
            self.rounds_seen += 1;
            let correction = self.decode_x(&z);
            return Ok(correction_gates(&correction));
        }
        // Final perfect syndrome from the data readout.
        let bits: Vec<bool> = (0..self.n)
            .map(|q| {
                event
                    .outcomes
                    .iter()
                    .find(|o| o.qubit == q as u32)
                    .map(|o| o.outcome)
                    .expect("data readout outcome")
            })
            .collect();
        let final_z: Vec<bool> = self
            .z_supports
            .iter()
            .map(|support| support.iter().filter(|&&q| bits[q]).count() % 2 == 1)
            .collect();
        let correction = self.decode_x(&final_z);
        self.final_correction = Some(correction.clone());
        Ok(correction_gates(&correction))
    }
}

fn repetition() -> StabilizerCode {
    StabilizerCode::repetition(3).unwrap()
}

#[test]
fn measurement_error_is_diagnosed_as_timelike() {
    let code = repetition();
    let rounds = 3;
    let (_, layout) = build_memory(&code, rounds, &[], &[(1, 0)]);
    let mut ctrl = SpacetimeController::new(&code, &layout);
    let (clbits, layout) = run(&code, rounds, &[], &[(1, 0)], Some(&mut ctrl));
    assert_eq!(ctrl.rounds_seen, rounds);
    assert!(ctrl.finalised);
    assert_eq!(
        ctrl.detectors, 2,
        "one measurement error gives two detectors"
    );
    assert!(ctrl.correction.as_ref().unwrap().is_identity());
    assert_eq!(
        ctrl.measurement_flips.as_ref().unwrap(),
        &vec![vec![false, false], vec![true, false], vec![false, false]]
    );
    assert!(!fails(&code, &clbits, &layout, ctrl.correction.as_ref()));
}

#[test]
fn data_error_plus_measurement_error_is_decoded_together() {
    let code = repetition();
    let rounds = 3;
    let data_x = [(1usize, 0usize)];
    let meas = [(2usize, 1usize)];
    let (_, layout) = build_memory(&code, rounds, &data_x, &meas);
    let mut ctrl = SpacetimeController::new(&code, &layout);
    let (clbits, layout) = run(&code, rounds, &data_x, &meas, Some(&mut ctrl));
    assert_eq!(ctrl.detectors, 3);
    let correction = ctrl.correction.as_ref().unwrap();
    assert_eq!(correction.label(0), 'X');
    assert_eq!(correction.weight(), 1);
    assert_eq!(
        ctrl.measurement_flips.as_ref().unwrap()[2],
        vec![false, true]
    );
    // The raw data readout still shows the error (correction is accounting
    // only, committed at the final decode point) but the logical class is
    // corrected.
    assert!(clbits[layout.readout_start], "raw q0 readout is 1");
    assert!(!fails(&code, &clbits, &layout, Some(correction)));
}

#[test]
fn two_glitches_fool_the_spatial_controller_but_not_spacetime() {
    let code = repetition();
    let rounds = 3;
    // Measurement flips at round 1 check 0 and round 2 check 1.
    let meas = [(1usize, 0usize), (2usize, 1usize)];

    let (_, layout) = build_memory(&code, rounds, &[], &meas);
    let mut spatial = SpatialController::new(&code, &layout);
    let (clbits, layout) = run(&code, rounds, &[], &meas, Some(&mut spatial));
    let spatial_failed = fails(&code, &clbits, &layout, spatial.final_correction.as_ref());
    assert!(
        spatial_failed,
        "the per-round spatial controller decodes the two glitches into a logical error"
    );

    let mut spacetime = SpacetimeController::new(&code, &layout);
    let (clbits, layout) = run(&code, rounds, &[], &meas, Some(&mut spacetime));
    let flips = spacetime.measurement_flips.as_ref().unwrap();
    assert!(flips[1][0], "round 1 check 0 flip diagnosed");
    assert!(flips[2][1], "round 2 check 1 flip diagnosed");
    assert!(
        spacetime.correction.as_ref().unwrap().is_identity(),
        "no data correction is needed"
    );
    assert!(!fails(
        &code,
        &clbits,
        &layout,
        spacetime.correction.as_ref()
    ));
}

#[test]
fn spacetime_decoder_certificate_interface_still_works() {
    // The Steane-free repetition path through CertifiedDecoder still records
    // level-2 certificates on clean rounds (sanity check that the
    // spacetime experiment did not change the single-round certificate path).
    let code = repetition();
    let channel = PauliChannel {
        p_x: 0.02,
        p_y: 0.0,
        p_z: 0.0,
    };
    let certified = CertifiedDecoder::new(
        code.clone(),
        channel,
        GreedyMatchingDecoder::new(&code).unwrap(),
        1,
    );
    let (_, cert) = certified.decode_certified(&[false, false], 250).unwrap();
    assert_eq!(cert.status, STATUS_OPTIMAL);
}

#[test]
fn spacetime_suppresses_failures_with_measurement_errors() {
    let code = repetition();
    let rounds = 4;
    let trials = 1000usize;
    let p_data = 0.01f64;
    let p_meas = 0.05f64;
    let mut rng = ChaCha8Rng::seed_from_u64(4242);

    let mut unprotected_failures = 0usize;
    let mut spatial_failures = 0usize;
    let mut spacetime_failures = 0usize;
    let mut certified_failures = 0usize;
    let mut certified_ambiguous = 0usize;
    let mut certified_ambiguous_failures = 0usize;

    for _ in 0..trials {
        let mut data_x = Vec::new();
        for r in 0..rounds {
            for q in 0..code.n() {
                if rng.random::<f64>() < p_data {
                    data_x.push((r, q));
                }
            }
        }
        let mut meas = Vec::new();
        let m = z_checks(&code).len();
        for r in 0..rounds {
            for j in 0..m {
                if rng.random::<f64>() < p_meas {
                    meas.push((r, j));
                }
            }
        }

        let (_, layout) = build_memory(&code, rounds, &data_x, &meas);
        let (bare, layout_bare) = run(&code, rounds, &data_x, &meas, None);
        if fails(&code, &bare, &layout_bare, None) {
            unprotected_failures += 1;
        }

        let mut spatial = SpatialController::new(&code, &layout);
        let (clbits_s, layout_s) = run(&code, rounds, &data_x, &meas, Some(&mut spatial));
        if fails(
            &code,
            &clbits_s,
            &layout_s,
            spatial.final_correction.as_ref(),
        ) {
            spatial_failures += 1;
        }

        // Likelihood weights: -ln(p) scaled to integers.
        let data_cost = (-(p_data.ln()) * 100.0).round() as u32;
        let meas_cost = (-(p_meas.ln()) * 100.0).round() as u32;
        let mut spacetime =
            SpacetimeController::with_costs(&code, &layout, &vec![data_cost; code.n()], meas_cost);
        let (clbits_t, layout_t) = run(&code, rounds, &data_x, &meas, Some(&mut spacetime));
        if fails(&code, &clbits_t, &layout_t, spacetime.correction.as_ref()) {
            spacetime_failures += 1;
        }

        let mut certified = CertifiedSpacetimeController::new(
            &code,
            &layout,
            &vec![data_cost; code.n()],
            meas_cost,
        );
        let (clbits_c, layout_c) = run(&code, rounds, &data_x, &meas, Some(&mut certified));
        let certified_failed = fails(&code, &clbits_c, &layout_c, certified.correction.as_ref());
        if certified_failed {
            certified_failures += 1;
        }
        if certified.certificates.len() == 1 && certified.certificates[0].status == STATUS_AMBIGUOUS
        {
            certified_ambiguous += 1;
            if certified_failed {
                certified_ambiguous_failures += 1;
            }
        }
    }

    println!(
        "trials={trials} unprotected={unprotected_failures} spatial={spatial_failures} spacetime={spacetime_failures} class_aware={certified_failures} ambiguous={certified_ambiguous} ambiguous_failures={certified_ambiguous_failures}"
    );
    assert!(
        certified_failures <= spacetime_failures,
        "class-aware decoding must not fail more often than minimum-weight decoding: {certified_failures} vs {spacetime_failures}"
    );
    assert!(
        unprotected_failures > 5 * spacetime_failures.max(1),
        "unprotected should fail much more than spacetime: {unprotected_failures} vs {spacetime_failures}"
    );
    assert!(
        spacetime_failures * 3 < spatial_failures.max(1),
        "spacetime should beat the naive spatial controller: {spacetime_failures} vs {spatial_failures}"
    );
    assert!(
        spacetime_failures * 25 < trials,
        "spacetime residual failure rate should stay small: {spacetime_failures}/{trials}"
    );
}
