//! Circuit-level noise experiments on repeated-round repetition memories.
//!
//! Unlike the idealised fault injection in `measurement_errors.rs` (ancilla X
//! gates and a noiseless model), this experiment runs real `NoiseModel`
//! faults: two-qubit depolarizing errors on every syndrome-extraction CNOT,
//! measurement flips on ancilla and final data readouts, and reset flips after
//! every ancilla reset. The circuit is simulated on the stabilizer tableau
//! (`run_noisy_stabilizer_segment_with`), so distances beyond the reach of a
//! dense statevector remain cheap.
//!
//! Each round ends in a `decode` node; the final accounting decode point
//! rebuilds detector slices from the noisy syndrome record plus the data
//! readout, decodes with both the plain minimum-weight spacetime decoder and
//! the class-aware certified decoder, and records the level-2 certificate
//! (optimal vs ambiguous, CRC-validated). The memory starts in `|0...0>`,
//! which is the encoded logical zero of the Z-check repetition code.

use qcc_certificate::{
    Certificate, LEVEL_CLASS, STATUS_AMBIGUOUS, STATUS_OPTIMAL, SpacetimeCertifiedDecoder, flags,
};
use qcc_core::{CertPolicy, Circuit, GateKind};
use qcc_decode::{ErrorType, SpacetimeDecoder, detection_events};
use qcc_qec::noise::{FaultKind, NoiseModel, run_noisy_stabilizer_segment_with};
use qcc_qec::{PauliString, StabilizerCode};
use qcc_sim::{CorrectionGate, DecodeEvent, DecodeHandler, SimError, StabilizerState};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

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

fn z_checks(code: &StabilizerCode) -> Vec<(usize, Vec<usize>)> {
    let n = code.n();
    code.stabilizers()
        .iter()
        .enumerate()
        .filter_map(|(idx, s)| {
            if (0..n).all(|q| !s.x(q)) && (0..n).any(|q| s.z(q)) {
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
    num_qubits: u32,
    num_clbits: u32,
}

/// Build a repeated-round Z-check memory circuit for `code`.
fn build_memory(code: &StabilizerCode, rounds: usize) -> (Circuit, MemoryLayout) {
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
        for j in 0..m {
            c.add_reset((n + j) as u32);
        }
        for (j, (_, support)) in zc.iter().enumerate() {
            for &q in support {
                c.add_gate(GateKind::Cx, &[q as u32, (n + j) as u32], &[]);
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
    c.add_decode(p, &all_qubits);
    let layout = MemoryLayout {
        z_indices: zc.iter().map(|(i, _)| *i).collect(),
        z_supports: zc.iter().map(|(_, s)| s.clone()).collect(),
        rounds,
        readout_start,
        num_qubits: nq as u32,
        num_clbits: nc as u32,
    };
    (c, layout)
}

struct MemoryController {
    n: usize,
    m: usize,
    rounds: usize,
    z_indices: Vec<usize>,
    z_supports: Vec<Vec<usize>>,
    total_bits: usize,
    certified: SpacetimeCertifiedDecoder,
    plain: SpacetimeDecoder,
    history: Vec<Vec<bool>>,
    rounds_seen: usize,
    finalised: bool,
    plain_correction: Option<PauliString>,
    certified_correction: Option<PauliString>,
    certificate: Option<Certificate>,
    fallbacks: usize,
}

impl MemoryController {
    fn new(
        code: &StabilizerCode,
        layout: &MemoryLayout,
        data_costs: &[u32],
        meas_cost: u32,
    ) -> Self {
        Self {
            n: code.n(),
            m: layout.z_indices.len(),
            rounds: layout.rounds,
            z_indices: layout.z_indices.clone(),
            z_supports: layout.z_supports.clone(),
            total_bits: code.stabilizers().len(),
            certified: SpacetimeCertifiedDecoder::new(
                code,
                ErrorType::X,
                layout.rounds,
                data_costs,
                meas_cost,
                1,
            )
            .unwrap(),
            plain: SpacetimeDecoder::with_costs(
                code,
                ErrorType::X,
                layout.rounds,
                data_costs,
                meas_cost,
            )
            .unwrap(),
            history: Vec::new(),
            rounds_seen: 0,
            finalised: false,
            plain_correction: None,
            certified_correction: None,
            certificate: None,
            fallbacks: 0,
        }
    }
}

impl DecodeHandler for MemoryController {
    fn on_decode(&mut self, event: &DecodeEvent) -> Result<Vec<CorrectionGate>, SimError> {
        if !self.finalised && self.rounds_seen < self.rounds {
            let z: Vec<bool> = event.outcomes.iter().map(|o| o.outcome).collect();
            assert_eq!(z.len(), self.m, "one ancilla measurement per check");
            self.history.push(z);
            self.rounds_seen += 1;
            return Ok(Vec::new());
        }
        assert!(!self.finalised, "final decode point called twice");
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
        let mut all_rounds = self.history.clone();
        all_rounds.push(final_z);
        let flat = detection_events(&all_rounds, &vec![false; self.m]);
        let slices: Vec<Vec<bool>> = (0..=self.rounds)
            .map(|r| {
                let mut s = vec![false; self.total_bits];
                for j in 0..self.m {
                    s[self.z_indices[j]] = flat[r * self.m + j];
                }
                s
            })
            .collect();
        let plain = self
            .plain
            .decode_detectors(&slices)
            .expect("plain spacetime decode must succeed");
        self.plain_correction = Some(plain.data.clone());
        match self.certified.decode_certified(&slices, 250) {
            Ok((classified, cert)) => {
                cert.validate(250).unwrap();
                assert_eq!(cert.level, LEVEL_CLASS);
                assert!(cert.flags & flags::RESIDUAL_OK != 0);
                assert_eq!(cert.status == STATUS_OPTIMAL, !classified.is_weight_tied());
                self.certified_correction = Some(classified.correction.data);
                self.certificate = Some(cert);
            }
            Err(e) => {
                assert!(
                    e.to_string().contains("at most 12 defects"),
                    "unexpected certified decode error: {e}"
                );
                self.fallbacks += 1;
                self.certified_correction = Some(plain.data);
            }
        }
        self.finalised = true;
        Ok(Vec::new())
    }
}

fn run_memory(
    code: &StabilizerCode,
    rounds: usize,
    model: &NoiseModel,
    seed: u64,
    controller: Option<&mut dyn DecodeHandler>,
) -> (Vec<bool>, MemoryLayout, Vec<qcc_qec::Fault>) {
    let (circuit, layout) = build_memory(code, rounds);
    let mut state = StabilizerState::new(layout.num_qubits);
    let mut clbits = vec![false; layout.num_clbits as usize];
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let segment = run_noisy_stabilizer_segment_with(
        &mut state,
        &mut clbits,
        &circuit,
        model,
        &mut rng,
        controller,
    )
    .unwrap();
    (clbits, layout, segment.faults)
}

fn memory_failure(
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

/// Smallest edge cost corresponding to a physical error probability `p`:
/// `round(-100 ln p)`, matching the likelihood weighting used elsewhere.
fn likelihood_cost(p: f64) -> u32 {
    (-(p.ln()) * 100.0).round() as u32
}

#[test]
fn noiseless_circuit_memory_is_certified_optimal() {
    let code = StabilizerCode::repetition(3).unwrap();
    let rounds = 3;
    let (_, probe) = build_memory(&code, rounds);
    let mut ctrl = MemoryController::new(&code, &probe, &[1; 3], 1);
    let (clbits, layout, faults) =
        run_memory(&code, rounds, &NoiseModel::none(), 7, Some(&mut ctrl));
    assert!(faults.is_empty());
    assert_eq!(ctrl.rounds_seen, rounds);
    assert!(ctrl.finalised);
    assert!(!memory_failure(&code, &clbits, &layout, None));
    assert!(!memory_failure(
        &code,
        &clbits,
        &layout,
        ctrl.plain_correction.as_ref()
    ));
    assert!(!memory_failure(
        &code,
        &clbits,
        &layout,
        ctrl.certified_correction.as_ref()
    ));
    let cert = ctrl.certificate.as_ref().unwrap();
    assert_eq!(cert.status, STATUS_OPTIMAL);
    assert_eq!(ctrl.fallbacks, 0);
}

#[test]
fn circuit_level_memory_scales_with_code_distance() {
    // Real NoiseModel path: uniform circuit-level depolarizing noise on the
    // CNOTs plus measurement flips and reset flips, simulated on the
    // stabilizer tableau. Costs are set to the log-likelihood weight of the
    // physical error rate (rms of a bit-flip pair is close enough for the
    // experiment; both decoders see the same costs).
    let p = 0.03;
    let model = NoiseModel::uniform(p);
    let rounds = 4usize;
    let trials = 1000usize;
    let cost = likelihood_cost(p);
    let distances = [3usize, 5, 7];

    let mut certified_failures = Vec::new();
    let mut plain_failures = Vec::new();
    let mut pauli_faults = 0usize;
    let mut measurement_flips = 0usize;
    let mut reset_flips = 0usize;

    for (di, &d) in distances.iter().enumerate() {
        let code = StabilizerCode::repetition(d).unwrap();
        let (_, probe) = build_memory(&code, rounds);
        let mut uncorrected = 0usize;
        let mut plain = 0usize;
        let mut certified = 0usize;
        let mut optimal = 0usize;
        let mut ambiguous = 0usize;
        let mut fallbacks = 0usize;
        for t in 0..trials {
            let mut ctrl = MemoryController::new(&code, &probe, &vec![cost; code.n()], cost);
            let (clbits, layout, faults) = run_memory(
                &code,
                rounds,
                &model,
                100_000 * (di as u64 + 1) + t as u64,
                Some(&mut ctrl),
            );
            for fault in faults {
                match fault.kind {
                    FaultKind::Pauli(_) => pauli_faults += 1,
                    FaultKind::MeasurementFlip { .. } => measurement_flips += 1,
                    FaultKind::ResetFlip { .. } => reset_flips += 1,
                }
            }
            if memory_failure(&code, &clbits, &layout, None) {
                uncorrected += 1;
            }
            if memory_failure(&code, &clbits, &layout, ctrl.plain_correction.as_ref()) {
                plain += 1;
            }
            if memory_failure(&code, &clbits, &layout, ctrl.certified_correction.as_ref()) {
                certified += 1;
            }
            match ctrl.certificate.as_ref().map(|c| c.status) {
                Some(STATUS_OPTIMAL) => optimal += 1,
                Some(STATUS_AMBIGUOUS) => ambiguous += 1,
                None => {}
                other => panic!("unexpected certificate status: {other:?}"),
            }
            fallbacks += ctrl.fallbacks;
        }
        println!(
            "circuit-level p={p} rounds={rounds} d={d} trials={trials} uncorrected={uncorrected} plain={plain} certified={certified} optimal={optimal} ambiguous={ambiguous} fallbacks={fallbacks}"
        );
        assert_eq!(optimal + ambiguous + fallbacks, trials);
        assert!(
            ambiguous > 0,
            "circuit-level noise should produce weight-tied classes at d={d}"
        );
        assert!(
            fallbacks * 20 < trials,
            "class-aware defect cap should rarely bind: {fallbacks}/{trials} at d={d}"
        );
        assert!(
            certified <= plain,
            "class-aware decoding should not be worse than plain: {certified} vs {plain} at d={d}"
        );
        assert!(
            certified * 10 < trials,
            "certified failure rate should stay small: {certified}/{trials} at d={d}"
        );
        certified_failures.push(certified);
        plain_failures.push(plain);
    }
    println!(
        "injected faults across experiment: pauli={pauli_faults} measurement_flip={measurement_flips} reset_flip={reset_flips}"
    );

    assert!(
        pauli_faults > 0 && measurement_flips > 0 && reset_flips > 0,
        "the real noise path should inject gate faults, measurement flips and reset flips: pauli={pauli_faults} meas={measurement_flips} reset={reset_flips}"
    );
    assert!(
        certified_failures[1] < certified_failures[0],
        "distance 5 should fail less than distance 3: {certified_failures:?}"
    );
    assert!(
        certified_failures[2] < certified_failures[1],
        "distance 7 should fail less than distance 5: {certified_failures:?}"
    );
    assert!(
        certified_failures[0] < plain_failures[0] && certified_failures[1] < plain_failures[1],
        "class-aware decoding should beat plain decoding at distances 3 and 5: {certified_failures:?} vs {plain_failures:?}"
    );
    assert!(
        certified_failures[2] <= plain_failures[2],
        "class-aware decoding should not lose to plain decoding at distance 7: {certified_failures:?} vs {plain_failures:?}"
    );
}
