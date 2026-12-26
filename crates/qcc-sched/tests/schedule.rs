use qcc_core::random::{RandomCircuitConfig, random_circuit};
use qcc_core::{CertPolicy, Circuit, Condition, GateKind, NodeId};
use qcc_sched::{ScheduleError, TimingModel, makespan, schedule};

fn approx(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "expected {b}, got {a}");
}

#[test]
fn asap_overlaps_disjoint_gates_and_serializes_shared_qubits() {
    let mut c = Circuit::new(3, 0);
    let h0 = c.add_gate(GateKind::H, &[0], &[]);
    let x1 = c.add_gate(GateKind::X, &[1], &[]);
    let cx = c.add_gate(GateKind::Cx, &[0, 1], &[]);
    let h0b = c.add_gate(GateKind::H, &[0], &[]);
    let rz1 = c.add_gate(GateKind::Rz, &[1], &[0.2]);
    let h2 = c.add_gate(GateKind::H, &[2], &[]);

    let s = schedule(&c, &TimingModel::unit()).unwrap();
    let expected = [
        (h0, 0.0, 1.0),
        (x1, 0.0, 1.0),
        (cx, 1.0, 2.0),
        (h0b, 2.0, 3.0),
        (rz1, 2.0, 3.0),
        (h2, 0.0, 1.0),
    ];
    for (id, start, end) in expected {
        approx(s.timing(id).start, start);
        approx(s.timing(id).end, end);
    }
    approx(s.makespan(), 3.0);
    // The lone H on q2 has two units of slack; the shared-wire chain is
    // critical.
    approx(s.latest_start(h2), 2.0);
    approx(s.slack(h2), 2.0);
    assert!(!s.is_critical(h2, 1e-9));
    for id in [h0, x1, cx, h0b, rz1] {
        approx(s.slack(id), 0.0);
        assert!(s.is_critical(id, 1e-9));
    }
    assert_eq!(s.len(), c.len());
    assert!(!s.is_empty());
}

#[test]
fn custom_durations_measure_reset_and_zero_duration_gates() {
    let model = TimingModel::uniform(0.5, 2.0, 3.0, 4.0)
        .with_gate_duration(GateKind::H, 0.5)
        .with_gate_duration(GateKind::Rz, 0.0);
    let mut c = Circuit::new(2, 1);
    let h = c.add_gate(GateKind::H, &[0], &[]);
    let rz = c.add_gate(GateKind::Rz, &[0], &[0.1]);
    let cx = c.add_gate(GateKind::Cx, &[0, 1], &[]);
    let measure = c.add_measure(0, 0);
    let reset = c.add_reset(1);

    let s = schedule(&c, &model).unwrap();
    // H 0..0.5; Rz zero-duration at 0.5; Cx 0.5..2.5; measure 2.5..5.5;
    // reset on q1 starts when Cx releases q1 (2.5) and takes 4 units.
    approx(s.timing(h).start, 0.0);
    approx(s.timing(h).end, 0.5);
    approx(s.timing(rz).start, 0.5);
    approx(s.timing(rz).end, 0.5);
    approx(s.timing(cx).start, 0.5);
    approx(s.timing(cx).end, 2.5);
    approx(s.timing(measure).start, 2.5);
    approx(s.timing(measure).end, 5.5);
    approx(s.timing(reset).start, 2.5);
    approx(s.timing(reset).end, 6.5);
    approx(s.makespan(), 6.5);
    approx(makespan(&c, &model).unwrap(), 6.5);
    assert!(s.slack(h) >= -1e-9);
    assert!(s.slack(reset) >= -1e-9);
}

#[test]
fn barriers_synchronize_only_covered_qubits() {
    let mut c = Circuit::new(3, 0);
    let q0a = c.add_gate(GateKind::H, &[0], &[]);
    let q0b = c.add_gate(GateKind::H, &[0], &[]);
    let q0c = c.add_gate(GateKind::H, &[0], &[]);
    let q1a = c.add_gate(GateKind::H, &[1], &[]);
    let q2a = c.add_gate(GateKind::H, &[2], &[]);
    let barrier = c.add_barrier(&[0, 1]);
    let q2b = c.add_gate(GateKind::H, &[2], &[]);
    let q0d = c.add_gate(GateKind::H, &[0], &[]);
    let q1b = c.add_gate(GateKind::H, &[1], &[]);

    let s = schedule(&c, &TimingModel::unit()).unwrap();
    approx(s.timing(q0a).start, 0.0);
    approx(s.timing(q0b).start, 1.0);
    approx(s.timing(q0c).start, 2.0);
    approx(s.timing(q0c).end, 3.0);
    approx(s.timing(q1a).start, 0.0);
    approx(s.timing(q2a).start, 0.0);
    // Barrier waits for q0's depth-3 chain and releases both q0 and q1 at 3.
    approx(s.timing(barrier).start, 3.0);
    approx(s.timing(barrier).end, 3.0);
    approx(s.timing(q0d).start, 3.0);
    approx(s.timing(q1b).start, 3.0);
    // q2 is not covered, so its second gate can start at 1 despite appearing
    // after the barrier in program order.
    approx(s.timing(q2b).start, 1.0);
    approx(s.makespan(), 4.0);
    // q1a can slide to just before the barrier (latest start 2).
    approx(s.latest_start(q1a), 2.0);
    approx(s.slack(q1a), 2.0);
}

#[test]
fn guarded_regions_wait_for_classical_conditions_and_nest() {
    let model = TimingModel::uniform(1.0, 2.0, 2.0, 3.0);
    let mut c = Circuit::new(2, 2);
    let h0 = c.add_gate(GateKind::H, &[0], &[]);
    let m0 = c.add_measure(0, 0);
    let if_outer = c.add_if(Condition {
        offset: 0,
        width: 1,
        value: 1,
    });
    let h1 = c.add_gate(GateKind::H, &[1], &[]);
    let m1 = c.add_measure(1, 1);
    let if_inner = c.add_if(Condition {
        offset: 1,
        width: 1,
        value: 1,
    });
    let x0 = c.add_gate(GateKind::X, &[0], &[]);
    let end_inner = c.add_end_if();
    let h0b = c.add_gate(GateKind::H, &[0], &[]);
    let end_outer = c.add_end_if();

    let s = schedule(&c, &model).unwrap();
    approx(s.timing(h0).start, 0.0);
    approx(s.timing(h0).end, 1.0);
    approx(s.timing(m0).start, 1.0);
    approx(s.timing(m0).end, 3.0);
    approx(s.timing(if_outer).start, 3.0);
    approx(s.timing(h1).start, 3.0);
    approx(s.timing(h1).end, 4.0);
    approx(s.timing(m1).start, 4.0);
    approx(s.timing(m1).end, 6.0);
    approx(s.timing(if_inner).start, 6.0);
    approx(s.timing(x0).start, 6.0);
    approx(s.timing(x0).end, 7.0);
    approx(s.timing(end_inner).start, 7.0);
    approx(s.timing(h0b).start, 7.0);
    approx(s.timing(h0b).end, 8.0);
    approx(s.timing(end_outer).start, 8.0);
    approx(s.makespan(), 8.0);

    // The whole chain is critical.
    for id in [h0, m0, if_outer, h1, m1, if_inner, x0, h0b] {
        approx(s.slack(id), 0.0);
    }
}

#[test]
fn clbit_write_after_write_and_read_ordering() {
    let model = TimingModel::uniform(1.0, 1.0, 2.0, 1.0);
    let mut c = Circuit::new(2, 1);
    let m0 = c.add_measure(0, 0);
    let m1 = c.add_measure(1, 0); // same clbit, different qubit
    let if_id = c.add_if(Condition {
        offset: 0,
        width: 1,
        value: 1,
    });
    let x0 = c.add_gate(GateKind::X, &[0], &[]);
    c.add_end_if();

    let s = schedule(&c, &model).unwrap();
    // Measurements writing the same clbit serialize in program order.
    approx(s.timing(m0).start, 0.0);
    approx(s.timing(m0).end, 2.0);
    approx(s.timing(m1).start, 2.0);
    approx(s.timing(m1).end, 4.0);
    // The guard reads the clbit after the second write completes.
    approx(s.timing(if_id).start, 4.0);
    approx(s.timing(x0).start, 4.0);
    approx(s.timing(x0).end, 5.0);
    approx(s.makespan(), 5.0);
}

#[test]
fn errors_for_invalid_durations_and_unbalanced_guards() {
    let mut c = Circuit::new(1, 1);
    c.add_gate(GateKind::H, &[0], &[]);
    let bad = TimingModel::uniform(-1.0, 1.0, 1.0, 1.0);
    assert!(matches!(
        schedule(&c, &bad),
        Err(ScheduleError::InvalidDuration { .. })
    ));
    let nan = TimingModel::uniform(1.0, 1.0, f64::NAN, 1.0);
    assert!(matches!(
        schedule(&c, &nan),
        Err(ScheduleError::InvalidDuration { .. })
    ));

    let mut open = Circuit::new(1, 1);
    open.add_if(Condition {
        offset: 0,
        width: 1,
        value: 1,
    });
    open.add_gate(GateKind::X, &[0], &[]);
    assert_eq!(
        schedule(&open, &TimingModel::unit()),
        Err(ScheduleError::UnbalancedConditional)
    );
    let mut stray = Circuit::new(1, 0);
    stray.add_end_if();
    assert_eq!(
        schedule(&stray, &TimingModel::unit()),
        Err(ScheduleError::UnbalancedConditional)
    );
}

#[test]
fn random_dynamic_circuits_produce_consistent_schedules() {
    let model = TimingModel::uniform(0.7, 1.9, 2.3, 1.1);
    for seed in 0..8u64 {
        let mut c = random_circuit(seed, &RandomCircuitConfig::clifford_dynamic(5, 120));
        // Add a couple of explicit barriers.
        c.add_barrier(&[0, 1, 2]);
        c.add_gate(GateKind::H, &[3], &[]);
        let s = schedule(&c, &model).unwrap();
        assert_eq!(s.len(), c.len());
        assert!(s.makespan().is_finite());
        assert!(s.makespan() > 0.0);
        // Slacks are non-negative for all timed operations.
        for (idx, node) in c.iter().enumerate() {
            let id = NodeId(idx as u32);
            if node.op.as_gate().is_some() || node.is_measure() || node.is_reset() {
                let timing = s.timing(id);
                assert!(timing.start >= -1e-9);
                assert!(timing.end >= timing.start - 1e-9);
                assert!(
                    s.slack(id) >= -1e-9,
                    "seed {seed} idx {idx}: negative slack"
                );
                assert!(s.latest_start(id) + timing.duration() <= s.makespan() + 1e-9);
            }
        }
        // Wire order: for every pair of consecutive timed ops on a qubit, the
        // later one starts after the earlier one ends.
        let nq = c.num_qubits() as usize;
        let mut last_end = vec![0.0f64; nq];
        for (idx, node) in c.iter().enumerate() {
            let counts = node.op.as_gate().is_some() || node.is_measure() || node.is_reset();
            if !counts {
                continue;
            }
            let timing = s.timing(NodeId(idx as u32));
            for &q in node.qubits {
                assert!(timing.start + 1e-9 >= last_end[q as usize]);
                last_end[q as usize] = timing.end;
            }
        }
    }
}

#[test]
fn schedules_a_transpiled_target_circuit() {
    use qcc_synth::NativeBasis;
    use qcc_target::{Target, TranspileOptions, transpile};

    let target = Target::line(4, NativeBasis::rz_ry_cx());
    let mut logical = Circuit::new(4, 0);
    logical.add_gate(GateKind::H, &[0], &[]);
    logical.add_gate(GateKind::Cx, &[0, 3], &[]);
    logical.add_gate(GateKind::Rx, &[2], &[0.4]);
    logical.add_gate(GateKind::Cx, &[1, 2], &[]);
    let result = transpile(&logical, &target, &TranspileOptions::default()).unwrap();
    let model = TimingModel::uniform(0.5, 2.0, 1.0, 1.0)
        .with_gate_duration(GateKind::Rz, 0.0)
        .with_gate_duration(GateKind::Cx, 2.0);
    let s = schedule(&result.circuit, &model).unwrap();
    assert_eq!(s.len(), result.circuit.len());
    assert!(s.makespan() > 0.0);
    for (idx, node) in result.circuit.iter().enumerate() {
        let id = NodeId(idx as u32);
        let timing = s.timing(id);
        let expected_dur = match node.op.as_gate() {
            Some(kind) => model.gate_duration(kind),
            None if node.is_measure() => model.measure_duration(),
            None if node.is_reset() => model.reset_duration(),
            None => 0.0,
        };
        approx(timing.end - timing.start, expected_dur);
        assert!(s.slack(id) >= -1e-9);
    }
}

#[test]
fn decode_point_adds_timed_fence() {
    let mut c = Circuit::new(2, 0);
    let h = c.add_gate(GateKind::H, &[0], &[]);
    let policy = c.add_cert_policy(CertPolicy {
        block_id: 0,
        decoder_id: 1,
        escalate_to: 0,
        model_id: 7,
        deadline_cycles: 250,
        gap_threshold_q16: 0,
    });
    let d = c.add_decode(policy, &[0, 1]);
    let x = c.add_gate(GateKind::X, &[0], &[]);

    let model = TimingModel::unit().with_decode_duration(5.0);
    let s = schedule(&c, &model).unwrap();
    approx(s.timing(h).end, 1.0);
    approx(s.timing(d).start, 1.0);
    approx(s.timing(d).end, 6.0);
    approx(s.timing(x).start, 6.0);
    approx(s.makespan(), 7.0);
}
