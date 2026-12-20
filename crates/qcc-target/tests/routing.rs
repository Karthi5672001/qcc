use qcc_core::random::{RandomCircuitConfig, random_circuit, rng};
use qcc_core::{C64, Circuit, Condition, GateKind};
use qcc_sim::run_statevector;
use qcc_synth::NativeBasis;
use qcc_target::{
    CouplingMap, Layout, LayoutStrategy, MapError, Target, TargetViolation, TranspileOptions,
    route, transpile,
};
use qcc_verify::unitary_matrix;

fn embed_basis(logical_index: usize, layout: &Layout) -> usize {
    let mut physical = 0usize;
    for logical in 0..layout.num_logical() {
        let bit = (logical_index >> logical) & 1;
        let p = layout.physical_of(logical as u32) as usize;
        physical |= bit << p;
    }
    physical
}

/// Compare a physical circuit to a logical circuit under initial/final layouts,
/// assuming all physical ancillas start in |0> and end in |0>.
fn logical_equiv(
    logical: &Circuit,
    physical: &Circuit,
    initial: &Layout,
    final_layout: &Layout,
    tol: f64,
) {
    let n = logical.num_qubits() as usize;
    let dim_l = 1usize << n;
    let dim_p = 1usize << physical.num_qubits();
    let ul = unitary_matrix(logical).unwrap();
    let up = unitary_matrix(physical).unwrap();
    assert_eq!(ul.len(), dim_l * dim_l);
    assert_eq!(up.len(), dim_p * dim_p);

    let mut inner = C64::new(0.0, 0.0);
    let mut norm = 0.0;
    for k in 0..dim_l {
        let pout = embed_basis(k, final_layout);
        for j in 0..dim_l {
            let pin = embed_basis(j, initial);
            let a = ul[k * dim_l + j];
            let b = up[pout * dim_p + pin];
            inner += a.conj() * b;
            norm += a.norm_sqr();
        }
    }
    assert!(inner.norm() > 1e-12, "routed unitary has zero overlap");
    let phase = inner / norm;
    let phase = phase / phase.norm();
    let mut max_err: f64 = 0.0;
    for k in 0..dim_l {
        let pout = embed_basis(k, final_layout);
        for j in 0..dim_l {
            let pin = embed_basis(j, initial);
            let a = ul[k * dim_l + j];
            let b = up[pout * dim_p + pin];
            max_err = max_err.max((b - phase * a).norm());
        }
    }
    assert!(
        max_err <= tol,
        "routed circuit differs: max error {max_err:e}, overlap {:e}",
        inner.norm() / norm
    );
}

#[test]
fn routes_non_adjacent_gates_on_a_line() {
    let coupling = CouplingMap::line(3);
    let layout = Layout::trivial(3, 3).unwrap();
    let mut c = Circuit::new(3, 0);
    c.add_gate(GateKind::Cx, &[0, 2], &[]);
    let res = route(&c, &coupling, &layout).unwrap();
    res.circuit.validate().unwrap();
    assert_eq!(res.swaps_inserted, 1);
    assert_eq!(res.initial_layout.logical_to_physical(), &[0, 1, 2]);
    assert_eq!(res.final_layout.logical_to_physical(), &[1, 0, 2]);
    logical_equiv(
        &c,
        &res.circuit,
        &res.initial_layout,
        &res.final_layout,
        1e-12,
    );

    // Reverse operand order must preserve control/target semantics.
    let mut c = Circuit::new(3, 0);
    c.add_gate(GateKind::Cx, &[2, 0], &[]);
    let res = route(&c, &coupling, &layout).unwrap();
    assert_eq!(res.swaps_inserted, 1);
    logical_equiv(
        &c,
        &res.circuit,
        &res.initial_layout,
        &res.final_layout,
        1e-12,
    );
}

#[test]
fn transpiles_random_circuits_to_multiple_architectures() {
    let bases = [
        NativeBasis::rz_ry_cx(),
        NativeBasis::rz_rx_cz(),
        NativeBasis::u3_cx(),
        NativeBasis::rz_ry_cz(),
    ];
    let targets = [
        Target::line(4, bases[0]),
        Target::ring(4, bases[1]),
        Target::grid(2, 2, bases[2]),
        Target::star(4, bases[3]),
        Target::new(CouplingMap::complete(4), bases[0]),
    ];
    for (seed, target) in targets.iter().enumerate() {
        let cfg = RandomCircuitConfig::general(4, 60);
        let logical = random_circuit(seed as u64 + 100, &cfg);
        let result = transpile(&logical, target, &TranspileOptions::default()).unwrap();
        result.circuit.validate().unwrap();
        target.validate_circuit(&result.circuit).unwrap();
        logical_equiv(
            &logical,
            &result.circuit,
            &result.initial_layout,
            &result.final_layout,
            1e-9,
        );
    }
}

#[test]
fn transpiles_with_extra_physical_qubits_and_fixed_layout() {
    let target = Target::line(5, NativeBasis::rz_ry_cx());
    let logical = random_circuit(42, &RandomCircuitConfig::general(4, 35));
    let result = transpile(
        &logical,
        &target,
        &TranspileOptions {
            layout: LayoutStrategy::Greedy,
        },
    )
    .unwrap();
    target.validate_circuit(&result.circuit).unwrap();
    logical_equiv(
        &logical,
        &result.circuit,
        &result.initial_layout,
        &result.final_layout,
        1e-9,
    );

    let result = transpile(
        &logical,
        &target,
        &TranspileOptions {
            layout: LayoutStrategy::Fixed(vec![4, 3, 2, 1]),
        },
    )
    .unwrap();
    target.validate_circuit(&result.circuit).unwrap();
    assert_eq!(result.initial_layout.logical_to_physical(), &[4, 3, 2, 1]);
    logical_equiv(
        &logical,
        &result.circuit,
        &result.initial_layout,
        &result.final_layout,
        1e-9,
    );
}

#[test]
fn routing_errors_for_bad_layouts_and_disconnected_targets() {
    let line3 = CouplingMap::line(3);
    let layout3 = Layout::trivial(3, 3).unwrap();
    let c = Circuit::new(4, 0);
    assert!(matches!(
        route(&c, &line3, &layout3),
        Err(MapError::LayoutLength { expected: 4, .. })
    ));
    let layout4 = Layout::trivial(4, 4).unwrap();
    let line3_for_four = CouplingMap::line(3);
    assert!(matches!(
        route(&c, &line3_for_four, &layout4),
        Err(MapError::PhysicalCountMismatch { .. })
    ));

    let disconnected = CouplingMap::from_edges(4, &[(0, 1), (2, 3)]).unwrap();
    let layout4 = Layout::trivial(4, 4).unwrap();
    let mut c = Circuit::new(4, 0);
    c.add_gate(GateKind::Cx, &[0, 2], &[]);
    assert!(matches!(
        route(&c, &disconnected, &layout4),
        Err(MapError::NoRoute { .. })
    ));

    let too_big = random_circuit(1, &RandomCircuitConfig::general(5, 10));
    let target = Target::line(4, NativeBasis::rz_ry_cx());
    assert!(matches!(
        transpile(&too_big, &target, &TranspileOptions::default()),
        Err(MapError::TooManyQubits {
            logical: 5,
            physical: 4
        })
    ));
}

#[test]
fn target_compliance_checker_reports_violations() {
    let target = Target::line(3, NativeBasis::u3_cx());
    let mut c = Circuit::new(3, 0);
    c.add_gate(GateKind::Cx, &[0, 2], &[]);
    assert!(matches!(
        target.validate_circuit(&c),
        Err(TargetViolation::NonAdjacent { .. })
    ));
    let mut c = Circuit::new(3, 0);
    c.add_gate(GateKind::H, &[0], &[]);
    assert!(matches!(
        target.validate_circuit(&c),
        Err(TargetViolation::NonNativeGate { .. })
    ));
    let mut c = Circuit::new(4, 0);
    c.add_gate(GateKind::Cx, &[0, 3], &[]);
    assert!(matches!(
        target.validate_circuit(&c),
        Err(TargetViolation::QubitOutOfRange { .. })
    ));
    // A compliant circuit passes.
    let mut c = Circuit::new(3, 0);
    c.add_gate(GateKind::U3, &[0], &[0.2, 0.3, 0.4]);
    c.add_gate(GateKind::Cx, &[1, 2], &[]);
    target.validate_circuit(&c).unwrap();
}

fn compare_dynamic_states(logical: &Circuit, physical: &Circuit, final_layout: &Layout, tol: f64) {
    for seed in 0..24u64 {
        let mut rng_l = rng(seed);
        let mut rng_p = rng(seed);
        let sim_l = run_statevector(logical, &mut rng_l).unwrap();
        let sim_p = run_statevector(physical, &mut rng_p).unwrap();
        assert_eq!(
            sim_l.outcomes.len(),
            sim_p.outcomes.len(),
            "seed {seed}: outcome count mismatch"
        );
        for (a, b) in sim_l.outcomes.iter().zip(sim_p.outcomes.iter()) {
            assert_eq!(a.clbit, b.clbit, "seed {seed}: clbit mismatch");
            assert_eq!(a.outcome, b.outcome, "seed {seed}: outcome mismatch");
        }
        let n = logical.num_qubits() as usize;
        let dim = 1usize << n;
        let mut inner = C64::new(0.0, 0.0);
        let mut norm = 0.0;
        for k in 0..dim {
            let p = embed_basis(k, final_layout);
            let a = sim_l.state.amplitude(k);
            let b = sim_p.state.amplitude(p);
            inner += a.conj() * b;
            norm += a.norm_sqr();
        }
        assert!(inner.norm() > 1e-12, "seed {seed}: zero state overlap");
        let phase = inner / norm;
        let phase = phase / phase.norm();
        let mut max_err: f64 = 0.0;
        for k in 0..dim {
            let p = embed_basis(k, final_layout);
            let a = sim_l.state.amplitude(k);
            let b = sim_p.state.amplitude(p);
            max_err = max_err.max((b - phase * a).norm());
        }
        assert!(max_err <= tol, "seed {seed}: state error {max_err:e}");
    }
}

#[test]
fn preserves_dynamic_circuits_barriers_resets_and_guards() {
    let target = Target::line(3, NativeBasis::rz_ry_cx());
    let mut c = Circuit::new(3, 3);
    c.add_gate(GateKind::H, &[0], &[]);
    c.add_gate(GateKind::H, &[1], &[]);
    c.add_gate(GateKind::H, &[2], &[]);
    c.add_measure(0, 0);
    c.add_barrier(&[0, 2]);
    c.add_reset(1);
    c.add_gate(GateKind::Rz, &[2], &[0.3]);
    c.add_if(Condition {
        offset: 0,
        width: 1,
        value: 1,
    });
    // Non-adjacent gates inside the guard force conditional SWAPs and
    // restoration before endif.
    c.add_gate(GateKind::Cx, &[2, 0], &[]);
    c.add_gate(GateKind::H, &[1], &[]);
    c.add_gate(GateKind::Cx, &[0, 2], &[]);
    c.add_end_if();
    // Non-adjacent gate after the guard relies on the restored layout.
    c.add_gate(GateKind::Cx, &[2, 0], &[]);
    c.add_gate(GateKind::Rz, &[0], &[-0.7]);
    c.add_measure(2, 2);

    let result = transpile(
        &c,
        &target,
        &TranspileOptions {
            layout: LayoutStrategy::Fixed(vec![0, 1, 2]),
        },
    )
    .unwrap();
    result.circuit.validate().unwrap();
    target.validate_circuit(&result.circuit).unwrap();
    // The guarded region must actually have needed routing swaps.
    assert!(result.swaps_inserted >= 2);
    compare_dynamic_states(&c, &result.circuit, &result.final_layout, 1e-9);
}

#[test]
fn guarded_region_layout_restoration_holds_for_both_branches() {
    let target = Target::line(4, NativeBasis::rz_rx_cz());
    // Deterministic branch-on and branch-off variants.
    for (prep, expected_outcome) in [(Some(GateKind::X), true), (None, false)] {
        let mut c = Circuit::new(4, 2);
        if let Some(g) = prep {
            c.add_gate(g, &[0], &[]);
        }
        c.add_measure(0, 0);
        c.add_if(Condition {
            offset: 0,
            width: 1,
            value: 1,
        });
        // Nested guarded region with non-adjacent gates on a line of 4.
        c.add_gate(GateKind::Cx, &[3, 0], &[]);
        c.add_if(Condition {
            offset: 0,
            width: 1,
            value: 1,
        });
        c.add_gate(GateKind::Cx, &[1, 3], &[]);
        c.add_end_if();
        c.add_gate(GateKind::Cx, &[0, 2], &[]);
        c.add_end_if();
        c.add_gate(GateKind::Cx, &[2, 0], &[]);
        let result = transpile(&c, &target, &TranspileOptions::default()).unwrap();
        target.validate_circuit(&result.circuit).unwrap();
        let mut rng_l = rng(11);
        let mut rng_p = rng(11);
        let sim_l = run_statevector(&c, &mut rng_l).unwrap();
        let sim_p = run_statevector(&result.circuit, &mut rng_p).unwrap();
        assert_eq!(sim_l.outcomes.len(), 1);
        assert_eq!(sim_l.outcomes[0].outcome, expected_outcome);
        assert_eq!(sim_l.outcomes.len(), sim_p.outcomes.len());
        assert_eq!(sim_l.outcomes[0].outcome, sim_p.outcomes[0].outcome);
        // Final logical state is all-zero in both cases; check the mapped
        // physical state agrees up to phase.
        let n = 4usize;
        let dim = 1usize << n;
        let mut inner = C64::new(0.0, 0.0);
        for k in 0..dim {
            let p = embed_basis(k, &result.final_layout);
            inner += sim_l.state.amplitude(k).conj() * sim_p.state.amplitude(p);
        }
        let phase = inner / inner.norm();
        for k in 0..dim {
            let p = embed_basis(k, &result.final_layout);
            let a = sim_l.state.amplitude(k);
            let b = sim_p.state.amplitude(p);
            assert!((b - phase * a).norm() < 1e-9);
        }
    }
}

#[test]
fn transpiles_a_larger_circuit_on_a_grid() {
    let target = Target::grid(4, 4, NativeBasis::rz_ry_cx());
    let logical = random_circuit(99, &RandomCircuitConfig::general(16, 600));
    let result = transpile(&logical, &target, &TranspileOptions::default()).unwrap();
    result.circuit.validate().unwrap();
    target.validate_circuit(&result.circuit).unwrap();
    assert!(result.circuit.len() >= logical.len());
    assert!(result.swaps_inserted > 0);
}

#[test]
fn restore_layout_returns_logical_qubits_to_initial_positions() {
    use qcc_target::restore_layout;

    let coupling = CouplingMap::line(3);
    let initial = Layout::trivial(3, 3).unwrap();
    let mut logical = Circuit::new(3, 0);
    logical.add_gate(GateKind::Cx, &[0, 2], &[]);
    logical.add_gate(GateKind::Rz, &[1], &[0.3]);
    let routed = route(&logical, &coupling, &initial).unwrap();
    assert_ne!(routed.final_layout, initial);
    let restored =
        restore_layout(&routed.circuit, &coupling, &routed.final_layout, &initial).unwrap();
    assert_eq!(restored.layout, initial);
    restored.circuit.validate().unwrap();
    assert!(restored.swaps_inserted > 0);
    for node in restored.circuit.iter() {
        if node.op.as_gate() == Some(GateKind::Swap) {
            assert!(coupling.is_adjacent(node.qubits[0], node.qubits[1]));
        }
    }
    logical_equiv(&logical, &restored.circuit, &initial, &initial, 1e-12);

    // Disconnected two-component architecture: restoration must stay inside
    // each component and still restore all logical tokens.
    let coupling = CouplingMap::from_edges(6, &[(0, 1), (1, 2), (3, 4), (4, 5)]).unwrap();
    let initial = Layout::trivial(6, 6).unwrap();
    let mut logical = Circuit::new(6, 0);
    logical.add_gate(GateKind::Cx, &[0, 2], &[]);
    logical.add_gate(GateKind::Cx, &[3, 5], &[]);
    let routed = route(&logical, &coupling, &initial).unwrap();
    let restored =
        restore_layout(&routed.circuit, &coupling, &routed.final_layout, &initial).unwrap();
    assert_eq!(restored.layout, initial);
    restored.circuit.validate().unwrap();
    for node in restored.circuit.iter() {
        if node.op.as_gate() == Some(GateKind::Swap) {
            assert!(coupling.is_adjacent(node.qubits[0], node.qubits[1]));
        }
    }
    logical_equiv(&logical, &restored.circuit, &initial, &initial, 1e-12);
}

#[test]
fn restore_layout_handles_unused_physical_qubits() {
    use qcc_target::restore_layout;

    let coupling = CouplingMap::line(5);
    let initial = Layout::trivial(3, 5).unwrap();
    let mut logical = Circuit::new(3, 0);
    logical.add_gate(GateKind::Cx, &[0, 2], &[]);
    logical.add_gate(GateKind::H, &[1], &[]);
    let routed = route(&logical, &coupling, &initial).unwrap();
    let restored =
        restore_layout(&routed.circuit, &coupling, &routed.final_layout, &initial).unwrap();
    assert_eq!(restored.layout, initial);
    restored.circuit.validate().unwrap();
    logical_equiv(&logical, &restored.circuit, &initial, &initial, 1e-12);
}
