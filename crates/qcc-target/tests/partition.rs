use qcc_core::{Circuit, Condition, GateKind};
use qcc_target::{CouplingMap, MapError, ModuleMap, partition};
use qcc_verify::check_unitary_equiv;

#[test]
fn contiguous_maps_and_validation() {
    let m = ModuleMap::contiguous(5, 2).unwrap();
    assert_eq!(m.num_modules(), 2);
    assert_eq!(m.num_qubits(), 5);
    assert_eq!(m.module_qubits(0), 0..3);
    assert_eq!(m.module_qubits(1), 3..5);
    assert_eq!(m.module_of(0), 0);
    assert_eq!(m.module_of(2), 0);
    assert_eq!(m.module_of(3), 1);
    assert_eq!(m.module_of(4), 1);

    let m = ModuleMap::from_boundaries(vec![0, 1, 4], 4).unwrap();
    assert_eq!(m.module_of(0), 0);
    assert_eq!(m.module_of(1), 1);
    assert_eq!(m.module_of(3), 1);

    for bad in [
        ModuleMap::from_boundaries(vec![1, 4], 4),
        ModuleMap::from_boundaries(vec![0, 2, 2, 4], 4),
        ModuleMap::from_boundaries(vec![0, 5], 4),
        ModuleMap::from_boundaries(vec![0, 2], 4),
        ModuleMap::contiguous(4, 0),
        ModuleMap::contiguous(2, 3),
    ] {
        assert!(matches!(bad, Err(MapError::InvalidModuleMap { .. })));
    }
}

#[test]
fn coupling_components_become_modules() {
    let line = CouplingMap::line(4);
    let m = ModuleMap::from_coupling(&line);
    assert_eq!(m.num_modules(), 1);
    let split = CouplingMap::from_edges(6, &[(0, 1), (1, 2), (4, 5)]).unwrap();
    let m = ModuleMap::from_coupling(&split);
    // {0,1,2}, isolated {3}, and {4,5}.
    assert_eq!(m.num_modules(), 3);
    assert_eq!(m.module_of(0), m.module_of(2));
    assert_eq!(m.module_of(4), m.module_of(5));
    assert_ne!(m.module_of(2), m.module_of(3));
    assert_ne!(m.module_of(3), m.module_of(4));
}

#[test]
fn local_gates_partition_and_reassemble_equivalently() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(GateKind::H, &[0], &[]);
    c.add_gate(GateKind::Cx, &[0, 1], &[]);
    c.add_gate(GateKind::Rz, &[1], &[0.3]);
    c.add_gate(GateKind::Cx, &[2, 3], &[]);
    c.add_gate(GateKind::U3, &[2], &[0.1, 0.2, 0.3]);
    c.add_gate(GateKind::Cz, &[2, 3], &[]);
    let map = ModuleMap::contiguous(4, 2).unwrap();
    let part = partition(&c, &map).unwrap();
    assert!(part.remote.is_empty());
    assert_eq!(part.modules.len(), 2);
    for m in &part.modules {
        m.validate().unwrap();
    }
    // Modules act on disjoint qubits, so concatenating them preserves the
    // unitary.
    let mut merged = Circuit::new(4, 0);
    for m in &part.modules {
        for node in m.iter() {
            if let Some(kind) = node.op.as_gate() {
                merged.add_gate(kind, node.qubits, node.params);
            }
        }
    }
    let report = check_unitary_equiv(&c, &merged, 1e-12).unwrap();
    assert!(report.equivalent, "max error {:e}", report.max_error);
}

#[test]
fn cross_module_gates_are_reported_not_duplicated() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(GateKind::Cx, &[0, 2], &[]);
    c.add_gate(GateKind::H, &[1], &[]);
    c.add_gate(GateKind::Rzz, &[1, 3], &[0.5]);
    let map = ModuleMap::contiguous(4, 2).unwrap();
    let part = partition(&c, &map).unwrap();
    assert_eq!(part.remote.len(), 2);
    assert_eq!(part.remote[0].kind, GateKind::Cx);
    assert_eq!(part.remote[0].modules, [0, 1]);
    assert_eq!(part.remote[0].qubits, [0, 2]);
    assert_eq!(part.remote[1].kind, GateKind::Rzz);
    assert_eq!(part.remote[1].params, vec![0.5]);
    // Only the local H survives in the modules.
    assert_eq!(part.modules[0].len(), 1);
    assert_eq!(part.modules[1].len(), 0);
    assert_eq!(
        part.modules[0].get(qcc_core::NodeId(0)).op.as_gate(),
        Some(GateKind::H)
    );
}

#[test]
fn barriers_split_and_classical_ops_follow_their_qubit() {
    let mut c = Circuit::new(4, 2);
    c.add_barrier(&[0, 3]);
    c.add_measure(3, 1);
    c.add_reset(0);
    let map = ModuleMap::contiguous(4, 2).unwrap();
    let part = partition(&c, &map).unwrap();
    let m0: Vec<_> = part.modules[0].iter().collect();
    let m1: Vec<_> = part.modules[1].iter().collect();
    assert_eq!(m0.len(), 2);
    assert!(m0[0].is_barrier());
    assert_eq!(m0[0].qubits, &[0]);
    assert!(m0[1].is_reset());
    assert_eq!(m1.len(), 2);
    assert!(m1[0].is_barrier());
    assert_eq!(m1[0].qubits, &[3]);
    assert!(m1[1].is_measure());
    assert_eq!(m1[1].clbits, &[1]);
}

#[test]
fn rejects_guards_and_mismatched_qubit_counts() {
    let mut c = Circuit::new(2, 1);
    c.add_if(Condition {
        offset: 0,
        width: 1,
        value: 1,
    });
    c.add_gate(GateKind::X, &[0], &[]);
    c.add_end_if();
    let map = ModuleMap::contiguous(2, 1).unwrap();
    assert!(matches!(
        partition(&c, &map),
        Err(MapError::InvalidModuleMap { .. })
    ));
    let c = Circuit::new(3, 0);
    assert!(matches!(
        partition(&c, &map),
        Err(MapError::InvalidModuleMap { .. })
    ));
}
