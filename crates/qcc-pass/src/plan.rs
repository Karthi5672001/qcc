//! Sparse, deterministic rewrite plans.

use qcc_core::{Circuit, GateKind, NodeId};

/// A gate to be inserted by a [`RewritePlan`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NewGate {
    pub kind: GateKind,
    pub qubits: [u32; 2],
    pub params: [f64; 3],
}

impl NewGate {
    /// Construct a one-qubit gate.
    ///
    /// # Panics
    /// Panics if `kind` is not a one-qubit gate or `params` has the wrong
    /// length.
    pub fn one_qubit(kind: GateKind, qubit: u32, params: &[f64]) -> Self {
        assert_eq!(kind.arity(), 1, "{} is not a one-qubit gate", kind.name());
        assert_eq!(
            params.len(),
            kind.num_params() as usize,
            "{} expects {} parameter(s)",
            kind.name(),
            kind.num_params()
        );
        let mut p = [0.0; 3];
        p[..params.len()].copy_from_slice(params);
        Self {
            kind,
            qubits: [qubit, 0],
            params: p,
        }
    }

    /// Construct a two-qubit gate.
    ///
    /// # Panics
    /// Panics if `kind` is not a two-qubit gate or `params` has the wrong
    /// length.
    pub fn two_qubit(kind: GateKind, a: u32, b: u32, params: &[f64]) -> Self {
        assert_eq!(kind.arity(), 2, "{} is not a two-qubit gate", kind.name());
        assert_eq!(
            params.len(),
            kind.num_params() as usize,
            "{} expects {} parameter(s)",
            kind.name(),
            kind.num_params()
        );
        let mut p = [0.0; 3];
        p[..params.len()].copy_from_slice(params);
        Self {
            kind,
            qubits: [a, b],
            params: p,
        }
    }

    /// Number of qubit operands.
    pub fn arity(&self) -> usize {
        self.kind.arity() as usize
    }

    /// The operand qubits.
    pub fn qubits(&self) -> &[u32] {
        &self.qubits[..self.arity()]
    }

    /// The real parameters.
    pub fn params(&self) -> &[f64] {
        &self.params[..self.kind.num_params() as usize]
    }
}

/// A sparse rewrite plan against a circuit's arena indices.
///
/// * `removed`: node ids to delete (sorted and deduplicated when applied).
/// * `inserts`: gates to emit at an anchor's position, where the anchor must
///   be a removed node. Multiple inserts at one anchor are emitted in the
///   order they were added (the sort is stable).
///
/// Planning only reads the circuit, so plans can be computed in parallel;
/// [`RewritePlan::apply`] is a single-threaded, deterministic rebuild.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RewritePlan {
    removed: Vec<u32>,
    inserts: Vec<(u32, NewGate)>,
}

impl RewritePlan {
    /// Create an empty plan.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the plan changes nothing.
    pub fn is_empty(&self) -> bool {
        self.removed.is_empty()
    }

    /// Number of nodes the plan removes.
    pub fn removed_count(&self) -> usize {
        self.removed.len()
    }

    /// Number of gates the plan inserts.
    pub fn inserted_count(&self) -> usize {
        self.inserts.len()
    }

    /// Mark `nodes` for removal.
    pub fn remove(&mut self, nodes: &[NodeId]) {
        self.removed.extend(nodes.iter().map(|n| n.0));
    }

    /// Insert `gate` at the position of `anchor` (which must be removed too).
    pub fn insert(&mut self, anchor: NodeId, gate: NewGate) {
        self.inserts.push((anchor.0, gate));
    }

    /// Net change in node count if this plan is applied.
    pub fn node_delta(&self) -> isize {
        self.inserts.len() as isize - self.removed.len() as isize
    }

    /// Apply the plan, rebuilding the arena in program order.
    ///
    /// Kept nodes are re-emitted in their original order; removed nodes are
    /// skipped (with any anchored inserts emitted in their place).
    pub fn apply(mut self, circuit: &mut Circuit) {
        if self.is_empty() {
            debug_assert!(self.inserts.is_empty(), "inserts require a removed anchor");
            return;
        }
        let old_len = circuit.len() as u32;
        self.removed.sort_unstable();
        self.removed.dedup();
        self.inserts.sort_by_key(|(anchor, _)| *anchor);

        debug_assert!(self.removed.iter().all(|&id| id < old_len));
        debug_assert!(
            self.inserts
                .iter()
                .all(|(anchor, _)| self.removed.binary_search(anchor).is_ok())
        );

        let mut rebuilt = Circuit::new(circuit.num_qubits(), circuit.num_clbits());
        for policy in circuit.cert_policies() {
            rebuilt.add_cert_policy(*policy);
        }
        let mut ri = 0usize;
        let mut ii = 0usize;
        for i in 0..old_len {
            if ri < self.removed.len() && self.removed[ri] == i {
                ri += 1;
                while ii < self.inserts.len() && self.inserts[ii].0 == i {
                    let gate = self.inserts[ii].1;
                    rebuilt.add_gate(gate.kind, gate.qubits(), gate.params());
                    ii += 1;
                }
                continue;
            }
            let node = circuit.get(NodeId(i));
            if let Some(g) = node.op.as_gate() {
                rebuilt.add_gate(g, node.qubits, node.params);
            } else if node.is_measure() {
                rebuilt.add_measure(node.qubits[0], node.clbits[0]);
            } else if node.is_reset() {
                rebuilt.add_reset(node.qubits[0]);
            } else if node.is_barrier() {
                rebuilt.add_barrier(node.qubits);
            } else if node.is_if() {
                rebuilt.add_if(node.condition.expect("if node must have a condition"));
            } else if node.is_end_if() {
                rebuilt.add_end_if();
            } else if node.is_decode() {
                rebuilt.add_decode(
                    node.cert_policy
                        .expect("decode node carries a policy index"),
                    node.qubits,
                );
            } else {
                unreachable!("unknown operation in circuit arena");
            }
        }
        debug_assert_eq!(ri, self.removed.len());
        debug_assert_eq!(ii, self.inserts.len());
        debug_assert_eq!(rebuilt.validate(), Ok(()));
        *circuit = rebuilt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcc_core::GateKind::{Cx, H, X, Z};

    #[test]
    fn insert_and_remove_rebuild_in_program_order() {
        let mut c = Circuit::new(2, 0);
        c.add_gate(H, &[0], &[]);
        c.add_gate(X, &[1], &[]);
        c.add_gate(Z, &[0], &[]);
        // Replace H (node 0) with two gates, drop X (node 1), keep Z.
        let mut plan = RewritePlan::new();
        plan.remove(&[NodeId(0)]);
        plan.insert(NodeId(0), NewGate::one_qubit(H, 0, &[]));
        plan.insert(NodeId(0), NewGate::two_qubit(Cx, 0, 1, &[]));
        plan.remove(&[NodeId(1)]);
        assert_eq!(plan.node_delta(), 0); // -2 + 2
        plan.apply(&mut c);
        c.validate().unwrap();
        let kinds: Vec<_> = c.iter().map(|n| n.gate().unwrap()).collect();
        assert_eq!(kinds, vec![H, Cx, Z]);
        assert_eq!(c.get(NodeId(1)).qubits, &[0, 1]);
    }

    #[test]
    fn removes_only_works_and_empty_plan_is_a_no_op() {
        let mut c = Circuit::new(2, 0);
        c.add_gate(H, &[0], &[]);
        c.add_gate(X, &[1], &[]);
        let before = c.clone();
        RewritePlan::new().apply(&mut c);
        assert_eq!(c, before);

        let mut plan = RewritePlan::new();
        plan.remove(&[NodeId(1)]);
        plan.apply(&mut c);
        assert_eq!(c.len(), 1);
        assert_eq!(c.get(NodeId(0)).gate(), Some(H));
    }

    #[test]
    fn unsorted_inputs_are_normalized() {
        let mut c = Circuit::new(1, 0);
        for _ in 0..4 {
            c.add_gate(X, &[0], &[]);
        }
        let mut plan = RewritePlan::new();
        plan.remove(&[NodeId(3)]);
        plan.remove(&[NodeId(1)]);
        plan.insert(NodeId(1), NewGate::one_qubit(H, 0, &[]));
        plan.apply(&mut c);
        let kinds: Vec<_> = c.iter().map(|n| n.gate().unwrap()).collect();
        assert_eq!(kinds, vec![X, H, X]);
    }

    #[test]
    fn preserves_measure_reset_barrier_and_guards() {
        use qcc_core::Condition;
        let mut c = Circuit::new(1, 2);
        c.add_gate(H, &[0], &[]);
        c.add_barrier(&[0]);
        c.add_measure(0, 0);
        c.add_reset(0);
        c.add_if(Condition {
            offset: 0,
            width: 2,
            value: 1,
        });
        c.add_gate(X, &[0], &[]);
        c.add_end_if();
        c.add_gate(H, &[0], &[]);
        let mut plan = RewritePlan::new();
        plan.remove(&[NodeId(0)]); // drop the first H
        plan.apply(&mut c);
        c.validate().unwrap();
        assert_eq!(c.len(), 7);
        let nodes: Vec<_> = c.iter().collect();
        assert!(nodes[0].is_barrier());
        assert!(nodes[1].is_measure());
        assert!(nodes[2].is_reset());
        assert!(nodes[3].is_if());
        assert_eq!(
            nodes[3].condition,
            Some(Condition {
                offset: 0,
                width: 2,
                value: 1
            })
        );
        assert_eq!(nodes[4].gate(), Some(X));
        assert!(nodes[5].is_end_if());
        assert_eq!(nodes[6].gate(), Some(H));
    }
}
