//! Layout-aware routing: insert SWAPs so every two-qubit gate acts on coupled
//! physical qubits.
//!
//! The router is deterministic. For a non-adjacent two-qubit gate it follows a
//! deterministic shortest path in the coupling graph and moves the first
//! logical operand along the path until the two operands are adjacent. Every
//! inserted SWAP is a genuine physical `swap` gate on a graph edge.
//!
//! Classically guarded regions need special care: a SWAP executed inside an
//! `if` region changes the physical location of logical qubits only when the
//! condition holds. The router therefore records the SWAPs inserted directly
//! in each guarded region and appends their inverse (the same physical SWAPs
//! in reverse order) before the matching `endif`. Thus the physical layout is
//! the same after the region whether or not the branch executed, while the
//! logical transformation inside the branch is exactly the original one.

use crate::layout::Layout;
use crate::topology::CouplingMap;
use crate::{MapError, RouteResult};
use qcc_core::{Circuit, GateKind, NodeId};
use std::collections::HashMap;

struct Router<'a> {
    coupling: &'a CouplingMap,
    layout: Layout,
    out: Circuit,
    swaps_inserted: usize,
    /// One swap log per currently-open guarded region. Nested regions restore
    /// their own layout before returning, so their swaps are not logged in the
    /// parent region.
    guard_logs: Vec<Vec<(u32, u32)>>,
    path_cache: HashMap<(u32, u32), Vec<u32>>,
}

impl<'a> Router<'a> {
    fn new(
        coupling: &'a CouplingMap,
        layout: Layout,
        num_clbits: u32,
        policies: &[qcc_core::CertPolicy],
    ) -> Self {
        let mut out = Circuit::new(coupling.num_qubits(), num_clbits);
        for policy in policies {
            out.add_cert_policy(*policy);
        }
        Self {
            coupling,
            layout,
            out,
            swaps_inserted: 0,
            guard_logs: Vec::new(),
            path_cache: HashMap::new(),
        }
    }

    fn do_swap(&mut self, a: u32, b: u32, record: bool) {
        if a == b {
            return;
        }
        self.out.add_gate(GateKind::Swap, &[a, b], &[]);
        self.layout.swap_physical(a, b);
        self.swaps_inserted += 1;
        if record {
            if let Some(log) = self.guard_logs.last_mut() {
                log.push((a, b));
            }
        }
    }

    fn shortest_path(&mut self, from: u32, to: u32) -> Result<Vec<u32>, MapError> {
        if let Some(path) = self.path_cache.get(&(from, to)) {
            return Ok(path.clone());
        }
        let path = self
            .coupling
            .shortest_path(from, to)
            .ok_or(MapError::NoRoute { from, to })?;
        self.path_cache.insert((from, to), path.clone());
        let reverse: Vec<u32> = path.iter().rev().copied().collect();
        self.path_cache.insert((to, from), reverse);
        Ok(path)
    }

    fn emit_two_qubit(
        &mut self,
        kind: GateKind,
        logical_a: u32,
        logical_b: u32,
        params: &[f64],
    ) -> Result<(), MapError> {
        let mut pa = self.layout.physical_of(logical_a);
        let pb = self.layout.physical_of(logical_b);
        if !self.coupling.is_adjacent(pa, pb) {
            let path = self.shortest_path(pa, pb)?;
            debug_assert!(path.len() >= 2);
            // Move logical_a from path[0] to path[len-2], leaving it adjacent
            // to logical_b at path[len-1].
            for i in 0..path.len().saturating_sub(2) {
                self.do_swap(path[i], path[i + 1], true);
            }
            pa = self.layout.physical_of(logical_a);
            debug_assert!(self.coupling.is_adjacent(pa, pb));
        }
        self.out.add_gate(kind, &[pa, pb], params);
        Ok(())
    }

    /// Route nodes starting at `start`. If `stop_at_endif` is set, returns the
    /// index of the matching `endif` without emitting it; otherwise an
    /// unmatched `endif` is an error.
    fn route_range(
        &mut self,
        circuit: &Circuit,
        mut i: usize,
        stop_at_endif: bool,
    ) -> Result<usize, MapError> {
        while i < circuit.len() {
            let node = circuit.get(NodeId(i as u32));
            if node.is_end_if() {
                if stop_at_endif {
                    return Ok(i);
                }
                return Err(MapError::UnbalancedConditional);
            }
            if node.is_if() {
                let cond = node.condition.expect("IF node must carry a condition");
                self.out.add_if(cond);
                self.guard_logs.push(Vec::new());
                let end_idx = self.route_range(circuit, i + 1, true)?;
                let swaps = self.guard_logs.pop().expect("guard log stack is balanced");
                // Undo the branch's layout permutation inside the branch so
                // the static layout after endif is independent of the branch.
                for &(a, b) in swaps.iter().rev() {
                    self.do_swap(a, b, false);
                }
                self.out.add_end_if();
                i = end_idx + 1;
                continue;
            }
            if let Some(kind) = node.op.as_gate() {
                match kind.arity() {
                    1 => {
                        let p = self.layout.physical_of(node.qubits[0]);
                        self.out.add_gate(kind, &[p], node.params);
                    }
                    2 => {
                        self.emit_two_qubit(kind, node.qubits[0], node.qubits[1], node.params)?;
                    }
                    _ => unreachable!("gates in the IR have arity at most two"),
                }
            } else if node.is_measure() {
                let p = self.layout.physical_of(node.qubits[0]);
                self.out.add_measure(p, node.clbits[0]);
            } else if node.is_reset() {
                let p = self.layout.physical_of(node.qubits[0]);
                self.out.add_reset(p);
            } else if node.is_barrier() {
                let mapped: Vec<u32> = node
                    .qubits
                    .iter()
                    .map(|&q| self.layout.physical_of(q))
                    .collect();
                self.out.add_barrier(&mapped);
            } else if node.is_decode() {
                // A classical fence: covered qubits are remapped to their
                // current physical locations; the policy table index is
                // preserved because the table was copied in order.
                let mapped: Vec<u32> = node
                    .qubits
                    .iter()
                    .map(|&q| self.layout.physical_of(q))
                    .collect();
                self.out.add_decode(
                    node.cert_policy
                        .expect("decode node carries a policy index"),
                    &mapped,
                );
            } else {
                unreachable!("if/endif handled above; unknown opcode in circuit");
            }
            i += 1;
        }
        if stop_at_endif {
            Err(MapError::UnbalancedConditional)
        } else {
            Ok(i)
        }
    }
}

/// Route `circuit` onto `coupling` using `initial_layout`.
///
/// The returned circuit acts on physical qubits; its logical qubit `l` starts
/// at `initial_layout.physical_of(l)` and ends at
/// `final_layout.physical_of(l)`. The circuit is not yet lowered to a native
/// gate basis; use [`crate::transpile`] for that.
pub fn route(
    circuit: &Circuit,
    coupling: &CouplingMap,
    initial_layout: &Layout,
) -> Result<RouteResult, MapError> {
    if initial_layout.num_logical() != circuit.num_qubits() as usize {
        return Err(MapError::LayoutLength {
            expected: circuit.num_qubits() as usize,
            got: initial_layout.num_logical(),
        });
    }
    if initial_layout.num_physical() != coupling.num_qubits() as usize {
        return Err(MapError::PhysicalCountMismatch {
            layout: initial_layout.num_physical() as u32,
            coupling: coupling.num_qubits(),
        });
    }
    let initial = initial_layout.clone();
    let mut router = Router::new(
        coupling,
        initial.clone(),
        circuit.num_clbits(),
        circuit.cert_policies(),
    );
    router.route_range(circuit, 0, false)?;
    let final_layout = router.layout;
    debug_assert_eq!(router.out.validate(), Ok(()));
    Ok(RouteResult {
        circuit: router.out,
        initial_layout: initial,
        final_layout,
        swaps_inserted: router.swaps_inserted,
    })
}
