//! Single-qubit gate fusion.

use crate::u3::{identity2, mul2, unitary_to_u3};
use qcc_core::{Circuit, GateKind, GateMatrix, NodeId, gate_matrix};
use qcc_pass::{AnalysisCache, NewGate, Pass, PlanCtx, RewritePlan, WireIndex, map};

/// Fuses every maximal chain of adjacent single-qubit gates into one `U3`
/// (dropping the chain when its product is the identity up to global phase)
/// and removes lone `I` gates.
///
/// Adjacency is wire adjacency from [`WireIndex`]: gates on other qubits
/// between two chain members are commuted past for free. Guarded regions,
/// barriers, measurements and resets fence chains. Decisions for the chains
/// are computed in parallel and collected in chain order, so the plan (and
/// therefore the output) is identical with and without the `parallel` feature.
pub struct Fuse1q;

enum Fused {
    Drop,
    Replace(NewGate),
}

fn is_scalar_multiple_of_identity(u: &crate::u3::M2) -> bool {
    const EPS: f64 = 1e-12;
    u[0][1].norm() <= EPS && u[1][0].norm() <= EPS && (u[0][0] - u[1][1]).norm() <= EPS
}

fn fuse_chain(circuit: &Circuit, chain: &[NodeId]) -> Fused {
    debug_assert!(!chain.is_empty());
    if chain.len() == 1 {
        // Only lone `I` gates are handed to this function as single-node chains.
        debug_assert_eq!(circuit.get(chain[0]).gate(), Some(GateKind::I));
        return Fused::Drop;
    }
    let qubit = circuit.get(chain[0]).qubits[0];
    // Product in application order: U = U_k ... U_1.
    let mut u = identity2();
    for &id in chain {
        let node = circuit.get(id);
        let kind = node.op.as_gate().expect("chain contains only gates");
        let GateMatrix::One(m) = gate_matrix(kind, node.params) else {
            unreachable!("one-qubit gate must have a one-qubit matrix");
        };
        u = mul2(&m, &u);
    }
    if is_scalar_multiple_of_identity(&u) {
        return Fused::Drop;
    }
    let (theta, phi, lambda) = unitary_to_u3(&u);
    Fused::Replace(NewGate::one_qubit(
        GateKind::U3,
        qubit,
        &[theta, phi, lambda],
    ))
}

impl Pass for Fuse1q {
    fn name(&self) -> &'static str {
        "fuse-1q"
    }

    fn prepare(&self, cache: &mut AnalysisCache, circuit: &Circuit) {
        cache.get::<WireIndex>(circuit);
    }

    fn plan(&self, cx: &PlanCtx<'_>) -> RewritePlan {
        let circuit = cx.circuit();
        let wires = cx.analysis::<WireIndex>();
        let n = circuit.len();
        let mut consumed = vec![false; n];
        let mut chains: Vec<Vec<NodeId>> = Vec::new();

        // Collect maximal 1-qubit chains in program order.
        for i in 0..n {
            if consumed[i] {
                continue;
            }
            let id = NodeId(i as u32);
            if wires.is_guarded(id) {
                continue;
            }
            let node = circuit.get(id);
            let Some(kind) = node.op.as_gate() else {
                continue;
            };
            if kind.arity() != 1 {
                continue;
            }
            consumed[i] = true;
            let mut chain = vec![id];
            let mut cur = id;
            while let Some(nx) = wires.next(cur, 0) {
                let ni = nx.0 as usize;
                if consumed[ni] || wires.is_guarded(nx) {
                    break;
                }
                let nn = circuit.get(nx);
                let Some(nk) = nn.op.as_gate() else {
                    break;
                };
                if nk.arity() != 1 {
                    break;
                }
                consumed[ni] = true;
                chain.push(nx);
                cur = nx;
            }
            if chain.len() >= 2 || kind == GateKind::I {
                chains.push(chain);
            }
        }

        // Fuse chains in parallel; `map` preserves chain order.
        let decisions = map(&chains, |chain| fuse_chain(circuit, chain));

        let mut plan = RewritePlan::new();
        for (chain, decision) in chains.iter().zip(decisions) {
            plan.remove(chain);
            if let Fused::Replace(gate) = decision {
                plan.insert(chain[0], gate);
            }
        }
        plan
    }
}
