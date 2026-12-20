//! Cancellation of adjacent self-inverse two-qubit gates.

use qcc_core::{Circuit, GateKind, NodeId};
use qcc_pass::{AnalysisCache, Pass, PlanCtx, RewritePlan, WireIndex};

fn is_self_inverse_2q(kind: GateKind) -> bool {
    matches!(kind, GateKind::Cx | GateKind::Cz | GateKind::Swap)
}

/// Whether two applications of `kind` cancel when applied in sequence.
///
/// `Cx` is directed (control, target); `Cz` and `Swap` are symmetric, so
/// reversed operand order still cancels.
fn forms_cancelling_pair(kind: GateKind, a: &[u32], b: &[u32]) -> bool {
    if !is_self_inverse_2q(kind) || a.len() != 2 || b.len() != 2 {
        return false;
    }
    if a == b {
        return true;
    }
    matches!(kind, GateKind::Cz | GateKind::Swap) && a[0] == b[1] && a[1] == b[0]
}

/// Cancels pairs of adjacent self-inverse two-qubit gates (`cx`, `cz`, `swap`)
/// that are consecutive on **both** of their wires. Gates on other qubits
/// between them in program order are commuted past for free.
///
/// Runs of four identical gates are cancelled pairwise. Guarded regions,
/// barriers, measurements and resets fence cancellation.
pub struct CancelPairs;

impl Pass for CancelPairs {
    fn name(&self) -> &'static str {
        "cancel-pairs"
    }

    fn prepare(&self, cache: &mut AnalysisCache, circuit: &Circuit) {
        cache.get::<WireIndex>(circuit);
    }

    fn plan(&self, cx: &PlanCtx<'_>) -> RewritePlan {
        let circuit = cx.circuit();
        let wires = cx.analysis::<WireIndex>();
        let n = circuit.len();
        let mut consumed = vec![false; n];
        let mut plan = RewritePlan::new();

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
            if !is_self_inverse_2q(kind) {
                continue;
            }
            // The very next node on both wires must be the same node.
            let (Some(n0), Some(n1)) = (wires.next(id, 0), wires.next(id, 1)) else {
                continue;
            };
            if n0 != n1 {
                continue;
            }
            let j = n0.0 as usize;
            if consumed[j] || wires.is_guarded(n0) {
                continue;
            }
            let partner = circuit.get(n0);
            if partner.op.as_gate() != Some(kind) {
                continue;
            }
            if !forms_cancelling_pair(kind, node.qubits, partner.qubits) {
                continue;
            }
            consumed[i] = true;
            consumed[j] = true;
            plan.remove(&[id, n0]);
        }
        plan
    }
}
