//! Native-basis lowering.
//!
//! Rewrites every gate of a circuit into a chosen native basis:
//!
//! * single-qubit gates become `U3`, `Rz+Ry`, or `Rz+Rx`;
//! * two-qubit gates are expanded to a chosen entangler (`Cx` or `Cz`) plus
//!   native single-qubit gates.
//!
//! Measurements, resets, barriers, and `IF ... END_IF` regions are preserved.
//! The lowering is exact up to global phase per gate.

use crate::one_qubit::{is_identity_up_to_phase, unitary_to_u3};
use qcc_core::{Circuit, GateKind, GateMatrix, gate_matrix};
use std::f64::consts::FRAC_PI_2;

/// Allowed single-qubit native gate sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OneQubitBasis {
    /// Arbitrary `U3(theta, phi, lambda)`.
    U3,
    /// `Rz` and `Ry` rotations (ZYZ Euler angles).
    RzRy,
    /// `Rz` and `Rx` rotations (ZXZ Euler angles).
    RzRx,
}

/// Allowed two-qubit entanglers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwoQubitBasis {
    /// Controlled-X (CNOT).
    Cx,
    /// Controlled-Z.
    Cz,
}

/// A target native gate basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeBasis {
    /// Native single-qubit gate set.
    pub one_qubit: OneQubitBasis,
    /// Native two-qubit entangler.
    pub two_qubit: TwoQubitBasis,
}

impl NativeBasis {
    /// Construct a native basis from its two components.
    pub const fn new(one_qubit: OneQubitBasis, two_qubit: TwoQubitBasis) -> Self {
        Self {
            one_qubit,
            two_qubit,
        }
    }

    /// `{U3, Cx}`.
    pub const fn u3_cx() -> Self {
        Self::new(OneQubitBasis::U3, TwoQubitBasis::Cx)
    }

    /// `{Rz, Ry, Cx}`.
    pub const fn rz_ry_cx() -> Self {
        Self::new(OneQubitBasis::RzRy, TwoQubitBasis::Cx)
    }

    /// `{Rz, Rx, Cx}`.
    pub const fn rz_rx_cx() -> Self {
        Self::new(OneQubitBasis::RzRx, TwoQubitBasis::Cx)
    }

    /// `{Rz, Ry, Cz}`.
    pub const fn rz_ry_cz() -> Self {
        Self::new(OneQubitBasis::RzRy, TwoQubitBasis::Cz)
    }

    /// `{Rz, Rx, Cz}`.
    pub const fn rz_rx_cz() -> Self {
        Self::new(OneQubitBasis::RzRx, TwoQubitBasis::Cz)
    }
}

const ANGLE_EPS: f64 = 1e-13;

struct Lowerer {
    basis: NativeBasis,
    out: Circuit,
}

impl Lowerer {
    fn emit_rotation(&mut self, kind: GateKind, qubit: u32, angle: f64) {
        if angle.abs() > ANGLE_EPS {
            self.out.add_gate(kind, &[qubit], &[angle]);
        }
    }

    fn emit_u3(&mut self, qubit: u32, theta: f64, phi: f64, lambda: f64) {
        match self.basis.one_qubit {
            OneQubitBasis::U3 => {
                self.out
                    .add_gate(GateKind::U3, &[qubit], &[theta, phi, lambda]);
            }
            OneQubitBasis::RzRy => {
                if theta.abs() <= ANGLE_EPS {
                    self.emit_rotation(GateKind::Rz, qubit, phi + lambda);
                } else {
                    self.emit_rotation(GateKind::Rz, qubit, lambda);
                    self.emit_rotation(GateKind::Ry, qubit, theta);
                    self.emit_rotation(GateKind::Rz, qubit, phi);
                }
            }
            OneQubitBasis::RzRx => {
                if theta.abs() <= ANGLE_EPS {
                    self.emit_rotation(GateKind::Rz, qubit, phi + lambda);
                } else {
                    self.emit_rotation(GateKind::Rz, qubit, lambda - FRAC_PI_2);
                    self.emit_rotation(GateKind::Rx, qubit, theta);
                    self.emit_rotation(GateKind::Rz, qubit, phi + FRAC_PI_2);
                }
            }
        }
    }

    fn emit_one_matrix(&mut self, m: &[[qcc_core::C64; 2]; 2], qubit: u32) {
        if is_identity_up_to_phase(m, 1e-13) {
            return;
        }
        let (theta, phi, lambda) = unitary_to_u3(m);
        self.emit_u3(qubit, theta, phi, lambda);
    }

    fn emit_one_gate(&mut self, kind: GateKind, qubit: u32, params: &[f64]) {
        let GateMatrix::One(m) = gate_matrix(kind, params) else {
            unreachable!("expected a one-qubit gate");
        };
        self.emit_one_matrix(&m, qubit);
    }

    fn emit_cx(&mut self, ctrl: u32, targ: u32) {
        match self.basis.two_qubit {
            TwoQubitBasis::Cx => {
                self.out.add_gate(GateKind::Cx, &[ctrl, targ], &[]);
            }
            TwoQubitBasis::Cz => {
                self.emit_one_gate(GateKind::H, targ, &[]);
                self.out.add_gate(GateKind::Cz, &[ctrl, targ], &[]);
                self.emit_one_gate(GateKind::H, targ, &[]);
            }
        }
    }

    fn lower_gate(&mut self, kind: GateKind, qubits: &[u32], params: &[f64]) {
        match kind.arity() {
            1 => self.emit_one_gate(kind, qubits[0], params),
            2 => {
                let (a, b) = (qubits[0], qubits[1]);
                match kind {
                    GateKind::Cx => self.emit_cx(a, b),
                    GateKind::Cz => match self.basis.two_qubit {
                        TwoQubitBasis::Cz => {
                            self.out.add_gate(GateKind::Cz, &[a, b], &[]);
                        }
                        TwoQubitBasis::Cx => {
                            self.emit_one_gate(GateKind::H, b, &[]);
                            self.emit_cx(a, b);
                            self.emit_one_gate(GateKind::H, b, &[]);
                        }
                    },
                    GateKind::Swap => {
                        self.emit_cx(a, b);
                        self.emit_cx(b, a);
                        self.emit_cx(a, b);
                    }
                    GateKind::Rzz => {
                        self.emit_cx(a, b);
                        self.emit_one_gate(GateKind::Rz, b, params);
                        self.emit_cx(a, b);
                    }
                    _ => unreachable!("unexpected two-qubit gate"),
                }
            }
            _ => unreachable!("gate arity is at most two"),
        }
    }
}

/// Lower every gate in `circuit` to `basis`.
///
/// Non-gate nodes (barriers, measurements, resets, conditionals, certificate
/// decode points) are copied in order. Gates inside `IF ... END_IF` regions
/// stay inside their region.
pub fn lower_to_basis(circuit: &Circuit, basis: NativeBasis) -> Circuit {
    let mut out = Circuit::new(circuit.num_qubits(), circuit.num_clbits());
    for policy in circuit.cert_policies() {
        out.add_cert_policy(*policy);
    }
    let mut lowerer = Lowerer { basis, out };
    for node in circuit.iter() {
        if let Some(kind) = node.op.as_gate() {
            lowerer.lower_gate(kind, node.qubits, node.params);
        } else if node.is_measure() {
            lowerer.out.add_measure(node.qubits[0], node.clbits[0]);
        } else if node.is_reset() {
            lowerer.out.add_reset(node.qubits[0]);
        } else if node.is_barrier() {
            lowerer.out.add_barrier(node.qubits);
        } else if node.is_if() {
            lowerer
                .out
                .add_if(node.condition.expect("IF node must carry a condition"));
        } else if node.is_end_if() {
            lowerer.out.add_end_if();
        } else if node.is_decode() {
            lowerer.out.add_decode(
                node.cert_policy
                    .expect("decode node carries a policy index"),
                node.qubits,
            );
        }
    }
    lowerer.out
}
