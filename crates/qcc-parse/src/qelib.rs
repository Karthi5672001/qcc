//! Built-in QASM 2 gate library.
//!
//! Maps gate names to either a native IR gate or a short decomposition into
//! native gates. `include "qelib1.inc";` is accepted by the parser and served
//! from this table; no file is ever read from disk.
//!
//! Decompositions (all verified against their defining matrices in
//! `tests/qelib.rs`):
//!
//! * `u1(λ) = u3(0, 0, λ)`, `p(λ) = u1(λ)`, `u2(φ, λ) = u3(π/2, φ, λ)`
//! * `cy a,b = sdg b; cx a,b; s b`
//! * `ch a,b = ry(π/4) b; cx a,b; ry(-π/4) b`
//! * `crz(θ) a,b = rz(θ/2) b; rzz(-θ/2) a,b`
//! * `ccx a,b,c` = standard 6-CNOT, 7-T Toffoli decomposition
//!
//! Native names in the table: `id h x y z s sdg t tdg rx ry rz u3 cx cz swap rzz`.

use qcc_core::{Circuit, GateKind};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

/// A built-in gate, either native to the IR or expanded into native gates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Builtin {
    /// A gate that maps 1:1 to a native IR gate with the same parameters.
    Native(GateKind),
    /// `u1(λ)`
    U1,
    /// `u2(φ, λ)`
    U2,
    /// `p(λ)` (alias of `u1`)
    P,
    /// `cy a, b`
    Cy,
    /// `ch a, b`
    Ch,
    /// `crz(θ) a, b`
    Crz,
    /// `ccx a, b, c` (Toffoli)
    Ccx,
}

impl Builtin {
    /// Look up a gate by its QASM name.
    pub fn lookup(name: &str) -> Option<Builtin> {
        use Builtin::*;
        use GateKind::*;
        Some(match name {
            "id" => Native(I),
            "h" => Native(H),
            "x" => Native(X),
            "y" => Native(Y),
            "z" => Native(Z),
            "s" => Native(S),
            "sdg" => Native(Sdg),
            "t" => Native(T),
            "tdg" => Native(Tdg),
            "rx" => Native(Rx),
            "ry" => Native(Ry),
            "rz" => Native(Rz),
            "u3" => Native(U3),
            "cx" => Native(Cx),
            "cz" => Native(Cz),
            "swap" => Native(Swap),
            "rzz" => Native(Rzz),
            "u1" => U1,
            "u2" => U2,
            "p" => P,
            "cy" => Cy,
            "ch" => Ch,
            "crz" => Crz,
            "ccx" => Ccx,
            _ => return None,
        })
    }

    /// The gate's QASM name.
    pub fn name(self) -> &'static str {
        match self {
            Builtin::Native(k) => k.name(),
            Builtin::U1 => "u1",
            Builtin::U2 => "u2",
            Builtin::P => "p",
            Builtin::Cy => "cy",
            Builtin::Ch => "ch",
            Builtin::Crz => "crz",
            Builtin::Ccx => "ccx",
        }
    }

    /// Number of qubit operands.
    pub fn arity(self) -> u8 {
        match self {
            Builtin::Native(k) => k.arity(),
            Builtin::U1 | Builtin::U2 | Builtin::P => 1,
            Builtin::Cy | Builtin::Ch | Builtin::Crz => 2,
            Builtin::Ccx => 3,
        }
    }

    /// Number of native IR nodes emitted by one call of this gate.
    ///
    /// This depends only on the gate kind (never on parameter values), so it
    /// can be used to bound the size of a user-gate expansion at declaration
    /// time.
    pub const fn native_nodes(self) -> usize {
        match self {
            Builtin::Native(_) => 1,
            Builtin::U1 | Builtin::U2 | Builtin::P => 1,
            Builtin::Cy | Builtin::Ch => 3,
            Builtin::Crz => 2,
            Builtin::Ccx => 15,
        }
    }

    /// Number of real parameters.
    pub fn num_params(self) -> u8 {
        match self {
            Builtin::Native(k) => k.num_params(),
            Builtin::U1 | Builtin::P | Builtin::Crz => 1,
            Builtin::U2 => 2,
            Builtin::Cy | Builtin::Ch | Builtin::Ccx => 0,
        }
    }

    /// Lower a call into native gates in `circuit`.
    ///
    /// The caller is responsible for validating operand and parameter counts
    /// and qubit ranges; this method asserts those invariants in debug builds.
    pub fn emit(self, qubits: &[u32], params: &[f64], circuit: &mut Circuit) {
        debug_assert_eq!(qubits.len(), self.arity() as usize);
        debug_assert_eq!(params.len(), self.num_params() as usize);
        match self {
            Builtin::Native(kind) => {
                circuit.add_gate(kind, qubits, params);
            }
            Builtin::U1 | Builtin::P => {
                circuit.add_gate(GateKind::U3, qubits, &[0.0, 0.0, params[0]]);
            }
            Builtin::U2 => {
                circuit.add_gate(GateKind::U3, qubits, &[FRAC_PI_2, params[0], params[1]]);
            }
            Builtin::Cy => {
                let (a, b) = (qubits[0], qubits[1]);
                circuit.add_gate(GateKind::Sdg, &[b], &[]);
                circuit.add_gate(GateKind::Cx, &[a, b], &[]);
                circuit.add_gate(GateKind::S, &[b], &[]);
            }
            Builtin::Ch => {
                // C-H = (I⊗A) CX (I⊗A†) with A = Ry(-π/4), A X A† = H.
                // In circuit order that is A† first, then CX, then A.
                let (a, b) = (qubits[0], qubits[1]);
                circuit.add_gate(GateKind::Ry, &[b], &[FRAC_PI_4]);
                circuit.add_gate(GateKind::Cx, &[a, b], &[]);
                circuit.add_gate(GateKind::Ry, &[b], &[-FRAC_PI_4]);
            }
            Builtin::Crz => {
                let (a, b) = (qubits[0], qubits[1]);
                let half = params[0] * 0.5;
                circuit.add_gate(GateKind::Rz, &[b], &[half]);
                circuit.add_gate(GateKind::Rzz, &[a, b], &[-half]);
            }
            Builtin::Ccx => {
                let (a, b, c) = (qubits[0], qubits[1], qubits[2]);
                circuit.add_gate(GateKind::H, &[c], &[]);
                circuit.add_gate(GateKind::Cx, &[b, c], &[]);
                circuit.add_gate(GateKind::Tdg, &[c], &[]);
                circuit.add_gate(GateKind::Cx, &[a, c], &[]);
                circuit.add_gate(GateKind::T, &[c], &[]);
                circuit.add_gate(GateKind::Cx, &[b, c], &[]);
                circuit.add_gate(GateKind::Tdg, &[c], &[]);
                circuit.add_gate(GateKind::Cx, &[a, c], &[]);
                circuit.add_gate(GateKind::T, &[b], &[]);
                circuit.add_gate(GateKind::T, &[c], &[]);
                circuit.add_gate(GateKind::H, &[c], &[]);
                circuit.add_gate(GateKind::Cx, &[a, b], &[]);
                circuit.add_gate(GateKind::T, &[a], &[]);
                circuit.add_gate(GateKind::Tdg, &[b], &[]);
                circuit.add_gate(GateKind::Cx, &[a, b], &[]);
            }
        }
    }
}
