//! QASM 2 printer.
//!
//! The IR is flattened, so the printer emits exactly one qubit register `q`
//! and (when classical bits exist) one classical register `c`, in declaration
//! order. Aliases and user-defined gates are already expanded to native gates
//! by lowering, so the output uses only native gate names. Parameters are
//! printed with Rust's shortest round-tripping float format (`Debug`), which
//! is always accepted by the lexer as a `Float` (it contains a `.` or an
//! exponent).
//!
//! Conditional regions (`if` ... `endif`) are printed only when QASM 2 can
//! express them: the condition must cover the whole classical register `c`,
//! and the guarded region must contain exactly one gate, measurement, or
//! reset. Anything else (a broadcast under `if`, an expanded user gate or
//! alias under `if`, a sub-register condition) returns an
//! [`std::io::ErrorKind::InvalidData`] error.
//!
//! Round-trip property (tested in `tests/roundtrip.rs` and `tests/m15_if.rs`):
//! `parse(print(c)) == c` and `print(parse(print(c))) == print(c)`.

use qcc_core::{Circuit, NodeId, NodeRef};
use std::io::{self, Write};

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Write `circuit` as a QASM 2 program.
///
/// Returns an error if the circuit contains a non-finite gate parameter
/// (`NaN` or infinity), which cannot be represented as a QASM literal, or a
/// conditional region that QASM 2 cannot express.
pub fn write_qasm<W: Write>(circuit: &Circuit, w: &mut W) -> io::Result<()> {
    writeln!(w, "OPENQASM 2.0;")?;
    writeln!(w, "include \"qelib1.inc\";")?;
    if circuit.num_qubits() > 0 {
        writeln!(w, "qreg q[{}];", circuit.num_qubits())?;
    }
    if circuit.num_clbits() > 0 {
        writeln!(w, "creg c[{}];", circuit.num_clbits())?;
    }

    let n = circuit.len();
    let mut i = 0usize;
    while i < n {
        let node = circuit.get(NodeId(i as u32));
        if node.is_decode() {
            return Err(invalid(
                "cannot print a `decode` node in QASM 2; use JSON or binary output",
            ));
        }
        if node.is_if() {
            let Some(cond) = node.condition else {
                return Err(invalid("`if` node has no condition"));
            };
            if cond.width == 0 || cond.width != circuit.num_clbits() || cond.offset != 0 {
                return Err(invalid(
                    "cannot print `if`: QASM 2 conditions must refer to the whole classical \
                     register `c`; this condition covers a sub-register"
                        .to_string(),
                ));
            }
            if cond.width < 64 && cond.value >= (1u64 << cond.width) {
                return Err(invalid(format!(
                    "cannot print `if`: condition value {} does not fit in register `c` of size {}",
                    cond.value, cond.width
                )));
            }
            let Some(next) = (i + 1 < n).then(|| circuit.get(NodeId((i + 1) as u32))) else {
                return Err(invalid("cannot print an empty `if` region"));
            };
            if next.is_if() || next.is_end_if() || next.is_barrier() {
                return Err(invalid(
                    "cannot print `if`: QASM 2 only allows a single gate, measure, or reset \
                     after a condition",
                ));
            }
            let is_end = i + 2 < n && circuit.get(NodeId((i + 2) as u32)).is_end_if();
            if !is_end {
                return Err(invalid(
                    "cannot print `if`: the guarded region contains multiple operations, which \
                     QASM 2 cannot express as one conditional statement",
                ));
            }
            write!(w, "if (c == {}) ", cond.value)?;
            write_single_node(&next, w)?;
            i += 3;
            continue;
        }
        if node.is_end_if() {
            return Err(invalid("cannot print an unbalanced `endif` node"));
        }
        write_single_node(&node, w)?;
        i += 1;
    }
    Ok(())
}

/// Write one gate, measurement, reset, or barrier statement (with newline).
fn write_single_node<W: Write>(node: &NodeRef<'_>, w: &mut W) -> io::Result<()> {
    if let Some(gate) = node.op.as_gate() {
        write!(w, "{}", gate.name())?;
        if !node.params.is_empty() {
            write!(w, "(")?;
            for (i, p) in node.params.iter().enumerate() {
                if !p.is_finite() {
                    return Err(invalid(format!(
                        "gate `{}` has a non-finite parameter {p}",
                        gate.name()
                    )));
                }
                if i > 0 {
                    write!(w, ", ")?;
                }
                // `Debug` prints e.g. `1.0`, `0.5`, `1e-300`, `1e300`:
                // always a lexable float literal and round-trip exact.
                write!(w, "{p:?}")?;
            }
            write!(w, ")")?;
        }
        write!(w, " q[{}]", node.qubits[0])?;
        for &q in &node.qubits[1..] {
            write!(w, ", q[{q}]")?;
        }
        writeln!(w, ";")?;
    } else if node.is_measure() {
        writeln!(w, "measure q[{}] -> c[{}];", node.qubits[0], node.clbits[0])?;
    } else if node.is_reset() {
        writeln!(w, "reset q[{}];", node.qubits[0])?;
    } else if node.is_barrier() {
        write!(w, "barrier")?;
        for (i, &q) in node.qubits.iter().enumerate() {
            if i == 0 {
                write!(w, " q[{q}]")?;
            } else {
                write!(w, ", q[{q}]")?;
            }
        }
        writeln!(w, ";")?;
    } else {
        return Err(invalid(format!(
            "cannot print node {} (`{}`) as a single statement",
            node.id.0,
            node.op.name()
        )));
    }
    Ok(())
}

/// Render `circuit` as a QASM 2 string.
///
/// # Panics
/// Panics if the circuit contains a non-finite parameter or a conditional
/// region that QASM 2 cannot express. Use [`write_qasm`] for a fallible
/// streaming version.
pub fn to_qasm(circuit: &Circuit) -> String {
    let mut out = Vec::new();
    write_qasm(circuit, &mut out).expect("cannot print this circuit as QASM 2");
    // The printer only emits ASCII.
    String::from_utf8(out).expect("printer output is valid UTF-8")
}
