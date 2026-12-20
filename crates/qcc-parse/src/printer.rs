//! QASM 2 printer.
//!
//! The IR is flattened, so the printer emits exactly one qubit register `q`
//! and (when classical bits exist) one classical register `c`, in declaration
//! order. Aliases are already expanded to native gates by lowering, so the
//! output uses only native gate names. Parameters are printed with Rust's
//! shortest round-tripping float format (`Debug`), which is always accepted by
//! the lexer as a `Float` (it contains a `.` or an exponent).
//!
//! Round-trip property (tested in `tests/roundtrip.rs`):
//! `parse(print(c)) == c` and `print(parse(print(c))) == print(c)`.

use qcc_core::Circuit;
use std::io::{self, Write};

/// Write `circuit` as a QASM 2 program.
///
/// Returns an error if the circuit contains a non-finite gate parameter
/// (`NaN` or infinity), which cannot be represented as a QASM literal.
pub fn write_qasm<W: Write>(circuit: &Circuit, w: &mut W) -> io::Result<()> {
    writeln!(w, "OPENQASM 2.0;")?;
    writeln!(w, "include \"qelib1.inc\";")?;
    if circuit.num_qubits() > 0 {
        writeln!(w, "qreg q[{}];", circuit.num_qubits())?;
    }
    if circuit.num_clbits() > 0 {
        writeln!(w, "creg c[{}];", circuit.num_clbits())?;
    }

    for node in circuit.iter() {
        if let Some(gate) = node.op.as_gate() {
            write!(w, "{}", gate.name())?;
            if !node.params.is_empty() {
                write!(w, "(")?;
                for (i, p) in node.params.iter().enumerate() {
                    if !p.is_finite() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("gate `{}` has a non-finite parameter {p}", gate.name()),
                        ));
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
        }
    }
    Ok(())
}

/// Render `circuit` as a QASM 2 string.
///
/// # Panics
/// Panics if the circuit contains a non-finite parameter. Use
/// [`write_qasm`] for a fallible streaming version.
pub fn to_qasm(circuit: &Circuit) -> String {
    let mut out = Vec::new();
    write_qasm(circuit, &mut out).expect("cannot print a circuit with non-finite parameters");
    // The printer only emits ASCII.
    String::from_utf8(out).expect("printer output is valid UTF-8")
}
