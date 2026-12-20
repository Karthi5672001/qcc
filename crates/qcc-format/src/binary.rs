//! Lossless compact binary circuit format.
//!
//! Layout (little-endian):
//!
//! ```text
//! header: magic "QCCB" (4 bytes), version u32 (= 1),
//!         num_qubits u32, num_clbits u32, num_nodes u32
//! node:   tag u8
//!   0x01 gate:    kind u16, qubits [u32; arity], params [f64; num_params]
//!   0x02 measure: qubit u32, clbit u32
//!   0x03 reset:   qubit u32
//!   0x04 barrier: arity u32, qubits [u32; arity]
//!   0x05 if:      offset u32, width u32, value u64
//!   0x06 endif:   (no payload)
//! ```
//!
//! Parameters are stored as raw IEEE-754 bits, so every `f64` bit pattern is
//! preserved exactly.

use crate::FormatError;
use qcc_core::{Circuit, Condition, GateKind};
use std::io::{BufReader, Read, Write};

/// Binary format magic bytes.
pub const MAGIC: [u8; 4] = *b"QCCB";
/// Binary format version.
pub const VERSION: u32 = 1;

const TAG_GATE: u8 = 0x01;
const TAG_MEASURE: u8 = 0x02;
const TAG_RESET: u8 = 0x03;
const TAG_BARRIER: u8 = 0x04;
const TAG_IF: u8 = 0x05;
const TAG_ENDIF: u8 = 0x06;

fn io_error(e: std::io::Error) -> FormatError {
    FormatError::Io(e.to_string())
}

fn write_all<W: Write>(w: &mut W, bytes: &[u8]) -> Result<(), FormatError> {
    w.write_all(bytes).map_err(io_error)
}

fn put_u16<W: Write>(w: &mut W, value: u16) -> Result<(), FormatError> {
    write_all(w, &value.to_le_bytes())
}

fn put_u32<W: Write>(w: &mut W, value: u32) -> Result<(), FormatError> {
    write_all(w, &value.to_le_bytes())
}

fn put_u64<W: Write>(w: &mut W, value: u64) -> Result<(), FormatError> {
    write_all(w, &value.to_le_bytes())
}

fn put_f64<W: Write>(w: &mut W, value: f64) -> Result<(), FormatError> {
    write_all(w, &value.to_bits().to_le_bytes())
}

/// Stream `circuit` in the compact lossless binary format.
///
/// The caller controls buffering (e.g. wrap a file or stdout in a
/// `BufWriter`).
pub fn write_binary<W: Write>(circuit: &Circuit, w: &mut W) -> Result<(), FormatError> {
    let len = circuit.len();
    if len > u32::MAX as usize {
        return Err(FormatError::Schema(
            "circuit has too many nodes".to_string(),
        ));
    }
    write_all(w, &MAGIC)?;
    put_u32(w, VERSION)?;
    put_u32(w, circuit.num_qubits())?;
    put_u32(w, circuit.num_clbits())?;
    put_u32(w, len as u32)?;

    for node in circuit.iter() {
        if let Some(kind) = node.op.as_gate() {
            write_all(w, &[TAG_GATE])?;
            put_u16(w, kind as u16)?;
            for &q in node.qubits {
                put_u32(w, q)?;
            }
            for &p in node.params {
                put_f64(w, p)?;
            }
        } else if node.is_measure() {
            write_all(w, &[TAG_MEASURE])?;
            put_u32(w, node.qubits[0])?;
            put_u32(w, node.clbits[0])?;
        } else if node.is_reset() {
            write_all(w, &[TAG_RESET])?;
            put_u32(w, node.qubits[0])?;
        } else if node.is_barrier() {
            write_all(w, &[TAG_BARRIER])?;
            let arity = u32::try_from(node.qubits.len())
                .map_err(|_| FormatError::Schema("barrier has too many qubits".to_string()))?;
            put_u32(w, arity)?;
            for &q in node.qubits {
                put_u32(w, q)?;
            }
        } else if node.is_if() {
            let cond = node.condition.expect("IF node must carry a condition");
            write_all(w, &[TAG_IF])?;
            put_u32(w, cond.offset)?;
            put_u32(w, cond.width)?;
            put_u64(w, cond.value)?;
        } else if node.is_end_if() {
            write_all(w, &[TAG_ENDIF])?;
        } else {
            return Err(FormatError::Schema(format!(
                "unknown opcode at node {}",
                node.id.0
            )));
        }
    }
    Ok(())
}

/// Encode `circuit` in the compact lossless binary format into a new buffer.
pub fn to_binary(circuit: &Circuit) -> Result<Vec<u8>, FormatError> {
    let mut out = Vec::new();
    write_binary(circuit, &mut out)?;
    Ok(out)
}

struct Cursor<R: Read> {
    inner: BufReader<R>,
}

impl<R: Read> Cursor<R> {
    fn new(reader: R) -> Self {
        Self {
            inner: BufReader::with_capacity(64 * 1024, reader),
        }
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_exact(buf).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                FormatError::Truncated
            } else {
                FormatError::Io(e.to_string())
            }
        })
    }

    fn read_u8(&mut self) -> Result<u8, FormatError> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }

    fn read_u16(&mut self) -> Result<u16, FormatError> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, FormatError> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, FormatError> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_f64(&mut self) -> Result<f64, FormatError> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    fn has_trailing(&mut self) -> Result<bool, FormatError> {
        let mut b = [0u8; 1];
        loop {
            match self.inner.read(&mut b) {
                Ok(0) => return Ok(false),
                Ok(_) => return Ok(true),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(FormatError::Io(e.to_string())),
            }
        }
    }
}

/// Stream-decode a circuit from the compact lossless binary format.
pub fn from_binary_reader<R: Read>(reader: R) -> Result<Circuit, FormatError> {
    let mut cur = Cursor::new(reader);
    let mut magic = [0u8; 4];
    cur.read_exact(&mut magic)?;
    if magic != MAGIC {
        return Err(FormatError::InvalidMagic);
    }
    let version = cur.read_u32()?;
    if version != VERSION {
        return Err(FormatError::UnsupportedVersion(version));
    }
    let num_qubits = cur.read_u32()?;
    let num_clbits = cur.read_u32()?;
    let num_nodes = cur.read_u32()?;
    let mut circuit = Circuit::new(num_qubits, num_clbits);
    for _ in 0..num_nodes {
        let tag = cur.read_u8()?;
        match tag {
            TAG_GATE => {
                let kind_raw = cur.read_u16()?;
                let kind =
                    GateKind::from_u16(kind_raw).ok_or(FormatError::UnknownGateKind(kind_raw))?;
                let arity = kind.arity() as usize;
                let mut qubits = [0u32; 2];
                for qubit in qubits.iter_mut().take(arity) {
                    *qubit = cur.read_u32()?;
                }
                let mut params = [0.0f64; 3];
                for param in params.iter_mut().take(kind.num_params() as usize) {
                    *param = cur.read_f64()?;
                }
                circuit.try_add_gate(
                    kind,
                    &qubits[..arity],
                    &params[..kind.num_params() as usize],
                )?;
            }
            TAG_MEASURE => {
                let qubit = cur.read_u32()?;
                let clbit = cur.read_u32()?;
                circuit.try_add_measure(qubit, clbit)?;
            }
            TAG_RESET => {
                let qubit = cur.read_u32()?;
                circuit.try_add_reset(qubit)?;
            }
            TAG_BARRIER => {
                let arity = cur.read_u32()?;
                // Reject invalid huge arities before allocating.
                if arity as usize > qcc_core::MAX_BARRIER_QUBITS {
                    return Err(FormatError::Circuit(qcc_core::CircuitError::TooLarge));
                }
                let mut qubits = Vec::with_capacity(arity as usize);
                for _ in 0..arity {
                    qubits.push(cur.read_u32()?);
                }
                circuit.try_add_barrier(&qubits)?;
            }
            TAG_IF => {
                let offset = cur.read_u32()?;
                let width = cur.read_u32()?;
                let value = cur.read_u64()?;
                circuit.try_add_if(Condition {
                    offset,
                    width,
                    value,
                })?;
            }
            TAG_ENDIF => {
                circuit.try_add_end_if()?;
            }
            other => {
                return Err(FormatError::UnknownNodeTag(other));
            }
        }
    }
    if cur.has_trailing()? {
        return Err(FormatError::TrailingBytes);
    }
    circuit.validate()?;
    Ok(circuit)
}

/// Decode a circuit from a complete binary byte slice.
pub fn from_binary(bytes: &[u8]) -> Result<Circuit, FormatError> {
    from_binary_reader(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_truncated_and_bad_magic() {
        assert_eq!(from_binary(b""), Err(FormatError::Truncated));
        assert_eq!(from_binary(b"QC"), Err(FormatError::Truncated));
        assert_eq!(from_binary(b"XXXX"), Err(FormatError::InvalidMagic));
        assert_eq!(
            from_binary(b"QCCB\x02\x00\x00\x00"),
            Err(FormatError::UnsupportedVersion(2))
        );
    }
}
