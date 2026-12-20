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

fn put_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_f64(out: &mut Vec<u8>, value: f64) {
    out.extend_from_slice(&value.to_bits().to_le_bytes());
}

/// Encode `circuit` in the compact lossless binary format.
pub fn to_binary(circuit: &Circuit) -> Result<Vec<u8>, FormatError> {
    let len = circuit.len();
    if len > u32::MAX as usize {
        return Err(FormatError::Schema(
            "circuit has too many nodes".to_string(),
        ));
    }
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC);
    put_u32(&mut out, VERSION);
    put_u32(&mut out, circuit.num_qubits());
    put_u32(&mut out, circuit.num_clbits());
    put_u32(&mut out, len as u32);

    for node in circuit.iter() {
        if let Some(kind) = node.op.as_gate() {
            out.push(TAG_GATE);
            put_u16(&mut out, kind as u16);
            for &q in node.qubits {
                put_u32(&mut out, q);
            }
            for &p in node.params {
                put_f64(&mut out, p);
            }
        } else if node.is_measure() {
            out.push(TAG_MEASURE);
            put_u32(&mut out, node.qubits[0]);
            put_u32(&mut out, node.clbits[0]);
        } else if node.is_reset() {
            out.push(TAG_RESET);
            put_u32(&mut out, node.qubits[0]);
        } else if node.is_barrier() {
            out.push(TAG_BARRIER);
            put_u32(&mut out, node.qubits.len() as u32);
            for &q in node.qubits {
                put_u32(&mut out, q);
            }
        } else if node.is_if() {
            let cond = node.condition.expect("IF node must carry a condition");
            out.push(TAG_IF);
            put_u32(&mut out, cond.offset);
            put_u32(&mut out, cond.width);
            put_u64(&mut out, cond.value);
        } else if node.is_end_if() {
            out.push(TAG_ENDIF);
        } else {
            return Err(FormatError::Schema(format!(
                "unknown opcode at node {}",
                node.id.0
            )));
        }
    }
    Ok(out)
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], FormatError> {
        let end = self.pos.checked_add(n).ok_or(FormatError::Truncated)?;
        if end > self.bytes.len() {
            return Err(FormatError::Truncated);
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, FormatError> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, FormatError> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, FormatError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, FormatError> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn read_f64(&mut self) -> Result<f64, FormatError> {
        Ok(f64::from_bits(self.read_u64()?))
    }
}

/// Decode a circuit from the compact lossless binary format.
pub fn from_binary(bytes: &[u8]) -> Result<Circuit, FormatError> {
    let mut cur = Cursor::new(bytes);
    let magic = cur.take(4).map_err(|_| FormatError::Truncated)?;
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
                let arity = cur.read_u32()? as usize;
                // Avoid a giant allocation on a corrupt length before the
                // truncated-input check below.
                if arity > cur.remaining() / 4 {
                    return Err(FormatError::Truncated);
                }
                let mut qubits = Vec::with_capacity(arity);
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
    if cur.remaining() != 0 {
        return Err(FormatError::TrailingBytes);
    }
    circuit.validate()?;
    Ok(circuit)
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
