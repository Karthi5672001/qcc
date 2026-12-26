//! Lossless JSON circuit format.
//!
//! Schema (version 1):
//!
//! ```json
//! {
//!   "format": "qcc.circuit",
//!   "version": 1,
//!   "num_qubits": 2,
//!   "num_clbits": 1,
//!   "nodes": [
//!     {"op":"gate","kind":"h","qubits":[0],"params":[]},
//!     {"op":"if","offset":0,"width":1,"value":1},
//!     {"op":"measure","qubit":0,"clbit":0},
//!     {"op":"endif"}
//!   ]
//! }
//! ```

use crate::FormatError;
use qcc_core::{Circuit, Condition, GateKind};
use std::io::{Read, Write};

fn io_error(e: std::io::Error) -> FormatError {
    FormatError::Io(e.to_string())
}

/// Stream `circuit` as canonical JSON (`pretty = false` compact, `pretty =
/// true` one node per line with a trailing newline).
///
/// The caller controls buffering. Output is byte-identical to [`to_json`] /
/// [`to_json_pretty`] respectively.
pub fn write_json<W: Write>(circuit: &Circuit, w: &mut W, pretty: bool) -> Result<(), FormatError> {
    if pretty {
        write_all(w, b"{\n  \"format\": \"qcc.circuit\",\n  \"version\": 1,\n")?;
        writeln!(w, "  \"num_qubits\": {},", circuit.num_qubits()).map_err(io_error)?;
        writeln!(w, "  \"num_clbits\": {},", circuit.num_clbits()).map_err(io_error)?;
        if circuit.is_empty() {
            write_all(w, b"  \"nodes\": []\n}\n")?;
            return Ok(());
        }
        write_all(w, b"  \"nodes\": [\n")?;
        let mut first = true;
        for node in circuit.iter() {
            if !first {
                write_all(w, b",\n")?;
            }
            first = false;
            write_all(w, b"    ")?;
            write_all(w, node_json(circuit, &node)?.as_bytes())?;
        }
        write_all(w, b"\n  ]\n}\n")?;
        Ok(())
    } else {
        write!(
            w,
            "{{\"format\":\"qcc.circuit\",\"version\":1,\"num_qubits\":{},\"num_clbits\":{},\"nodes\":[",
            circuit.num_qubits(),
            circuit.num_clbits()
        )
        .map_err(io_error)?;
        let mut first = true;
        for node in circuit.iter() {
            if !first {
                write_all(w, b",")?;
            }
            first = false;
            write_all(w, node_json(circuit, &node)?.as_bytes())?;
        }
        write_all(w, b"]}")?;
        Ok(())
    }
}

fn write_all<W: Write>(w: &mut W, bytes: &[u8]) -> Result<(), FormatError> {
    w.write_all(bytes).map_err(io_error)
}

/// Serialize `circuit` as compact canonical JSON.
pub fn to_json(circuit: &Circuit) -> Result<String, FormatError> {
    let mut out = Vec::new();
    write_json(circuit, &mut out, false)?;
    String::from_utf8(out).map_err(|e| FormatError::Schema(e.to_string()))
}

/// Serialize `circuit` as readable pretty-printed JSON (one node per line).
pub fn to_json_pretty(circuit: &Circuit) -> Result<String, FormatError> {
    let mut out = Vec::new();
    write_json(circuit, &mut out, true)?;
    String::from_utf8(out).map_err(|e| FormatError::Schema(e.to_string()))
}

fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_f64(x: f64) -> Result<String, FormatError> {
    if !x.is_finite() {
        return Err(FormatError::NonFiniteNumber(x));
    }
    // Rust's Debug formatting for f64 is the shortest round-tripping decimal
    // and is always valid JSON number syntax (it contains a decimal point or
    // an exponent).
    Ok(format!("{x:?}"))
}

fn write_u32_list(out: &mut String, xs: &[u32]) {
    out.push('[');
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&x.to_string());
    }
    out.push(']');
}

fn node_json(circuit: &Circuit, node: &qcc_core::NodeRef<'_>) -> Result<String, FormatError> {
    let mut out = String::new();
    if let Some(kind) = node.op.as_gate() {
        out.push_str("{\"op\":\"gate\",\"kind\":");
        out.push_str(&json_string(kind.name()));
        out.push_str(",\"qubits\":");
        write_u32_list(&mut out, node.qubits);
        out.push_str(",\"params\":[");
        for (i, &p) in node.params.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&json_f64(p)?);
        }
        out.push_str("]}");
    } else if node.is_measure() {
        out.push_str(&format!(
            "{{\"op\":\"measure\",\"qubit\":{},\"clbit\":{}}}",
            node.qubits[0], node.clbits[0]
        ));
    } else if node.is_reset() {
        out.push_str(&format!(
            "{{\"op\":\"reset\",\"qubit\":{}}}",
            node.qubits[0]
        ));
    } else if node.is_barrier() {
        out.push_str("{\"op\":\"barrier\",\"qubits\":");
        write_u32_list(&mut out, node.qubits);
        out.push('}');
    } else if node.is_if() {
        let cond = node.condition.expect("IF node must carry a condition");
        out.push_str(&format!(
            "{{\"op\":\"if\",\"offset\":{},\"width\":{},\"value\":{}}}",
            cond.offset, cond.width, cond.value
        ));
    } else if node.is_end_if() {
        out.push_str("{\"op\":\"endif\"}");
    } else if node.is_decode() {
        let idx = node.cert_policy.expect("decode node must carry a policy");
        let p = circuit
            .cert_policy(idx)
            .ok_or_else(|| FormatError::Schema("decode node policy out of range".to_string()))?;
        out.push_str(&format!(
            "{{\"op\":\"decode\",\"qubits\":{},\"block_id\":{},\"decoder_id\":{},\"escalate_to\":{},\"model_id\":{},\"deadline_cycles\":{},\"gap_threshold_q16\":{}}}",
            {
                let mut s = String::new();
                write_u32_list(&mut s, node.qubits);
                s
            },
            p.block_id,
            p.decoder_id,
            p.escalate_to,
            p.model_id,
            p.deadline_cycles,
            p.gap_threshold_q16,
        ));
    } else {
        return Err(FormatError::Schema(format!(
            "unknown node opcode at node {}",
            node.id.0
        )));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Minimal self-contained JSON parser (no external dependencies).

#[derive(Clone, Debug, PartialEq)]
enum Value {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            depth: 0,
        }
    }

    fn err(&self, msg: impl Into<String>) -> FormatError {
        FormatError::Json(format!("{} at byte {}", msg.into(), self.pos))
    }

    fn bytes(&self) -> &'a [u8] {
        self.src.as_bytes()
    }

    fn peek(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse(mut self) -> Result<Value, FormatError> {
        self.skip_ws();
        let value = self.parse_value()?;
        self.skip_ws();
        if self.pos != self.src.len() {
            return Err(self.err("trailing characters after JSON value"));
        }
        Ok(value)
    }

    fn parse_value(&mut self) -> Result<Value, FormatError> {
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(self.err("unexpected end of JSON input"));
        };
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => Ok(Value::String(self.parse_string()?)),
            b't' => {
                self.expect_literal("true")?;
                Ok(Value::Bool(true))
            }
            b'f' => {
                self.expect_literal("false")?;
                Ok(Value::Bool(false))
            }
            b'n' => {
                self.expect_literal("null")?;
                Ok(Value::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err("unexpected character")),
        }
    }

    fn expect_literal(&mut self, lit: &str) -> Result<(), FormatError> {
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(self.err(format!("expected `{lit}`")))
        }
    }

    fn parse_object(&mut self) -> Result<Value, FormatError> {
        self.depth += 1;
        if self.depth > 128 {
            return Err(self.err("JSON nesting too deep"));
        }
        self.pos += 1; // {
        self.skip_ws();
        let mut entries: Vec<(String, Value)> = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Value::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected object key string"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected `:` after object key"));
            }
            self.pos += 1;
            let value = self.parse_value()?;
            if entries.iter().any(|(k, _)| k == &key) {
                return Err(self.err(format!("duplicate object key `{key}`")));
            }
            entries.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Value::Object(entries));
                }
                _ => return Err(self.err("expected `,` or `}` in object")),
            }
        }
    }

    fn parse_array(&mut self) -> Result<Value, FormatError> {
        self.depth += 1;
        if self.depth > 128 {
            return Err(self.err("JSON nesting too deep"));
        }
        self.pos += 1; // [
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Value::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Value::Array(items));
                }
                _ => return Err(self.err("expected `,` or `]` in array")),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, FormatError> {
        if self.pos + 4 > self.bytes().len() {
            return Err(self.err("truncated \\u escape"));
        }
        let hex = &self.src[self.pos..self.pos + 4];
        self.pos += 4;
        u16::from_str_radix(hex, 16).map_err(|_| self.err("invalid \\u escape"))
    }

    fn parse_string(&mut self) -> Result<String, FormatError> {
        debug_assert_eq!(self.peek(), Some(b'"'));
        self.pos += 1;
        let mut out = String::new();
        loop {
            let Some(b) = self.peek() else {
                return Err(self.err("unterminated string"));
            };
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err(self.err("truncated escape sequence"));
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hi = self.parse_hex4()?;
                        let code = if (0xd800..=0xdbff).contains(&hi) {
                            if self.peek() != Some(b'\\') {
                                return Err(self.err("unpaired high surrogate"));
                            }
                            self.pos += 1;
                            if self.peek() != Some(b'u') {
                                return Err(self.err("expected low surrogate"));
                            }
                            self.pos += 1;
                            let lo = self.parse_hex4()?;
                            if !(0xdc00..=0xdfff).contains(&lo) {
                                return Err(self.err("invalid low surrogate"));
                            }
                            0x10000 + (((hi as u32 - 0xd800) << 10) | (lo as u32 - 0xdc00))
                        } else if (0xdc00..=0xdfff).contains(&hi) {
                            return Err(self.err("unpaired low surrogate"));
                        } else {
                            hi as u32
                        };
                        let Some(ch) = char::from_u32(code) else {
                            return Err(self.err("invalid unicode escape"));
                        };
                        out.push(ch);
                    }
                    _ => return Err(self.err("invalid escape sequence")),
                }
                continue;
            }
            if b < 0x20 {
                return Err(self.err("control character in string"));
            }
            let Some(ch) = self.src[self.pos..].chars().next() else {
                return Err(self.err("invalid UTF-8 in string"));
            };
            out.push(ch);
            self.pos += ch.len_utf8();
        }
    }

    fn parse_number(&mut self) -> Result<Value, FormatError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digits after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digits in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = &self.src[start..self.pos];
        Ok(Value::Number(raw.to_string()))
    }
}

fn as_object<'a>(value: &'a Value, what: &str) -> Result<&'a [(String, Value)], FormatError> {
    match value {
        Value::Object(entries) => Ok(entries),
        _ => Err(FormatError::Schema(format!("{what} must be a JSON object"))),
    }
}

fn field<'a>(
    object: &'a [(String, Value)],
    key: &str,
    what: &str,
) -> Result<&'a Value, FormatError> {
    object
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
        .ok_or_else(|| FormatError::Schema(format!("{what} is missing field `{key}`")))
}

fn as_str<'a>(value: &'a Value, what: &str) -> Result<&'a str, FormatError> {
    match value {
        Value::String(s) => Ok(s),
        _ => Err(FormatError::Schema(format!("{what} must be a string"))),
    }
}

fn as_u32(value: &Value, what: &str) -> Result<u32, FormatError> {
    let raw = match value {
        Value::Number(raw) => raw,
        _ => return Err(FormatError::Schema(format!("{what} must be an integer"))),
    };
    raw.parse::<u32>()
        .map_err(|_| FormatError::Schema(format!("{what} must be an unsigned 32-bit integer")))
}

fn as_u64(value: &Value, what: &str) -> Result<u64, FormatError> {
    let raw = match value {
        Value::Number(raw) => raw,
        _ => return Err(FormatError::Schema(format!("{what} must be an integer"))),
    };
    raw.parse::<u64>()
        .map_err(|_| FormatError::Schema(format!("{what} must be an unsigned 64-bit integer")))
}

fn as_i32(value: &Value, what: &str) -> Result<i32, FormatError> {
    let raw = match value {
        Value::Number(raw) => raw,
        _ => return Err(FormatError::Schema(format!("{what} must be an integer"))),
    };
    raw.parse::<i32>()
        .map_err(|_| FormatError::Schema(format!("{what} must be a signed 32-bit integer")))
}

fn as_f64(value: &Value, what: &str) -> Result<f64, FormatError> {
    let raw = match value {
        Value::Number(raw) => raw,
        _ => return Err(FormatError::Schema(format!("{what} must be a number"))),
    };
    let parsed = raw
        .parse::<f64>()
        .map_err(|_| FormatError::Schema(format!("{what} is not a valid number")))?;
    if !parsed.is_finite() {
        return Err(FormatError::NonFiniteNumber(parsed));
    }
    Ok(parsed)
}

fn as_array<'a>(value: &'a Value, what: &str) -> Result<&'a [Value], FormatError> {
    match value {
        Value::Array(items) => Ok(items),
        _ => Err(FormatError::Schema(format!("{what} must be an array"))),
    }
}

fn as_u32_vec(value: &Value, what: &str) -> Result<Vec<u32>, FormatError> {
    as_array(value, what)?
        .iter()
        .map(|v| as_u32(v, what))
        .collect()
}

/// Parse a circuit from the lossless JSON format.
pub fn from_json(input: &str) -> Result<Circuit, FormatError> {
    let root = Parser::new(input).parse()?;
    let obj = as_object(&root, "top-level value")?;
    let format = as_str(field(obj, "format", "top-level value")?, "format")?;
    if format != "qcc.circuit" {
        return Err(FormatError::Schema(format!(
            "unsupported format tag `{format}`"
        )));
    }
    let version = as_u32(field(obj, "version", "top-level value")?, "version")?;
    if version != 1 {
        return Err(FormatError::UnsupportedVersion(version));
    }
    let num_qubits = as_u32(field(obj, "num_qubits", "top-level value")?, "num_qubits")?;
    let num_clbits = as_u32(field(obj, "num_clbits", "top-level value")?, "num_clbits")?;
    let nodes = as_array(field(obj, "nodes", "top-level value")?, "nodes")?;
    let mut circuit = Circuit::new(num_qubits, num_clbits);
    for (idx, node_value) in nodes.iter().enumerate() {
        let what = format!("nodes[{idx}]");
        let node = as_object(node_value, &what)?;
        let op = as_str(field(node, "op", &what)?, &format!("{what}.op"))?;
        match op {
            "gate" => {
                let kind_name = as_str(field(node, "kind", &what)?, &format!("{what}.kind"))?;
                let kind = GateKind::ALL
                    .iter()
                    .copied()
                    .find(|k| k.name() == kind_name)
                    .ok_or_else(|| FormatError::UnknownGateName(kind_name.to_string()))?;
                let qubits = as_u32_vec(field(node, "qubits", &what)?, &format!("{what}.qubits"))?;
                let params: Vec<f64> =
                    as_array(field(node, "params", &what)?, &format!("{what}.params"))?
                        .iter()
                        .enumerate()
                        .map(|(i, v)| as_f64(v, &format!("{what}.params[{i}]")))
                        .collect::<Result<_, _>>()?;
                circuit.try_add_gate(kind, &qubits, &params)?;
            }
            "measure" => {
                let qubit = as_u32(field(node, "qubit", &what)?, &format!("{what}.qubit"))?;
                let clbit = as_u32(field(node, "clbit", &what)?, &format!("{what}.clbit"))?;
                circuit.try_add_measure(qubit, clbit)?;
            }
            "reset" => {
                let qubit = as_u32(field(node, "qubit", &what)?, &format!("{what}.qubit"))?;
                circuit.try_add_reset(qubit)?;
            }
            "barrier" => {
                let qubits = as_u32_vec(field(node, "qubits", &what)?, &format!("{what}.qubits"))?;
                circuit.try_add_barrier(&qubits)?;
            }
            "if" => {
                let offset = as_u32(field(node, "offset", &what)?, &format!("{what}.offset"))?;
                let width = as_u32(field(node, "width", &what)?, &format!("{what}.width"))?;
                let value = as_u64(field(node, "value", &what)?, &format!("{what}.value"))?;
                circuit.try_add_if(Condition {
                    offset,
                    width,
                    value,
                })?;
            }
            "endif" => {
                circuit.try_add_end_if()?;
            }
            "decode" => {
                let qubits = as_u32_vec(field(node, "qubits", &what)?, &format!("{what}.qubits"))?;
                let policy = qcc_core::CertPolicy {
                    block_id: as_u32(field(node, "block_id", &what)?, &format!("{what}.block_id"))?,
                    decoder_id: as_u32(
                        field(node, "decoder_id", &what)?,
                        &format!("{what}.decoder_id"),
                    )?
                    .try_into()
                    .map_err(|_| FormatError::Schema(format!("{what}.decoder_id must fit u8")))?,
                    escalate_to: as_u32(
                        field(node, "escalate_to", &what)?,
                        &format!("{what}.escalate_to"),
                    )?
                    .try_into()
                    .map_err(|_| FormatError::Schema(format!("{what}.escalate_to must fit u8")))?,
                    model_id: as_u32(field(node, "model_id", &what)?, &format!("{what}.model_id"))?,
                    deadline_cycles: as_u32(
                        field(node, "deadline_cycles", &what)?,
                        &format!("{what}.deadline_cycles"),
                    )?
                    .try_into()
                    .map_err(|_| {
                        FormatError::Schema(format!("{what}.deadline_cycles must fit u16"))
                    })?,
                    gap_threshold_q16: as_i32(
                        field(node, "gap_threshold_q16", &what)?,
                        &format!("{what}.gap_threshold_q16"),
                    )?,
                };
                let idx = circuit.add_cert_policy(policy);
                circuit.try_add_decode(idx, &qubits)?;
            }
            other => {
                return Err(FormatError::Schema(format!(
                    "{what}.op has unknown value `{other}`"
                )));
            }
        }
    }
    circuit.validate()?;
    Ok(circuit)
}

// ---------------------------------------------------------------------------
// Streaming JSON decoder (no full-document value tree).

struct JsonStream<R: Read> {
    reader: R,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
    offset: u64,
}

impl<R: Read> JsonStream<R> {
    fn new(reader: R) -> Self {
        Self {
            reader,
            buf: vec![0u8; 64 * 1024],
            pos: 0,
            len: 0,
            offset: 0,
        }
    }

    fn err(&self, msg: impl Into<String>) -> FormatError {
        FormatError::Json(format!("{} at byte {}", msg.into(), self.offset))
    }

    fn fill(&mut self) -> Result<bool, FormatError> {
        loop {
            match self.reader.read(&mut self.buf) {
                Ok(0) => {
                    self.pos = 0;
                    self.len = 0;
                    return Ok(false);
                }
                Ok(n) => {
                    self.pos = 0;
                    self.len = n;
                    return Ok(true);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(FormatError::Io(e.to_string())),
            }
        }
    }

    fn peek(&mut self) -> Result<Option<u8>, FormatError> {
        if self.pos >= self.len && !self.fill()? {
            return Ok(None);
        }
        Ok(Some(self.buf[self.pos]))
    }

    fn bump(&mut self) -> Result<Option<u8>, FormatError> {
        let b = self.peek()?;
        if b.is_some() {
            self.pos += 1;
            self.offset += 1;
        }
        Ok(b)
    }

    fn skip_ws(&mut self) -> Result<(), FormatError> {
        while let Some(b) = self.peek()? {
            if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                self.pos += 1;
                self.offset += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn expect_byte(&mut self, expected: u8, what: &str) -> Result<(), FormatError> {
        match self.bump()? {
            Some(b) if b == expected => Ok(()),
            _ => Err(self.err(format!("expected {what}"))),
        }
    }

    fn parse_literal(&mut self, lit: &str) -> Result<(), FormatError> {
        self.skip_ws()?;
        for &expected in lit.as_bytes() {
            match self.bump()? {
                Some(b) if b == expected => {}
                _ => return Err(self.err(format!("expected `{lit}`"))),
            }
        }
        Ok(())
    }

    fn parse_hex4(&mut self) -> Result<u16, FormatError> {
        let mut value: u16 = 0;
        for _ in 0..4 {
            let b = self
                .bump()?
                .ok_or_else(|| self.err("truncated \\u escape"))?;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(self.err("invalid \\u escape")),
            };
            value = (value << 4) | digit;
        }
        Ok(value)
    }

    fn parse_string(&mut self) -> Result<String, FormatError> {
        self.skip_ws()?;
        if self.bump()? != Some(b'"') {
            return Err(self.err("expected string"));
        }
        let mut out = String::new();
        loop {
            let b = self
                .bump()?
                .ok_or_else(|| self.err("unterminated string"))?;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                let esc = self
                    .bump()?
                    .ok_or_else(|| self.err("truncated escape sequence"))?;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hi = self.parse_hex4()?;
                        let code = if (0xd800..=0xdbff).contains(&hi) {
                            if self.bump()? != Some(b'\\') {
                                return Err(self.err("unpaired high surrogate"));
                            }
                            if self.bump()? != Some(b'u') {
                                return Err(self.err("expected low surrogate"));
                            }
                            let lo = self.parse_hex4()?;
                            if !(0xdc00..=0xdfff).contains(&lo) {
                                return Err(self.err("invalid low surrogate"));
                            }
                            0x10000 + (((hi as u32 - 0xd800) << 10) | (lo as u32 - 0xdc00))
                        } else if (0xdc00..=0xdfff).contains(&hi) {
                            return Err(self.err("unpaired low surrogate"));
                        } else {
                            hi as u32
                        };
                        let Some(ch) = char::from_u32(code) else {
                            return Err(self.err("invalid unicode escape"));
                        };
                        out.push(ch);
                    }
                    _ => return Err(self.err("invalid escape sequence")),
                }
                continue;
            }
            if b < 0x20 {
                return Err(self.err("control character in string"));
            }
            if b < 0x80 {
                out.push(b as char);
            } else {
                let len = match b {
                    0xc0..=0xdf => 2,
                    0xe0..=0xef => 3,
                    0xf0..=0xf7 => 4,
                    _ => return Err(self.err("invalid UTF-8 in string")),
                };
                let mut bytes = vec![b];
                for _ in 1..len {
                    bytes.push(
                        self.bump()?
                            .ok_or_else(|| self.err("truncated UTF-8 in string"))?,
                    );
                }
                let text =
                    std::str::from_utf8(&bytes).map_err(|_| self.err("invalid UTF-8 in string"))?;
                out.push_str(text);
            }
        }
    }

    fn parse_number_raw(&mut self) -> Result<String, FormatError> {
        self.skip_ws()?;
        let mut raw = Vec::new();
        while let Some(b) = self.peek()? {
            if matches!(b, b' ' | b'\n' | b'\r' | b'\t' | b',' | b']' | b'}') {
                break;
            }
            raw.push(b);
            self.pos += 1;
            self.offset += 1;
            if raw.len() > 128 {
                return Err(self.err("number literal too long"));
            }
        }
        if raw.is_empty() {
            return Err(self.err("expected number"));
        }
        let valid = {
            let b = &raw;
            let mut i = 0usize;
            if b.get(i) == Some(&b'-') {
                i += 1;
            }
            match b.get(i) {
                Some(b'0') => i += 1,
                Some(b'1'..=b'9') => {
                    i += 1;
                    while matches!(b.get(i), Some(b'0'..=b'9')) {
                        i += 1;
                    }
                }
                _ => return Err(self.err("invalid number")),
            }
            if b.get(i) == Some(&b'.') {
                i += 1;
                if !matches!(b.get(i), Some(b'0'..=b'9')) {
                    return Err(self.err("invalid number"));
                }
                while matches!(b.get(i), Some(b'0'..=b'9')) {
                    i += 1;
                }
            }
            if matches!(b.get(i), Some(b'e' | b'E')) {
                i += 1;
                if matches!(b.get(i), Some(b'+' | b'-')) {
                    i += 1;
                }
                if !matches!(b.get(i), Some(b'0'..=b'9')) {
                    return Err(self.err("invalid number"));
                }
                while matches!(b.get(i), Some(b'0'..=b'9')) {
                    i += 1;
                }
            }
            i == b.len()
        };
        if !valid {
            return Err(self.err("invalid number"));
        }
        String::from_utf8(raw).map_err(|_| self.err("invalid number"))
    }

    fn parse_u32(&mut self) -> Result<u32, FormatError> {
        let raw = self.parse_number_raw()?;
        raw.parse::<u32>()
            .map_err(|_| self.err("expected an unsigned 32-bit integer"))
    }

    fn parse_u64(&mut self) -> Result<u64, FormatError> {
        let raw = self.parse_number_raw()?;
        raw.parse::<u64>()
            .map_err(|_| self.err("expected an unsigned 64-bit integer"))
    }

    fn parse_f64(&mut self) -> Result<f64, FormatError> {
        let raw = self.parse_number_raw()?;
        let value = raw
            .parse::<f64>()
            .map_err(|_| self.err("expected a number"))?;
        if !value.is_finite() {
            return Err(FormatError::NonFiniteNumber(value));
        }
        Ok(value)
    }

    fn parse_u32_list(&mut self) -> Result<U32List, FormatError> {
        self.skip_ws()?;
        self.expect_byte(b'[', "`[`")?;
        self.skip_ws()?;
        let mut list = U32List::new();
        if self.peek()? == Some(b']') {
            self.bump()?;
            return Ok(list);
        }
        loop {
            let value = self.parse_u32()?;
            list.push(value);
            self.skip_ws()?;
            match self.bump()? {
                Some(b',') => {
                    self.skip_ws()?;
                    if self.peek()? == Some(b']') {
                        return Err(self.err("trailing comma in array"));
                    }
                }
                Some(b']') => return Ok(list),
                _ => return Err(self.err("expected `,` or `]` in array")),
            }
        }
    }

    fn parse_f64_list(&mut self) -> Result<F64List, FormatError> {
        self.skip_ws()?;
        self.expect_byte(b'[', "`[`")?;
        self.skip_ws()?;
        let mut list = F64List::new();
        if self.peek()? == Some(b']') {
            self.bump()?;
            return Ok(list);
        }
        loop {
            let value = self.parse_f64()?;
            list.push(value);
            self.skip_ws()?;
            match self.bump()? {
                Some(b',') => {
                    self.skip_ws()?;
                    if self.peek()? == Some(b']') {
                        return Err(self.err("trailing comma in array"));
                    }
                }
                Some(b']') => return Ok(list),
                _ => return Err(self.err("expected `,` or `]` in array")),
            }
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), FormatError> {
        if depth > 128 {
            return Err(self.err("JSON nesting too deep"));
        }
        self.skip_ws()?;
        let Some(b) = self.peek()? else {
            return Err(self.err("unexpected end of JSON input"));
        };
        match b {
            b'"' => {
                let _ = self.parse_string()?;
                Ok(())
            }
            b'{' => {
                self.bump()?;
                self.skip_ws()?;
                if self.peek()? == Some(b'}') {
                    self.bump()?;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.skip_ws()?;
                    self.expect_byte(b':', "`:`")?;
                    self.skip_value(depth + 1)?;
                    self.skip_ws()?;
                    match self.bump()? {
                        Some(b',') => {
                            self.skip_ws()?;
                        }
                        Some(b'}') => return Ok(()),
                        _ => return Err(self.err("expected `,` or `}` in object")),
                    }
                }
            }
            b'[' => {
                self.bump()?;
                self.skip_ws()?;
                if self.peek()? == Some(b']') {
                    self.bump()?;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws()?;
                    match self.bump()? {
                        Some(b',') => {
                            self.skip_ws()?;
                        }
                        Some(b']') => return Ok(()),
                        _ => return Err(self.err("expected `,` or `]` in array")),
                    }
                }
            }
            b't' => self.parse_literal("true"),
            b'f' => self.parse_literal("false"),
            b'n' => self.parse_literal("null"),
            b'-' | b'0'..=b'9' => {
                let _ = self.parse_number_raw()?;
                Ok(())
            }
            _ => Err(self.err("unexpected character")),
        }
    }
}

struct U32List {
    first: [u32; 2],
    len: usize,
    rest: Vec<u32>,
}

impl U32List {
    fn new() -> Self {
        Self {
            first: [0; 2],
            len: 0,
            rest: Vec::new(),
        }
    }

    fn push(&mut self, value: u32) {
        if self.rest.is_empty() && self.len < 2 {
            self.first[self.len] = value;
            self.len += 1;
        } else {
            if self.rest.is_empty() {
                self.rest.extend_from_slice(&self.first[..self.len]);
            }
            self.rest.push(value);
            self.len += 1;
        }
    }

    fn as_slice(&self) -> &[u32] {
        if self.rest.is_empty() {
            &self.first[..self.len]
        } else {
            &self.rest
        }
    }
}

struct F64List {
    first: [f64; 3],
    len: usize,
    rest: Vec<f64>,
}

impl F64List {
    fn new() -> Self {
        Self {
            first: [0.0; 3],
            len: 0,
            rest: Vec::new(),
        }
    }

    fn push(&mut self, value: f64) {
        if self.rest.is_empty() && self.len < 3 {
            self.first[self.len] = value;
            self.len += 1;
        } else {
            if self.rest.is_empty() {
                self.rest.extend_from_slice(&self.first[..self.len]);
            }
            self.rest.push(value);
            self.len += 1;
        }
    }

    fn as_slice(&self) -> &[f64] {
        if self.rest.is_empty() {
            &self.first[..self.len]
        } else {
            &self.rest
        }
    }
}

fn stream_node(s: &mut JsonStream<impl Read>, circuit: &mut Circuit) -> Result<(), FormatError> {
    s.skip_ws()?;
    s.expect_byte(b'{', "`{`")?;
    s.skip_ws()?;
    if s.peek()? == Some(b'}') {
        return Err(FormatError::Schema("empty node object".to_string()));
    }
    let mut op: Option<String> = None;
    let mut kind: Option<String> = None;
    let mut qubits: Option<U32List> = None;
    let mut params: Option<F64List> = None;
    let mut qubit: Option<u32> = None;
    let mut clbit: Option<u32> = None;
    let mut offset: Option<u32> = None;
    let mut width: Option<u32> = None;
    let mut value: Option<u64> = None;
    let mut block_id: Option<u32> = None;
    let mut decoder_id: Option<u32> = None;
    let mut escalate_to: Option<u32> = None;
    let mut model_id: Option<u32> = None;
    let mut deadline_cycles: Option<u32> = None;
    let mut gap_threshold_q16: Option<i32> = None;
    loop {
        let key = s.parse_string()?;
        s.skip_ws()?;
        s.expect_byte(b':', "`:`")?;
        match key.as_str() {
            "op" => op = Some(s.parse_string()?),
            "kind" => kind = Some(s.parse_string()?),
            "qubits" => qubits = Some(s.parse_u32_list()?),
            "params" => params = Some(s.parse_f64_list()?),
            "qubit" => qubit = Some(s.parse_u32()?),
            "clbit" => clbit = Some(s.parse_u32()?),
            "offset" => offset = Some(s.parse_u32()?),
            "width" => width = Some(s.parse_u32()?),
            "value" => value = Some(s.parse_u64()?),
            "block_id" => block_id = Some(s.parse_u32()?),
            "decoder_id" => decoder_id = Some(s.parse_u32()?),
            "escalate_to" => escalate_to = Some(s.parse_u32()?),
            "model_id" => model_id = Some(s.parse_u32()?),
            "deadline_cycles" => deadline_cycles = Some(s.parse_u32()?),
            "gap_threshold_q16" => {
                let raw = s.parse_number_raw()?;
                gap_threshold_q16 = Some(raw.parse::<i32>().map_err(|_| {
                    FormatError::Schema("gap_threshold_q16 must be i32".to_string())
                })?);
            }
            _ => s.skip_value(0)?,
        }
        s.skip_ws()?;
        match s.bump()? {
            Some(b',') => {
                s.skip_ws()?;
            }
            Some(b'}') => break,
            _ => return Err(s.err("expected `,` or `}` in node object")),
        }
    }
    let op = op.ok_or_else(|| FormatError::Schema("node is missing field `op`".to_string()))?;
    match op.as_str() {
        "gate" => {
            let kind_name = kind.ok_or_else(|| {
                FormatError::Schema("gate node is missing field `kind`".to_string())
            })?;
            let kind = GateKind::ALL
                .iter()
                .copied()
                .find(|k| k.name() == kind_name)
                .ok_or(FormatError::UnknownGateName(kind_name))?;
            let qubits = qubits.ok_or_else(|| {
                FormatError::Schema("gate node is missing field `qubits`".to_string())
            })?;
            let params = params.ok_or_else(|| {
                FormatError::Schema("gate node is missing field `params`".to_string())
            })?;
            circuit.try_add_gate(kind, qubits.as_slice(), params.as_slice())?;
        }
        "measure" => {
            let qubit = qubit.ok_or_else(|| {
                FormatError::Schema("measure node is missing field `qubit`".to_string())
            })?;
            let clbit = clbit.ok_or_else(|| {
                FormatError::Schema("measure node is missing field `clbit`".to_string())
            })?;
            circuit.try_add_measure(qubit, clbit)?;
        }
        "reset" => {
            let qubit = qubit.ok_or_else(|| {
                FormatError::Schema("reset node is missing field `qubit`".to_string())
            })?;
            circuit.try_add_reset(qubit)?;
        }
        "barrier" => {
            let qubits = qubits.ok_or_else(|| {
                FormatError::Schema("barrier node is missing field `qubits`".to_string())
            })?;
            circuit.try_add_barrier(qubits.as_slice())?;
        }
        "if" => {
            let offset = offset.ok_or_else(|| {
                FormatError::Schema("if node is missing field `offset`".to_string())
            })?;
            let width = width.ok_or_else(|| {
                FormatError::Schema("if node is missing field `width`".to_string())
            })?;
            let value = value.ok_or_else(|| {
                FormatError::Schema("if node is missing field `value`".to_string())
            })?;
            circuit.try_add_if(Condition {
                offset,
                width,
                value,
            })?;
        }
        "endif" => {
            circuit.try_add_end_if()?;
        }
        "decode" => {
            let missing =
                |name: &str| FormatError::Schema(format!("decode node is missing field `{name}`"));
            let qubits = qubits.ok_or_else(|| missing("qubits"))?;
            let policy = qcc_core::CertPolicy {
                block_id: block_id.ok_or_else(|| missing("block_id"))?,
                decoder_id: decoder_id
                    .ok_or_else(|| missing("decoder_id"))?
                    .try_into()
                    .map_err(|_| FormatError::Schema("decoder_id must fit u8".to_string()))?,
                escalate_to: escalate_to
                    .ok_or_else(|| missing("escalate_to"))?
                    .try_into()
                    .map_err(|_| FormatError::Schema("escalate_to must fit u8".to_string()))?,
                model_id: model_id.ok_or_else(|| missing("model_id"))?,
                deadline_cycles: deadline_cycles
                    .ok_or_else(|| missing("deadline_cycles"))?
                    .try_into()
                    .map_err(|_| FormatError::Schema("deadline_cycles must fit u16".to_string()))?,
                gap_threshold_q16: gap_threshold_q16.ok_or_else(|| missing("gap_threshold_q16"))?,
            };
            let idx = circuit.add_cert_policy(policy);
            circuit.try_add_decode(idx, qubits.as_slice())?;
        }
        other => {
            return Err(FormatError::Schema(format!(
                "node op has unknown value `{other}`"
            )));
        }
    }
    Ok(())
}

fn stream_nodes(s: &mut JsonStream<impl Read>, circuit: &mut Circuit) -> Result<(), FormatError> {
    s.skip_ws()?;
    s.expect_byte(b'[', "`[`")?;
    s.skip_ws()?;
    if s.peek()? == Some(b']') {
        s.bump()?;
        return Ok(());
    }
    loop {
        stream_node(s, circuit)?;
        s.skip_ws()?;
        match s.bump()? {
            Some(b',') => {
                s.skip_ws()?;
                if s.peek()? == Some(b']') {
                    return Err(s.err("trailing comma in nodes array"));
                }
            }
            Some(b']') => return Ok(()),
            _ => return Err(s.err("expected `,` or `]` in nodes array")),
        }
    }
}

/// Streaming lossless JSON decoder. It consumes the stream without building a
/// full JSON value tree; the header fields `format`, `version`, `num_qubits`,
/// and `num_clbits` must appear before `nodes` (the canonical order emitted by
/// [`write_json`]). [`from_json`] remains available for arbitrary field order
/// on in-memory strings.
pub fn from_json_reader<R: Read>(reader: R) -> Result<Circuit, FormatError> {
    let mut s = JsonStream::new(reader);
    s.skip_ws()?;
    s.expect_byte(b'{', "`{`")?;
    s.skip_ws()?;
    if s.peek()? == Some(b'}') {
        return Err(FormatError::Schema("top-level object is empty".to_string()));
    }
    let mut have_format = false;
    let mut have_version = false;
    let mut num_qubits: Option<u32> = None;
    let mut num_clbits: Option<u32> = None;
    let mut circuit: Option<Circuit> = None;
    loop {
        let key = s.parse_string()?;
        s.skip_ws()?;
        s.expect_byte(b':', "`:`")?;
        match key.as_str() {
            "format" => {
                let tag = s.parse_string()?;
                if tag != "qcc.circuit" {
                    return Err(FormatError::Schema(format!(
                        "unsupported format tag `{tag}`"
                    )));
                }
                have_format = true;
            }
            "version" => {
                let version = s.parse_u32()?;
                if version != 1 {
                    return Err(FormatError::UnsupportedVersion(version));
                }
                have_version = true;
            }
            "num_qubits" => num_qubits = Some(s.parse_u32()?),
            "num_clbits" => num_clbits = Some(s.parse_u32()?),
            "nodes" => {
                if !have_format || !have_version {
                    return Err(FormatError::Schema(
                        "streaming JSON requires format/version before nodes".to_string(),
                    ));
                }
                let nq = num_qubits.ok_or_else(|| {
                    FormatError::Schema(
                        "streaming JSON requires num_qubits before nodes".to_string(),
                    )
                })?;
                let nc = num_clbits.ok_or_else(|| {
                    FormatError::Schema(
                        "streaming JSON requires num_clbits before nodes".to_string(),
                    )
                })?;
                if circuit.is_some() {
                    return Err(FormatError::Schema("duplicate `nodes` field".to_string()));
                }
                let mut c = Circuit::new(nq, nc);
                stream_nodes(&mut s, &mut c)?;
                circuit = Some(c);
            }
            _ => s.skip_value(0)?,
        }
        s.skip_ws()?;
        match s.bump()? {
            Some(b',') => {
                s.skip_ws()?;
            }
            Some(b'}') => break,
            _ => return Err(s.err("expected `,` or `}` in top-level object")),
        }
    }
    if !have_format || !have_version {
        return Err(FormatError::Schema(
            "missing format or version field".to_string(),
        ));
    }
    let circuit =
        circuit.ok_or_else(|| FormatError::Schema("missing `nodes` field".to_string()))?;
    s.skip_ws()?;
    if s.peek()?.is_some() {
        return Err(s.err("trailing characters after JSON value"));
    }
    circuit.validate()?;
    Ok(circuit)
}
