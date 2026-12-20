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

/// Serialize `circuit` as compact canonical JSON.
pub fn to_json(circuit: &Circuit) -> Result<String, FormatError> {
    let mut nodes = Vec::new();
    for node in circuit.iter() {
        nodes.push(node_json(&node)?);
    }
    Ok(format!(
        "{{\"format\":\"qcc.circuit\",\"version\":1,\"num_qubits\":{},\"num_clbits\":{},\"nodes\":[{}]}}",
        circuit.num_qubits(),
        circuit.num_clbits(),
        nodes.join(",")
    ))
}

/// Serialize `circuit` as readable pretty-printed JSON (one node per line).
pub fn to_json_pretty(circuit: &Circuit) -> Result<String, FormatError> {
    let mut nodes = Vec::new();
    for node in circuit.iter() {
        nodes.push(node_json(&node)?);
    }
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"format\": \"qcc.circuit\",\n");
    out.push_str("  \"version\": 1,\n");
    out.push_str(&format!("  \"num_qubits\": {},\n", circuit.num_qubits()));
    out.push_str(&format!("  \"num_clbits\": {},\n", circuit.num_clbits()));
    if nodes.is_empty() {
        out.push_str("  \"nodes\": []\n");
    } else {
        out.push_str("  \"nodes\": [\n");
        for (i, node) in nodes.iter().enumerate() {
            out.push_str("    ");
            out.push_str(node);
            if i + 1 != nodes.len() {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("  ]\n");
    }
    out.push_str("}\n");
    Ok(out)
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

fn node_json(node: &qcc_core::NodeRef<'_>) -> Result<String, FormatError> {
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
