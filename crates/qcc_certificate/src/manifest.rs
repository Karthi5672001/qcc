//! Parser for the certificate manifest written by `qcc compile --certify`.
//!
//! The manifest is a small JSON sidecar that summarises the certificate
//! decode points of a compiled circuit; the same policy fields are also
//! embedded in each `decode` node of the circuit itself. This module reads
//! the sidecar without pulling in a JSON dependency, so a harness can load
//! it and check policy/decode-point consistency.
//!
//! Schema:
//!
//! ```json
//! {
//!   "cert_schema": 1,
//!   "decode_points": [
//!     {"node_index": 14, "qubits": [0, 1, 2], "block_id": 0, "decoder_id": 1,
//!      "escalate_to": 2, "model_id": 0, "deadline_cycles": 250,
//!      "gap_threshold_q16": 0}
//!   ]
//! }
//! ```

use qcc_core::CertPolicy;

/// One decode point from a certificate manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestDecodePoint {
    /// Index of the `decode` node in the compiled circuit.
    pub node_index: usize,
    /// Qubits the decode point covers.
    pub qubits: Vec<u32>,
    /// Certificate policy stored on the decode point.
    pub policy: CertPolicy,
}

/// Parsed certificate manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CertManifest {
    /// Manifest schema version (currently 1).
    pub cert_schema: u32,
    /// Decode points in manifest order.
    pub decode_points: Vec<ManifestDecodePoint>,
}

fn key_rest<'a>(json: &'a str, key: &str) -> Result<&'a str, String> {
    let needle = format!("\"{key}\"");
    let pos = json
        .find(&needle)
        .ok_or_else(|| format!("manifest is missing `{key}`"))?;
    let rest = json[pos + needle.len()..].trim_start();
    let rest = rest
        .strip_prefix(':')
        .ok_or_else(|| format!("manifest: expected `:` after `{key}`"))?;
    Ok(rest.trim_start())
}

fn parse_i64(json: &str, key: &str) -> Result<i64, String> {
    let rest = key_rest(json, key)?;
    let token: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '-')
        .collect();
    token
        .parse::<i64>()
        .map_err(|_| format!("manifest: `{key}` is not an integer (`{token}`)"))
}

fn parse_u32(json: &str, key: &str) -> Result<u32, String> {
    let value = parse_i64(json, key)?;
    u32::try_from(value).map_err(|_| format!("manifest: `{key}` out of range ({value})"))
}

fn parse_u8(json: &str, key: &str) -> Result<u8, String> {
    let value = parse_i64(json, key)?;
    u8::try_from(value).map_err(|_| format!("manifest: `{key}` out of range ({value})"))
}

fn parse_u16(json: &str, key: &str) -> Result<u16, String> {
    let value = parse_i64(json, key)?;
    u16::try_from(value).map_err(|_| format!("manifest: `{key}` out of range ({value})"))
}

fn parse_u32_list(json: &str, key: &str) -> Result<Vec<u32>, String> {
    let rest = key_rest(json, key)?;
    let rest = rest
        .strip_prefix('[')
        .ok_or_else(|| format!("manifest: `{key}` must be an array"))?;
    let end = rest
        .find(']')
        .ok_or_else(|| format!("manifest: `{key}` array is unterminated"))?;
    let inner = rest[..end].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    inner
        .split(',')
        .map(|item| {
            item.trim().parse::<u32>().map_err(|_| {
                format!(
                    "manifest: `{key}` has a non-integer entry `{}`",
                    item.trim()
                )
            })
        })
        .collect()
}

/// Index of the `]` closing an array whose opening `[` has already been
/// consumed (`rest` starts just after it). Tracks nested arrays such as a
/// decode point's `qubits` list.
fn array_end(rest: &str) -> Option<usize> {
    let mut depth = 1usize;
    for (i, ch) in rest.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Split the text between the outer `[` and `]` of `decode_points` into
/// top-level `{...}` objects. The manifest contains no braces inside strings,
/// so brace depth is sufficient.
fn split_objects(list: &str) -> Result<Vec<&str>, String> {
    let mut objects = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in list.char_indices() {
        match ch {
            '{' => {
                if depth == 0 {
                    start = i;
                }
                depth += 1;
            }
            '}' => {
                if depth == 0 {
                    return Err("manifest: unbalanced `}` in decode_points".to_string());
                }
                depth -= 1;
                if depth == 0 {
                    objects.push(&list[start..=i]);
                }
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err("manifest: unterminated object in decode_points".to_string());
    }
    Ok(objects)
}

fn parse_decode_point(obj: &str) -> Result<ManifestDecodePoint, String> {
    let node_index = parse_u32(obj, "node_index")? as usize;
    let qubits = parse_u32_list(obj, "qubits")?;
    let policy = CertPolicy {
        block_id: parse_u32(obj, "block_id")?,
        decoder_id: parse_u8(obj, "decoder_id")?,
        escalate_to: parse_u8(obj, "escalate_to")?,
        model_id: parse_u32(obj, "model_id")?,
        deadline_cycles: parse_u16(obj, "deadline_cycles")?,
        gap_threshold_q16: parse_i64(obj, "gap_threshold_q16")?
            .try_into()
            .map_err(|_| "manifest: `gap_threshold_q16` does not fit in i32".to_string())?,
    };
    Ok(ManifestDecodePoint {
        node_index,
        qubits,
        policy,
    })
}

/// Parse a certificate manifest sidecar produced by `qcc compile --certify`.
///
/// Returns an error string if the schema tag is unsupported or a field is
/// missing or malformed.
pub fn parse_manifest(json: &str) -> Result<CertManifest, String> {
    let cert_schema = parse_u32(json, "cert_schema")?;
    if cert_schema != 1 {
        return Err(format!(
            "unsupported certificate manifest schema {cert_schema} (expected 1)"
        ));
    }
    let rest = key_rest(json, "decode_points")?;
    let rest = rest
        .strip_prefix('[')
        .ok_or_else(|| "manifest: `decode_points` must be an array".to_string())?;
    let end = array_end(rest)
        .ok_or_else(|| "manifest: `decode_points` array is unterminated".to_string())?;
    let inner = &rest[..end];
    let mut decode_points = Vec::new();
    for obj in split_objects(inner)? {
        decode_points.push(parse_decode_point(obj)?);
    }
    Ok(CertManifest {
        cert_schema,
        decode_points,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{
  "cert_schema": 1,
  "decode_points": [
    {"node_index": 14, "qubits": [0, 1, 2], "block_id": 0, "decoder_id": 1, "escalate_to": 2, "model_id": 0, "deadline_cycles": 250, "gap_threshold_q16": -65536},
    {"node_index": 20, "qubits": [3], "block_id": 1, "decoder_id": 4, "escalate_to": 0, "model_id": 9, "deadline_cycles": 80, "gap_threshold_q16": 32768}
  ]
}"#;

    #[test]
    fn parses_sample_manifest() {
        let parsed = parse_manifest(SAMPLE).unwrap();
        assert_eq!(parsed.cert_schema, 1);
        assert_eq!(parsed.decode_points.len(), 2);
        assert_eq!(parsed.decode_points[0].node_index, 14);
        assert_eq!(parsed.decode_points[0].qubits, vec![0, 1, 2]);
        assert_eq!(parsed.decode_points[0].policy.gap_threshold_q16, -65536);
        assert_eq!(parsed.decode_points[1].policy.deadline_cycles, 80);
        assert_eq!(parsed.decode_points[1].policy.escalate_to, 0);
    }

    #[test]
    fn parses_empty_manifest_and_rejects_bad_schema() {
        let empty = parse_manifest("{\"cert_schema\": 1, \"decode_points\": []}").unwrap();
        assert!(empty.decode_points.is_empty());
        assert!(parse_manifest("{\"cert_schema\": 2, \"decode_points\": []}").is_err());
        assert!(parse_manifest("{\"cert_schema\": 1}").is_err());
    }
}
