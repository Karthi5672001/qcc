//! `qcc` command-line compiler frontend.
//!
//! M6 scope: parse QASM 2 or lossless JSON/binary circuits, optionally run the
//! peephole optimizer, transpile to a hardware target (coupling graph +
//! native basis), optionally report a schedule, and emit QASM 2 or lossless
//! JSON/binary output.

use qcc_core::{Circuit, NodeId};
use qcc_format::{from_binary_reader, from_json_reader, write_binary, write_json};
use qcc_parse::{parse_file, parse_str};
use qcc_sched::{TimingModel, schedule};
use qcc_synth::{NativeBasis, lower_to_basis};
use qcc_target::{CouplingMap, LayoutStrategy, Target, choose_layout, restore_layout_owned, route};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

const USAGE: &str = "\
qcc — self-built quantum compiler

Usage:
  qcc compile <INPUT> [OPTIONS]   Compile / convert a circuit
  qcc targets                    List built-in targets, bases, formats
  qcc --help | --version

Run `qcc compile --help` for compile options.

Compile inputs:
  QASM 2 source, lossless JSON (`qcc.circuit` v1), or lossless binary (`QCCB`).
  Use `-` as INPUT to read from stdin. Input format is auto-detected unless
  `--input-format` is given.

Compile pipeline:
  parse -> optional peephole optimize -> optional target transpile
        -> optional schedule report -> serialize to chosen backend.

Lossless JSON (`qcc.circuit` v1) and binary formats preserve every operation,
including measurements, resets, barriers, and nested `if ... endif` regions.
QASM 2 output is offered for compatibility but, per QASM 2 limits, cannot
represent arbitrary guarded regions; use JSON or binary for those.
";

const COMPILE_USAGE: &str = "\
Usage: qcc compile <INPUT> [OPTIONS]

Input / output:
  -i, --input <PATH>            Input path (alternative to positional INPUT; `-` = stdin)
  -o, --output <PATH>           Output path (default stdout; `-` = stdout)
  --input-format <FMT>          auto | qasm | json | binary (default auto)
  -f, --format <FMT>            qasm | json | json-pretty | binary
                                (default inferred from output extension, else qasm)
  --optimize                    Run peephole optimization before target transpile
  --schedule                    Compute and report ASAP/ALAP schedule on stderr
  --oneq <FLOAT>                One-qubit gate duration for --schedule (default 1.0)
  --twoq <FLOAT>                Two-qubit gate duration for --schedule (default 1.0)
  --measure <FLOAT>             Measurement duration for --schedule (default 1.0)
  --reset <FLOAT>               Reset duration for --schedule (default 1.0)
  -v, --verbose                 Print pipeline statistics on stderr

Certificate decode points (inserted after transpilation, before scheduling):
  --certify                     Insert a certificate decode point after every barrier
                                and at the end of the circuit
  --manifest <PATH>             Write the certificate manifest JSON here (default:
                                <output>.cert.json when -o names a file)
  --decode-deadline <N>         Decode deadline in cycles (default 250)
  --decoder-id <N>              Fast decoder id stored in decode policies (default 1)
  --escalate-to <N>             Escalation decoder id, 0 = none (default 2)
  --model-id <N>                Noise-model id stored in decode policies (default 0)
  --gap-threshold <FLOAT>       Escalation gap threshold in nats (default 0.0)
  --decode-duration <FLOAT>     Decode service time for --schedule (default 0.0)

Target transpilation (omit --target or use --target none to skip):
  --target <NAME>               none | line | ring | grid | star | complete | custom
  --qubits <N>                  Physical qubit count for line/ring/star/complete/custom
  --rows <R> --cols <C>         Grid dimensions (grid target)
  --edges <A-B,C-D,...>         Custom undirected coupling edges (custom target)
  --basis <NAME>                u3-cx | u3-cz | rz-ry-cx | rz-ry-cz |
                                rz-rx-cx | rz-rx-cz (default u3-cx)
  --layout <NAME>               trivial | greedy | fixed (default trivial)
  --initial-layout <P0,P1,...>  Explicit logical->physical layout (implies fixed)
  --keep-final-layout           Keep router's final layout (fewer SWAPs); by
                                default compiled circuits append SWAPs to restore
                                logical qubits to their initial physical positions
  -h, --help                    Show this help
";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputFormat {
    Auto,
    Qasm,
    Json,
    Binary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    Qasm,
    Json,
    JsonPretty,
    Binary,
}

#[derive(Debug)]
struct CompileArgs {
    input: Option<String>,
    output: Option<String>,
    input_format: InputFormat,
    format: Option<OutputFormat>,
    optimize: bool,
    schedule: bool,
    oneq: f64,
    twoq: f64,
    measure: f64,
    reset: f64,
    verbose: bool,
    target: String,
    qubits: Option<u32>,
    rows: Option<u32>,
    cols: Option<u32>,
    edges: Option<String>,
    basis: String,
    layout: String,
    initial_layout: Option<String>,
    keep_final_layout: bool,
    certify: bool,
    manifest: Option<String>,
    decode_deadline: u16,
    decoder_id: u8,
    escalate_to: u8,
    model_id: u32,
    gap_threshold: f64,
    decode_duration: f64,
}

impl Default for CompileArgs {
    fn default() -> Self {
        Self {
            input: None,
            output: None,
            input_format: InputFormat::Auto,
            format: None,
            optimize: false,
            schedule: false,
            oneq: 1.0,
            twoq: 1.0,
            measure: 1.0,
            reset: 1.0,
            verbose: false,
            target: "none".to_string(),
            qubits: None,
            rows: None,
            cols: None,
            edges: None,
            basis: "u3-cx".to_string(),
            layout: "trivial".to_string(),
            initial_layout: None,
            keep_final_layout: false,
            certify: false,
            manifest: None,
            decode_deadline: 250,
            decoder_id: 1,
            escalate_to: 2,
            model_id: 0,
            gap_threshold: 0.0,
            decode_duration: 0.0,
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => std::process::exit(code),
        Err(message) => {
            eprintln!("error: {message}");
            std::process::exit(1);
        }
    }
}

fn run(args: &[String]) -> Result<i32, String> {
    let Some(first) = args.first() else {
        return Err(format!("missing command\n\n{USAGE}"));
    };
    match first.as_str() {
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            Ok(0)
        }
        "-V" | "--version" | "version" => {
            println!("qcc {}", env!("CARGO_PKG_VERSION"));
            Ok(0)
        }
        "targets" => {
            if args[1..].iter().any(|a| a == "-h" || a == "--help") {
                print!("{USAGE}");
            } else {
                print_targets();
            }
            Ok(0)
        }
        "compile" | "transpile" => compile_command(&args[1..]),
        other => Err(format!("unknown command `{other}`\n\n{USAGE}")),
    }
}

fn print_targets() {
    println!("topologies: none, line, ring, grid, star, complete, custom");
    println!("bases: u3-cx, u3-cz, rz-ry-cx, rz-ry-cz, rz-rx-cx, rz-rx-cz");
    println!("layouts: greedy, trivial, fixed (--initial-layout P0,P1,...)");
    println!("output formats: qasm, json, json-pretty, binary");
    println!("input formats: auto, qasm, json, binary");
}

fn next_value(
    args: &[String],
    i: &mut usize,
    inline: Option<&str>,
    flag: &str,
) -> Result<String, String> {
    if let Some(v) = inline {
        if v.is_empty() {
            return Err(format!("option `{flag}` requires a value"));
        }
        return Ok(v.to_string());
    }
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("option `{flag}` requires a value"))
}

fn parse_args(args: &[String]) -> Result<CompileArgs, String> {
    let mut out = CompileArgs::default();
    let mut i = 0usize;
    while i < args.len() {
        let raw = args[i].clone();
        if raw == "-" || !raw.starts_with('-') {
            if out.input.is_some() {
                return Err(format!("unexpected extra positional argument `{raw}`"));
            }
            out.input = Some(raw);
            i += 1;
            continue;
        }
        let (name, inline) = match raw.split_once('=') {
            Some((n, v)) => (n.to_string(), Some(v.to_string())),
            None => (raw.clone(), None),
        };
        let inline_ref = inline.as_deref();
        match name.as_str() {
            "-h" | "--help" => {
                print!("{COMPILE_USAGE}");
                std::process::exit(0);
            }
            "-i" | "--input" => {
                if out.input.is_some() {
                    return Err("input specified more than once".to_string());
                }
                out.input = Some(next_value(args, &mut i, inline_ref, &name)?);
            }
            "-o" | "--output" => {
                out.output = Some(next_value(args, &mut i, inline_ref, &name)?);
            }
            "--input-format" => {
                let v = next_value(args, &mut i, inline_ref, &name)?;
                out.input_format = parse_input_format(&v)?;
            }
            "-f" | "--format" => {
                let v = next_value(args, &mut i, inline_ref, &name)?;
                out.format = Some(parse_output_format(&v)?);
            }
            "--optimize" => {
                if inline.is_some() {
                    return Err("--optimize does not take a value".to_string());
                }
                out.optimize = true;
            }
            "--schedule" => {
                if inline.is_some() {
                    return Err("--schedule does not take a value".to_string());
                }
                out.schedule = true;
            }
            "--oneq" => {
                out.oneq = parse_f64_arg(&name, &next_value(args, &mut i, inline_ref, &name)?)?
            }
            "--twoq" => {
                out.twoq = parse_f64_arg(&name, &next_value(args, &mut i, inline_ref, &name)?)?
            }
            "--measure" => {
                out.measure = parse_f64_arg(&name, &next_value(args, &mut i, inline_ref, &name)?)?
            }
            "--reset" => {
                out.reset = parse_f64_arg(&name, &next_value(args, &mut i, inline_ref, &name)?)?
            }
            "-v" | "--verbose" => {
                if inline.is_some() {
                    return Err(format!("{name} does not take a value"));
                }
                out.verbose = true;
            }
            "--target" => {
                out.target = next_value(args, &mut i, inline_ref, &name)?.to_ascii_lowercase()
            }
            "--qubits" => {
                out.qubits = Some(parse_u32_arg(
                    &name,
                    &next_value(args, &mut i, inline_ref, &name)?,
                )?)
            }
            "--rows" => {
                out.rows = Some(parse_u32_arg(
                    &name,
                    &next_value(args, &mut i, inline_ref, &name)?,
                )?)
            }
            "--cols" => {
                out.cols = Some(parse_u32_arg(
                    &name,
                    &next_value(args, &mut i, inline_ref, &name)?,
                )?)
            }
            "--edges" => out.edges = Some(next_value(args, &mut i, inline_ref, &name)?),
            "--basis" => {
                out.basis = next_value(args, &mut i, inline_ref, &name)?.to_ascii_lowercase()
            }
            "--layout" => {
                out.layout = next_value(args, &mut i, inline_ref, &name)?.to_ascii_lowercase()
            }
            "--initial-layout" => {
                out.initial_layout = Some(next_value(args, &mut i, inline_ref, &name)?)
            }
            "--keep-final-layout" => {
                if inline.is_some() {
                    return Err("--keep-final-layout does not take a value".to_string());
                }
                out.keep_final_layout = true;
            }
            "--certify" => {
                if inline.is_some() {
                    return Err("--certify does not take a value".to_string());
                }
                out.certify = true;
            }
            "--manifest" => {
                out.manifest = Some(next_value(args, &mut i, inline_ref, &name)?);
            }
            "--decode-deadline" => {
                let raw = next_value(args, &mut i, inline_ref, &name)?;
                let v = parse_u32_arg(&name, &raw)?;
                out.decode_deadline = v
                    .try_into()
                    .map_err(|_| format!("option `{name}` must fit in 0..={}", u16::MAX))?;
            }
            "--decoder-id" => {
                let raw = next_value(args, &mut i, inline_ref, &name)?;
                let v = parse_u32_arg(&name, &raw)?;
                out.decoder_id = v
                    .try_into()
                    .map_err(|_| format!("option `{name}` must fit in 0..={}", u8::MAX))?;
            }
            "--escalate-to" => {
                let raw = next_value(args, &mut i, inline_ref, &name)?;
                let v = parse_u32_arg(&name, &raw)?;
                out.escalate_to = v
                    .try_into()
                    .map_err(|_| format!("option `{name}` must fit in 0..={}", u8::MAX))?;
            }
            "--model-id" => {
                out.model_id = parse_u32_arg(&name, &next_value(args, &mut i, inline_ref, &name)?)?
            }
            "--gap-threshold" => {
                out.gap_threshold =
                    parse_f64_arg(&name, &next_value(args, &mut i, inline_ref, &name)?)?
            }
            "--decode-duration" => {
                out.decode_duration =
                    parse_f64_arg(&name, &next_value(args, &mut i, inline_ref, &name)?)?
            }
            other => {
                return Err(format!(
                    "unknown option `{other}`\n\nRun `qcc compile --help`."
                ));
            }
        }
        i += 1;
    }
    Ok(out)
}

fn parse_f64_arg(flag: &str, raw: &str) -> Result<f64, String> {
    raw.parse::<f64>()
        .map_err(|_| format!("option `{flag}` expects a floating-point value, got `{raw}`"))
}

fn parse_u32_arg(flag: &str, raw: &str) -> Result<u32, String> {
    raw.parse::<u32>()
        .map_err(|_| format!("option `{flag}` expects a non-negative integer, got `{raw}`"))
}

fn parse_input_format(raw: &str) -> Result<InputFormat, String> {
    match raw.to_ascii_lowercase().as_str() {
        "auto" => Ok(InputFormat::Auto),
        "qasm" | "qasm2" => Ok(InputFormat::Qasm),
        "json" => Ok(InputFormat::Json),
        "binary" | "bin" => Ok(InputFormat::Binary),
        other => Err(format!(
            "unknown input format `{other}` (expected auto, qasm, json, or binary)"
        )),
    }
}

fn parse_output_format(raw: &str) -> Result<OutputFormat, String> {
    match raw.to_ascii_lowercase().as_str() {
        "qasm" | "qasm2" => Ok(OutputFormat::Qasm),
        "json" => Ok(OutputFormat::Json),
        "json-pretty" | "pretty-json" => Ok(OutputFormat::JsonPretty),
        "binary" | "bin" => Ok(OutputFormat::Binary),
        other => Err(format!(
            "unknown output format `{other}` (expected qasm, json, json-pretty, or binary)"
        )),
    }
}

fn parse_basis(raw: &str) -> Result<NativeBasis, String> {
    let normalized = raw.to_ascii_lowercase().replace('_', "-");
    match normalized.as_str() {
        "u3-cx" => Ok(NativeBasis::u3_cx()),
        "u3-cz" => Ok(NativeBasis::new(
            qcc_synth::OneQubitBasis::U3,
            qcc_synth::TwoQubitBasis::Cz,
        )),
        "rz-ry-cx" => Ok(NativeBasis::rz_ry_cx()),
        "rz-ry-cz" => Ok(NativeBasis::rz_ry_cz()),
        "rz-rx-cx" => Ok(NativeBasis::rz_rx_cx()),
        "rz-rx-cz" => Ok(NativeBasis::rz_rx_cz()),
        other => Err(format!(
            "unknown basis `{other}` (expected u3-cx, u3-cz, rz-ry-cx, rz-ry-cz, rz-rx-cx, or rz-rx-cz)"
        )),
    }
}

fn parse_layout(args: &CompileArgs) -> Result<LayoutStrategy, String> {
    if let Some(raw) = &args.initial_layout {
        let mut map = Vec::new();
        for part in raw.split(',') {
            let part = part.trim();
            if part.is_empty() {
                return Err("--initial-layout contains an empty entry".to_string());
            }
            map.push(part.parse::<u32>().map_err(|_| {
                format!("--initial-layout expects comma-separated integers, got `{part}`")
            })?);
        }
        return Ok(LayoutStrategy::Fixed(map));
    }
    match args.layout.as_str() {
        "greedy" => Ok(LayoutStrategy::Greedy),
        "trivial" => Ok(LayoutStrategy::Trivial),
        "fixed" => Err("--layout fixed requires --initial-layout P0,P1,...".to_string()),
        other => Err(format!(
            "unknown layout `{other}` (expected greedy, trivial, or fixed)"
        )),
    }
}

fn parse_edges(raw: &str, qubits: Option<u32>) -> Result<CouplingMap, String> {
    let mut edges = Vec::new();
    let mut max_q: Option<u32> = None;
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (a, b) = part
            .split_once('-')
            .ok_or_else(|| format!("--edges entry `{part}` must have the form A-B"))?;
        let a = a
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("--edges endpoint `{a}` is not a valid qubit"))?;
        let b = b
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("--edges endpoint `{b}` is not a valid qubit"))?;
        max_q = Some(max_q.map_or(a.max(b), |m| m.max(a).max(b)));
        edges.push((a, b));
    }
    if edges.is_empty() {
        return Err("--target custom requires at least one edge via --edges".to_string());
    }
    let n = match qubits {
        Some(n) => n,
        None => max_q.expect("at least one edge") + 1,
    };
    CouplingMap::from_edges(n, &edges).map_err(|e| format!("invalid coupling graph: {e}"))
}

fn build_target(args: &CompileArgs) -> Result<Option<Target>, String> {
    if args.target == "none" {
        return Ok(None);
    }
    let basis = parse_basis(&args.basis)?;
    let coupling = match args.target.as_str() {
        "line" | "ring" | "star" | "complete" => {
            let n = args
                .qubits
                .ok_or_else(|| format!("--target {} requires --qubits N", args.target))?;
            match args.target.as_str() {
                "line" => CouplingMap::line(n),
                "ring" => CouplingMap::ring(n),
                "star" => CouplingMap::star(n),
                "complete" => CouplingMap::complete(n),
                _ => unreachable!(),
            }
        }
        "grid" => {
            let rows = args
                .rows
                .ok_or("--target grid requires --rows R and --cols C")?;
            let cols = args
                .cols
                .ok_or("--target grid requires --rows R and --cols C")?;
            if rows == 0 || cols == 0 {
                return Err("--target grid requires positive --rows and --cols".to_string());
            }
            CouplingMap::grid(rows, cols)
        }
        "custom" => {
            let edges = args
                .edges
                .as_deref()
                .ok_or("--target custom requires --edges A-B,C-D,...")?;
            parse_edges(edges, args.qubits)?
        }
        other => {
            return Err(format!(
                "unknown target `{other}` (expected none, line, ring, grid, star, complete, or custom)"
            ));
        }
    };
    Ok(Some(Target::new(coupling, basis)))
}

fn detect_input_format(bytes: &[u8]) -> InputFormat {
    if bytes.starts_with(&qcc_format::binary::MAGIC) {
        return InputFormat::Binary;
    }
    let first = bytes
        .iter()
        .copied()
        .find(|b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'));
    if first == Some(b'{') {
        InputFormat::Json
    } else {
        InputFormat::Qasm
    }
}

fn parse_input_bytes(bytes: &[u8], format: InputFormat, label: &str) -> Result<Circuit, String> {
    let format = if format == InputFormat::Auto {
        detect_input_format(bytes)
    } else {
        format
    };
    match format {
        InputFormat::Qasm => {
            let text = std::str::from_utf8(bytes)
                .map_err(|e| format!("QASM input {label} is not valid UTF-8: {e}"))?;
            parse_str(text).map_err(|e| format!("QASM parse error in {label}: {e}"))
        }
        InputFormat::Json => {
            from_json_reader(bytes).map_err(|e| format!("JSON input error in {label}: {e}"))
        }
        InputFormat::Binary => {
            from_binary_reader(bytes).map_err(|e| format!("binary input error in {label}: {e}"))
        }
        InputFormat::Auto => unreachable!("auto format is resolved above"),
    }
}

fn read_input(path: &str, format: InputFormat) -> Result<Circuit, String> {
    if path == "-" {
        let mut bytes = Vec::new();
        std::io::stdin()
            .read_to_end(&mut bytes)
            .map_err(|e| format!("could not read stdin: {e}"))?;
        return parse_input_bytes(&bytes, format, "stdin");
    }
    let effective = if format == InputFormat::Auto {
        let mut file = fs::File::open(path).map_err(|e| format!("could not open `{path}`: {e}"))?;
        let mut head = [0u8; 64];
        let n = file
            .read(&mut head)
            .map_err(|e| format!("could not read `{path}`: {e}"))?;
        detect_input_format(&head[..n])
    } else {
        format
    };
    match effective {
        InputFormat::Qasm => {
            parse_file(path).map_err(|e| format!("QASM parse error in `{path}`: {e}"))
        }
        InputFormat::Json => {
            let file = File::open(path).map_err(|e| format!("could not open `{path}`: {e}"))?;
            from_json_reader(file).map_err(|e| format!("JSON input error in `{path}`: {e}"))
        }
        InputFormat::Binary => {
            let file = File::open(path).map_err(|e| format!("could not open `{path}`: {e}"))?;
            from_binary_reader(file).map_err(|e| format!("binary input error in `{path}`: {e}"))
        }
        InputFormat::Auto => unreachable!("auto format is resolved above"),
    }
}

fn infer_output_format(output: Option<&str>) -> OutputFormat {
    let Some(path) = output else {
        return OutputFormat::Qasm;
    };
    if path == "-" {
        return OutputFormat::Qasm;
    }
    let lower = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    match lower.as_deref() {
        Some("json") => OutputFormat::JsonPretty,
        Some("qcc") | Some("bin") | Some("qbin") => OutputFormat::Binary,
        Some("qasm") | Some("qs") => OutputFormat::Qasm,
        _ => OutputFormat::Qasm,
    }
}

fn write_circuit_to<W: Write>(
    circuit: &Circuit,
    format: OutputFormat,
    w: &mut W,
) -> Result<(), String> {
    match format {
        OutputFormat::Qasm => qcc_parse::write_qasm(circuit, w).map_err(|e| {
            format!(
                "QASM backend cannot represent this circuit: {e}; \
                 use --format json or --format binary for lossless output"
            )
        }),
        OutputFormat::Json => {
            write_json(circuit, w, false).map_err(|e| format!("JSON output error: {e}"))?;
            w.write_all(b"\n")
                .map_err(|e| format!("could not write output: {e}"))
        }
        OutputFormat::JsonPretty => {
            write_json(circuit, w, true).map_err(|e| format!("JSON output error: {e}"))
        }
        OutputFormat::Binary => {
            write_binary(circuit, w).map_err(|e| format!("binary output error: {e}"))
        }
    }
}

fn qasm_preflight(circuit: &Circuit) -> Result<(), String> {
    qcc_parse::write_qasm(circuit, &mut std::io::sink()).map_err(|e| {
        format!(
            "QASM backend cannot represent this circuit: {e}; \
             use --format json or --format binary for lossless output"
        )
    })
}

/// Signed Q16.16 encoding used by the certificate policy table.
fn q16_16(x: f64) -> i32 {
    if x.is_nan() {
        return 0;
    }
    let scaled = (x * 65536.0).round();
    if scaled >= i32::MAX as f64 {
        i32::MAX
    } else if scaled <= i32::MIN as f64 {
        i32::MIN
    } else {
        scaled as i32
    }
}

/// Sidecar manifest describing the certificate decode points in `circuit`.
fn cert_manifest_json(circuit: &Circuit, points: &[usize]) -> String {
    let mut out = String::from("{\n  \"cert_schema\": 1,\n  \"decode_points\": [");
    for (i, &idx) in points.iter().enumerate() {
        let node = circuit.get(NodeId(idx as u32));
        let Some(policy) = node.cert_policy.and_then(|pi| circuit.cert_policy(pi)) else {
            continue;
        };
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "\n    {{\"node_index\": {idx}, \"qubits\": {:?}, \"block_id\": {}, \"decoder_id\": {}, \"escalate_to\": {}, \"model_id\": {}, \"deadline_cycles\": {}, \"gap_threshold_q16\": {}}}",
            node.qubits,
            policy.block_id,
            policy.decoder_id,
            policy.escalate_to,
            policy.model_id,
            policy.deadline_cycles,
            policy.gap_threshold_q16
        ));
    }
    if points.is_empty() {
        out.push_str("]\n}\n");
    } else {
        out.push_str("\n  ]\n}\n");
    }
    out
}

fn write_output(circuit: &Circuit, format: OutputFormat, path: Option<&str>) -> Result<(), String> {
    static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);
    match path {
        None | Some("-") => {
            // Preserve clean stdout on QASM backend errors (no partial output).
            if matches!(format, OutputFormat::Qasm) {
                qasm_preflight(circuit)?;
            }
            let stdout = std::io::stdout();
            let mut writer = BufWriter::with_capacity(64 * 1024, stdout.lock());
            write_circuit_to(circuit, format, &mut writer)?;
            writer
                .flush()
                .map_err(|e| format!("could not flush stdout: {e}"))
        }
        Some(path) => {
            let target = Path::new(path);
            let parent = target
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let file_name = target
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| format!("invalid output path `{path}`"))?;
            let tmp = parent.join(format!(
                ".{file_name}.qcc-tmp-{}-{}",
                std::process::id(),
                NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
            ));
            let result = (|| -> Result<(), String> {
                let file = File::create(&tmp)
                    .map_err(|e| format!("could not create `{}`: {e}", tmp.display()))?;
                let mut writer = BufWriter::with_capacity(64 * 1024, file);
                write_circuit_to(circuit, format, &mut writer)?;
                writer
                    .flush()
                    .map_err(|e| format!("could not write `{}`: {e}", tmp.display()))?;
                drop(writer);
                fs::rename(&tmp, target).map_err(|e| format!("could not replace `{path}`: {e}"))?;
                Ok(())
            })();
            if result.is_err() {
                let _ = fs::remove_file(&tmp);
            }
            result
        }
    }
}

fn compile_command(args: &[String]) -> Result<i32, String> {
    let parsed = parse_args(args)?;
    let input = parsed
        .input
        .as_deref()
        .ok_or("missing input path (use `-` for stdin)\n\nRun `qcc compile --help`.")?;
    let format = parsed
        .format
        .unwrap_or_else(|| infer_output_format(parsed.output.as_deref()));

    let mut circuit = read_input(input, parsed.input_format)?;
    circuit
        .validate()
        .map_err(|e| format!("input circuit is invalid: {e}"))?;
    let input_nodes = circuit.len();
    let input_qubits = circuit.num_qubits();
    if parsed.verbose {
        eprintln!("parsed: {input_nodes} nodes, {input_qubits} qubits");
    }

    if parsed.optimize {
        let before = circuit.len();
        let _stats = qcc_opt::peephole(&mut circuit);
        if parsed.verbose {
            eprintln!("peephole: {before} -> {} nodes", circuit.len());
        }
    }

    if let Some(target) = build_target(&parsed)? {
        let strategy = parse_layout(&parsed)?;
        let initial_layout = choose_layout(&circuit, &target.coupling, &strategy)
            .map_err(|e| format!("layout error: {e}"))?;
        let routed = route(&circuit, &target.coupling, &initial_layout)
            .map_err(|e| format!("routing error: {e}"))?;
        // The logical input circuit is no longer needed; release it before
        // restoring/lowering so large compilations do not hold three arenas.
        drop(circuit);
        let mut swaps = routed.swaps_inserted;
        let mut final_layout = routed.final_layout;
        let mut physical = routed.circuit;
        if !parsed.keep_final_layout && final_layout != initial_layout {
            let restored =
                restore_layout_owned(physical, &target.coupling, &final_layout, &initial_layout)
                    .map_err(|e| format!("layout restoration error: {e}"))?;
            swaps += restored.swaps_inserted;
            physical = restored.circuit;
            final_layout = restored.layout;
        }
        let lowered = lower_to_basis(&physical, target.basis);
        drop(physical);
        target
            .validate_circuit(&lowered)
            .map_err(|e| format!("target compliance error: {e}"))?;
        if parsed.verbose {
            eprintln!(
                "transpiled: initial_layout={:?} final_layout={:?} swaps={} nodes={}",
                initial_layout.logical_to_physical(),
                final_layout.logical_to_physical(),
                swaps,
                lowered.len()
            );
        }
        circuit = lowered;
    }

    if parsed.manifest.is_some() && !parsed.certify {
        return Err("`--manifest` requires `--certify`".to_string());
    }
    // Written only after the circuit output succeeds, so a failed compile
    // (for example QASM backend refusal) leaves no sidecar behind.
    let mut pending_manifest: Option<(Option<String>, String)> = None;
    if parsed.certify {
        let policy = qcc_core::CertPolicy {
            block_id: 0,
            decoder_id: parsed.decoder_id,
            escalate_to: parsed.escalate_to,
            model_id: parsed.model_id,
            deadline_cycles: parsed.decode_deadline,
            gap_threshold_q16: q16_16(parsed.gap_threshold),
        };
        let inserted = qcc_pass::insert_decode_points(&mut circuit, policy, true);
        if parsed.verbose {
            eprintln!("certify: inserted {} decode point(s)", inserted.len());
        }
        let manifest_path = parsed.manifest.clone().or_else(|| {
            parsed
                .output
                .as_deref()
                .filter(|p| *p != "-")
                .map(|p| format!("{p}.cert.json"))
        });
        let manifest = cert_manifest_json(&circuit, &inserted);
        pending_manifest = Some((manifest_path, manifest));
    }

    if parsed.schedule || parsed.verbose {
        let model = TimingModel::uniform(parsed.oneq, parsed.twoq, parsed.measure, parsed.reset)
            .with_decode_duration(parsed.decode_duration);
        let s = schedule(&circuit, &model).map_err(|e| format!("schedule error: {e}"))?;
        let critical = circuit
            .iter()
            .enumerate()
            .filter(|(idx, node)| {
                let timed = node.op.as_gate().is_some() || node.is_measure() || node.is_reset();
                timed && s.is_critical(NodeId(*idx as u32), 1e-9)
            })
            .count();
        if parsed.schedule || parsed.verbose {
            eprintln!(
                "schedule: makespan={} critical_ops={} nodes={}",
                s.makespan(),
                critical,
                s.len()
            );
        }
    }

    write_output(&circuit, format, parsed.output.as_deref())?;
    if let Some((path, manifest)) = pending_manifest {
        match path {
            Some(path) => fs::write(&path, manifest)
                .map_err(|e| format!("could not write manifest `{path}`: {e}"))?,
            None => eprintln!("certificate manifest: {}", manifest.trim_end()),
        }
    }
    Ok(0)
}
