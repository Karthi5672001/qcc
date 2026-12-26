use qcc_core::GateKind;
use qcc_format::{from_binary, from_json, to_json};
use qcc_parse::parse_str;
use qcc_synth::NativeBasis;
use qcc_target::{CouplingMap, Target};
use qcc_verify::check_unitary_equiv;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempFile {
    path: PathBuf,
}

impl TempFile {
    fn str(&self) -> &str {
        self.path.to_str().expect("utf-8 temp path")
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn temp_path(name: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "qcc-cli-test-{}-{}-{}",
        std::process::id(),
        id,
        name
    ))
}

fn temp_file(name: &str, bytes: &[u8]) -> TempFile {
    let path = temp_path(name);
    fs::write(&path, bytes).expect("write temp file");
    TempFile { path }
}

fn qcc(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_qcc"))
        .args(args)
        .output()
        .expect("run qcc")
}

fn qcc_stdin(args: &[&str], stdin: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_qcc"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn qcc");
    child
        .stdin
        .as_mut()
        .expect("stdin pipe")
        .write_all(stdin)
        .expect("write stdin");
    child.wait_with_output().expect("wait qcc")
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

const BELL_QASM: &str = "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg q[2];
creg c[1];
h q[0];
cx q[0], q[1];
measure q[0] -> c[0];
";

#[test]
fn help_version_and_targets() {
    let out = qcc(&["--help"]);
    assert!(out.status.success());
    let text = stdout_str(&out);
    assert!(text.contains("qcc compile"));
    let lower = text.to_lowercase();
    assert!(lower.contains("json"));
    assert!(lower.contains("binary"));

    let out = qcc(&["compile", "--help"]);
    assert!(out.status.success());
    let text = stdout_str(&out);
    assert!(text.contains("--target"));
    assert!(text.contains("--initial-layout"));

    let out = qcc(&["--version"]);
    assert!(out.status.success());
    assert!(stdout_str(&out).contains("qcc 0.1.0"));

    let out = qcc(&["targets"]);
    assert!(out.status.success());
    let text = stdout_str(&out);
    for word in [
        "line", "ring", "grid", "custom", "u3-cx", "rz-ry-cx", "binary",
    ] {
        assert!(text.contains(word), "targets output missing {word}: {text}");
    }

    let out = qcc(&["bogus"]);
    assert!(!out.status.success());
    assert!(stderr_str(&out).contains("unknown command"));
}

#[test]
fn compile_qasm_from_file_and_stdin() {
    let src = BELL_QASM;
    let original = parse_str(src).unwrap();
    let input = temp_file("bell.qasm", src.as_bytes());
    let out = qcc(&["compile", input.str()]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let printed = stdout_str(&out);
    assert_eq!(parse_str(&printed).unwrap(), original);

    let out = qcc_stdin(&["compile", "-"], src.as_bytes());
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    assert_eq!(stdout_str(&out), printed, "file and stdin outputs differ");
}

#[test]
fn optimize_runs_peephole() {
    let src = "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg q[2];
h q[0];
h q[0];
rz(0.4) q[1];
";
    let input = temp_file("opt.qasm", src.as_bytes());
    let out = qcc(&["compile", input.str(), "--optimize", "-v"]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let printed = stdout_str(&out);
    let circuit = parse_str(&printed).unwrap();
    // h q0; h q0 cancels and Rz stays on q1.
    assert_eq!(circuit.len(), 1);
    assert_eq!(
        circuit.get(qcc_core::NodeId(0)).op.as_gate(),
        Some(GateKind::Rz)
    );
    assert!(stderr_str(&out).contains("peephole:"));
}

#[test]
fn dynamic_circuit_round_trips_json_and_binary_losslessly() {
    let src = "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg q[2];
creg c[2];
h q[0];
if (c == 1) x q[1];
measure q[0] -> c[0];
reset q[1];
barrier q[0], q[1];
rz(0.25) q[1];
";
    let original = parse_str(src).unwrap();
    let input = temp_file("dynamic.qasm", src.as_bytes());
    let json1 = temp_path("dynamic1.json");
    let binary = temp_path("dynamic.qcc");
    let json2 = temp_path("dynamic2.json");

    let out = qcc(&[
        "compile",
        input.str(),
        "--format",
        "json",
        "-o",
        json1.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let text1 = fs::read_to_string(&json1).unwrap();
    assert_eq!(from_json(&text1).unwrap(), original);
    assert!(text1.contains("\"format\":\"qcc.circuit\""));

    // Auto-detect JSON input, emit binary.
    let out = qcc(&[
        "compile",
        json1.to_str().unwrap(),
        "--format",
        "binary",
        "-o",
        binary.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let bytes = fs::read(&binary).unwrap();
    assert_eq!(&bytes[..4], b"QCCB");
    assert_eq!(from_binary(&bytes).unwrap(), original);

    // Auto-detect binary input, emit compact JSON.
    let out = qcc(&[
        "compile",
        binary.to_str().unwrap(),
        "--format",
        "json",
        "-o",
        json2.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let text2 = fs::read_to_string(&json2).unwrap();
    assert_eq!(text1, text2);
    assert_eq!(
        to_json(&from_binary(&bytes).unwrap()).unwrap() + "\n",
        text1
    );

    let _ = fs::remove_file(json1);
    let _ = fs::remove_file(binary);
    let _ = fs::remove_file(json2);
}

#[test]
fn qasm_backend_refuses_unprintable_guarded_region() {
    let json = r#"{"format":"qcc.circuit","version":1,"num_qubits":1,"num_clbits":1,"nodes":[{"op":"if","offset":0,"width":1,"value":1},{"op":"gate","kind":"x","qubits":[0],"params":[]},{"op":"gate","kind":"x","qubits":[0],"params":[]},{"op":"endif"}]}"#;
    let input = temp_file("guarded.json", json.as_bytes());
    let out_qasm = temp_path("guarded.qasm");
    let out = qcc(&[
        "compile",
        input.str(),
        "--format",
        "qasm",
        "-o",
        out_qasm.to_str().unwrap(),
    ]);
    assert!(!out.status.success());
    let err = stderr_str(&out);
    assert!(err.contains("QASM backend"), "stderr: {err}");
    assert!(
        err.contains("json"),
        "stderr should mention lossless fallback: {err}"
    );
    assert!(!out_qasm.exists(), "failed encode must not create output");

    let out = qcc(&["compile", input.str(), "--format", "binary"]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    assert_eq!(&out.stdout[..4], b"QCCB");
    let decoded = from_binary(&out.stdout).unwrap();
    assert_eq!(decoded.len(), 4);
    assert_eq!(from_json(json).unwrap(), decoded);
}

#[test]
fn transpiles_for_line_and_grid_targets() {
    let src = "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg q[3];
h q[0];
cx q[0], q[2];
rz(0.5) q[1];
cx q[2], q[0];
";
    let original = parse_str(src).unwrap();
    let input = temp_file("target.qasm", src.as_bytes());

    let out = qcc(&[
        "compile",
        input.str(),
        "--target",
        "line",
        "--qubits",
        "3",
        "--basis",
        "rz-ry-cx",
        "--format",
        "json",
    ]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let routed = from_json(&stdout_str(&out)).unwrap();
    routed.validate().unwrap();
    let target = Target::line(3, NativeBasis::rz_ry_cx());
    target.validate_circuit(&routed).unwrap();
    assert!(
        routed.len() > original.len(),
        "routing should insert SWAP gates"
    );
    let report = check_unitary_equiv(&original, &routed, 1e-9).unwrap();
    assert!(report.equivalent, "max error {:e}", report.max_error);

    let out = qcc(&[
        "compile",
        input.str(),
        "--target",
        "grid",
        "--rows",
        "1",
        "--cols",
        "3",
        "--basis",
        "rz-rx-cz",
        "--layout",
        "trivial",
        "--format",
        "qasm",
    ]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let routed = parse_str(&stdout_str(&out)).unwrap();
    let target = Target::new(CouplingMap::grid(1, 3), NativeBasis::rz_rx_cz());
    target.validate_circuit(&routed).unwrap();
    let report = check_unitary_equiv(&original, &routed, 1e-9).unwrap();
    assert!(report.equivalent, "max error {:e}", report.max_error);

    let out = qcc(&[
        "compile",
        input.str(),
        "--target",
        "custom",
        "--edges",
        "0-1,1-2",
        "--basis",
        "u3-cx",
        "--layout",
        "trivial",
        "--format",
        "json",
    ]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let routed = from_json(&stdout_str(&out)).unwrap();
    let coupling = CouplingMap::from_edges(3, &[(0, 1), (1, 2)]).unwrap();
    let target = Target::new(coupling, NativeBasis::u3_cx());
    target.validate_circuit(&routed).unwrap();
    assert!(
        check_unitary_equiv(&original, &routed, 1e-9)
            .unwrap()
            .equivalent
    );
}

#[test]
fn schedule_report_option() {
    let src = "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg q[2];
h q[0];
cx q[0], q[1];
";
    let input = temp_file("sched.qasm", src.as_bytes());
    let outfile = temp_path("sched.json");
    let out = qcc(&[
        "compile",
        input.str(),
        "--schedule",
        "--oneq",
        "0.5",
        "--twoq",
        "2.0",
        "--format",
        "json",
        "-o",
        outfile.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let err = stderr_str(&out);
    assert!(err.contains("schedule: makespan=2.5"), "stderr: {err}");
    assert!(err.contains("critical_ops=2"), "stderr: {err}");
    assert!(from_json(&fs::read_to_string(&outfile).unwrap()).is_ok());
    let _ = fs::remove_file(outfile);

    let out = qcc(&["compile", input.str(), "--schedule", "--oneq", "-1"]);
    assert!(!out.status.success());
    assert!(stderr_str(&out).contains("schedule error"));
}

#[test]
fn output_extension_inference_and_auto_detection() {
    let src = BELL_QASM;
    let original = parse_str(src).unwrap();
    let input = temp_file("infer.qasm", src.as_bytes());
    let json_path = temp_path("inferred.json");
    let bin_path = temp_path("inferred.qcc");

    let out = qcc(&["compile", input.str(), "-o", json_path.to_str().unwrap()]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let pretty = fs::read_to_string(&json_path).unwrap();
    assert!(pretty.starts_with("{\n  \"format\": \"qcc.circuit\""));
    assert_eq!(from_json(&pretty).unwrap(), original);

    let out = qcc(&[
        "compile",
        json_path.to_str().unwrap(),
        "-o",
        bin_path.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let bytes = fs::read(&bin_path).unwrap();
    assert_eq!(&bytes[..4], b"QCCB");
    assert_eq!(from_binary(&bytes).unwrap(), original);

    // Auto-detect binary input and emit QASM to stdout.
    let out = qcc(&["compile", bin_path.to_str().unwrap()]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    assert_eq!(parse_str(&stdout_str(&out)).unwrap(), original);

    // Binary to stdout.
    let out = qcc(&[
        "compile",
        input.str(),
        "--input-format",
        "qasm",
        "--format",
        "binary",
    ]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    assert_eq!(from_binary(&out.stdout).unwrap(), original);

    let _ = fs::remove_file(json_path);
    let _ = fs::remove_file(bin_path);
}

#[test]
fn error_paths_report_actionable_messages() {
    let out = qcc(&["compile", "/definitely/not/a/file.qasm"]);
    assert!(!out.status.success());
    assert!(stderr_str(&out).contains("could not open"));

    let bad = temp_file("bad.qasm", b"OPENQASM 2.0;\nthis is not qasm");
    let out = qcc(&["compile", bad.str()]);
    assert!(!out.status.success());
    assert!(
        stderr_str(&out).contains("parse error"),
        "stderr: {}",
        stderr_str(&out)
    );

    let good = temp_file("good.qasm", BELL_QASM.as_bytes());
    let out = qcc(&["compile", good.str(), "--target", "line"]);
    assert!(!out.status.success());
    assert!(stderr_str(&out).contains("--qubits"));

    let out = qcc(&["compile", good.str(), "--not-a-flag"]);
    assert!(!out.status.success());
    assert!(stderr_str(&out).contains("unknown option"));

    let out = qcc(&["compile", good.str(), "--format", "yaml"]);
    assert!(!out.status.success());
    assert!(stderr_str(&out).contains("unknown output format"));
}

#[test]
fn failed_output_never_clobbers_existing_file_or_partially_writes_stdout() {
    let json = r#"{"format":"qcc.circuit","version":1,"num_qubits":1,"num_clbits":1,"nodes":[{"op":"if","offset":0,"width":1,"value":1},{"op":"gate","kind":"x","qubits":[0],"params":[]},{"op":"gate","kind":"x","qubits":[0],"params":[]},{"op":"endif"}]}"#;
    let input = temp_file("atomic-input.json", json.as_bytes());
    let out_path = temp_path("atomic-out.qasm");
    fs::write(&out_path, b"keep-me").unwrap();

    let out = qcc(&[
        "compile",
        input.str(),
        "--format",
        "qasm",
        "-o",
        out_path.to_str().unwrap(),
    ]);
    assert!(!out.status.success());
    assert_eq!(fs::read(&out_path).unwrap(), b"keep-me");
    let _ = fs::remove_file(&out_path);

    let out = qcc(&["compile", input.str(), "--format", "qasm"]);
    assert!(!out.status.success());
    assert!(
        out.stdout.is_empty(),
        "failed QASM encode must not emit partial stdout"
    );
}

#[test]
fn certify_inserts_decode_point_and_writes_manifest() {
    let input = temp_file("bell-cert.qasm", BELL_QASM.as_bytes());
    let manifest = temp_path("bell-cert.manifest.json");
    let out = qcc(&[
        "compile",
        input.str(),
        "--certify",
        "--format",
        "json",
        "--manifest",
        manifest.to_str().unwrap(),
        "--decode-deadline",
        "300",
        "--gap-threshold",
        "0.5",
    ]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let circuit = from_json(&stdout_str(&out)).unwrap();
    let decodes: Vec<_> = circuit.iter().filter(|n| n.is_decode()).collect();
    assert_eq!(decodes.len(), 1);
    assert_eq!(decodes[0].qubits, &[0, 1]);
    let policy = circuit
        .cert_policy(decodes[0].cert_policy.unwrap())
        .copied()
        .unwrap();
    assert_eq!(policy.deadline_cycles, 300);
    assert_eq!(policy.gap_threshold_q16, 32768);
    assert_eq!(policy.decoder_id, 1);
    assert_eq!(policy.escalate_to, 2);

    let text = fs::read_to_string(&manifest).unwrap();
    assert!(text.contains("\"cert_schema\": 1"), "{text}");
    assert!(text.contains("\"deadline_cycles\": 300"), "{text}");
    assert!(text.contains("\"node_index\": 3"), "{text}");

    // The manifest is consumed by the certificate crate's parser and agrees
    // with the policy embedded in the compiled circuit's decode node.
    let parsed = qcc_certificate::parse_manifest(&text).expect("manifest parses");
    assert_eq!(parsed.cert_schema, 1);
    assert_eq!(parsed.decode_points.len(), 1);
    let point = &parsed.decode_points[0];
    assert_eq!(point.node_index, 3);
    assert_eq!(point.qubits, vec![0, 1]);
    assert_eq!(point.policy, policy);
    let node = circuit.get(qcc_core::NodeId(point.node_index as u32));
    assert!(node.is_decode());
    assert_eq!(
        circuit.cert_policy(node.cert_policy.unwrap()),
        Some(&point.policy)
    );
    let _ = fs::remove_file(&manifest);
}

#[test]
fn certify_survives_target_transpilation() {
    let src = "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg q[3];
creg c[3];
h q[0];
cx q[0], q[2];
barrier q[0], q[1], q[2];
measure q -> c;
";
    let input = temp_file("cert-route.qasm", src.as_bytes());
    let binary = temp_path("cert-route.qcc");
    let manifest = temp_path("cert-route.manifest.json");
    let out = qcc(&[
        "compile",
        input.str(),
        "--target",
        "line",
        "--qubits",
        "3",
        "--certify",
        "--format",
        "binary",
        "-o",
        binary.to_str().unwrap(),
        "--manifest",
        manifest.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let circuit = from_binary(&fs::read(&binary).unwrap()).unwrap();
    let decodes: Vec<_> = circuit.iter().filter(|n| n.is_decode()).collect();
    assert_eq!(
        decodes.len(),
        2,
        "one point after the barrier, one at the end"
    );
    assert_eq!(decodes[0].qubits.len(), 3);
    assert!(decodes[0].qubits.iter().all(|&q| q < 3));
    let policy = circuit
        .cert_policy(decodes[0].cert_policy.unwrap())
        .copied()
        .unwrap();
    assert_eq!(policy.block_id, 0);

    // The manifest's node indices refer to the final (routed, lowered)
    // circuit and every entry matches the corresponding decode node.
    let parsed = qcc_certificate::parse_manifest(&fs::read_to_string(&manifest).unwrap()).unwrap();
    assert_eq!(parsed.decode_points.len(), 2);
    for point in &parsed.decode_points {
        let node = circuit.get(qcc_core::NodeId(point.node_index as u32));
        assert!(node.is_decode());
        assert_eq!(node.qubits, point.qubits.as_slice());
        assert_eq!(
            circuit.cert_policy(node.cert_policy.unwrap()),
            Some(&point.policy)
        );
    }
    let _ = fs::remove_file(&binary);
    let _ = fs::remove_file(&manifest);
}

#[test]
fn certify_refuses_qasm_output() {
    let input = temp_file("bell-cert-qasm.qasm", BELL_QASM.as_bytes());
    let out = qcc(&["compile", input.str(), "--certify"]);
    assert!(!out.status.success(), "QASM cannot express decode nodes");
    let err = stderr_str(&out);
    assert!(err.contains("decode"), "stderr: {err}");
}
