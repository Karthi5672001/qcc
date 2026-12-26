use qcc_core::{CertPolicy, Circuit, Condition, GateKind};
use qcc_format::{FormatError, from_binary, from_json, to_binary, to_json, to_json_pretty};

fn sample_circuit() -> Circuit {
    let mut c = Circuit::new(4, 3);
    c.add_gate(GateKind::H, &[0], &[]);
    c.add_gate(GateKind::Rz, &[0], &[0.12345678901234567]);
    c.add_gate(GateKind::U3, &[1], &[1.0, -2.5, 1e-300]);
    c.add_gate(GateKind::Rx, &[2], &[-0.0]);
    c.add_gate(GateKind::Ry, &[3], &[1e300]);
    c.add_gate(GateKind::Cx, &[0, 3], &[]);
    c.add_gate(GateKind::Cz, &[2, 1], &[]);
    c.add_gate(GateKind::Swap, &[3, 2], &[]);
    c.add_gate(GateKind::Rzz, &[1, 3], &[-0.7]);
    c.add_barrier(&[0, 1, 2]);
    c.add_barrier(&[]);
    c.add_measure(0, 0);
    c.add_reset(1);
    c.add_if(Condition {
        offset: 0,
        width: 2,
        value: 2,
    });
    c.add_gate(GateKind::X, &[2], &[]);
    c.add_if(Condition {
        offset: 1,
        width: 1,
        value: 1,
    });
    c.add_measure(2, 2);
    c.add_end_if();
    c.add_end_if();
    // Condition covering a full 64-bit value.
    c.add_if(Condition {
        offset: 0,
        width: 3,
        value: 7,
    });
    c.add_end_if();
    c
}

#[test]
fn json_compact_and_pretty_round_trip() {
    let c = sample_circuit();
    let compact = to_json(&c).unwrap();
    assert!(!compact.contains('\n'));
    assert_eq!(from_json(&compact).unwrap(), c);
    let pretty = to_json_pretty(&c).unwrap();
    assert!(pretty.contains("\n  \"format\": \"qcc.circuit\""));
    assert_eq!(from_json(&pretty).unwrap(), c);
    assert_eq!(to_json(&from_json(&compact).unwrap()).unwrap(), compact);
    // Deterministic output.
    assert_eq!(to_json(&c).unwrap(), compact);
    assert_eq!(to_json_pretty(&c).unwrap(), pretty);
}

#[test]
fn floats_round_trip_with_exact_bits() {
    let values = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        std::f64::consts::PI,
        -std::f64::consts::E,
        0.1,
        1e-300,
        1e300,
        5e-324,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
    ];
    for &v in &values {
        let mut c = Circuit::new(1, 0);
        c.add_gate(GateKind::Rz, &[0], &[v]);
        let json = to_json(&c).unwrap();
        let decoded = from_json(&json).unwrap();
        let p = decoded.get(qcc_core::NodeId(0)).params[0];
        assert_eq!(p.to_bits(), v.to_bits(), "json mismatch for {v:?}");
        let bin = to_binary(&c).unwrap();
        let decoded = from_binary(&bin).unwrap();
        let p = decoded.get(qcc_core::NodeId(0)).params[0];
        assert_eq!(p.to_bits(), v.to_bits(), "binary mismatch for {v:?}");
    }
}

#[test]
fn binary_round_trip_and_exact_bytes() {
    let c = sample_circuit();
    let bytes = to_binary(&c).unwrap();
    assert_eq!(&bytes[..4], b"QCCB");
    assert_eq!(from_binary(&bytes).unwrap(), c);
    assert_eq!(to_binary(&c).unwrap(), bytes);
    // A non-finite gate parameter is representable in binary (raw bits).
    let mut weird = Circuit::new(1, 0);
    weird.add_gate(GateKind::Rz, &[0], &[f64::NAN]);
    let bytes = to_binary(&weird).unwrap();
    let decoded = from_binary(&bytes).unwrap();
    assert!(decoded.get(qcc_core::NodeId(0)).params[0].is_nan());
    assert!(matches!(
        to_json(&weird),
        Err(FormatError::NonFiniteNumber(_))
    ));
}

#[test]
fn binary_errors_are_reported() {
    let c = sample_circuit();
    let bytes = to_binary(&c).unwrap();
    // Truncate at every prefix: must be an error, never a panic.
    for cut in 0..bytes.len() {
        assert!(from_binary(&bytes[..cut]).is_err(), "prefix {cut}");
    }
    // Trailing byte.
    let mut extra = bytes.clone();
    extra.push(0);
    assert_eq!(from_binary(&extra), Err(FormatError::TrailingBytes));
    // Unknown node tag after header.
    let mut bad_tag = bytes[..21].to_vec();
    bad_tag[20] = 0x7f;
    assert_eq!(
        from_binary(&bad_tag),
        Err(FormatError::UnknownNodeTag(0x7f))
    );
}

#[test]
fn json_errors_are_reported() {
    assert!(matches!(from_json(""), Err(FormatError::Json(_))));
    assert!(matches!(from_json("{"), Err(FormatError::Json(_))));
    assert!(matches!(
        from_json(
            "{\"format\":\"qcc.circuit\",\"version\":1,\"num_qubits\":1,\"num_clbits\":0,\"nodes\":[]} x"
        ),
        Err(FormatError::Json(_))
    ));
    let wrong_format =
        "{\"format\":\"other\",\"version\":1,\"num_qubits\":1,\"num_clbits\":0,\"nodes\":[]}";
    assert!(matches!(
        from_json(wrong_format),
        Err(FormatError::Schema(_))
    ));
    let wrong_version =
        "{\"format\":\"qcc.circuit\",\"version\":2,\"num_qubits\":1,\"num_clbits\":0,\"nodes\":[]}";
    assert_eq!(
        from_json(wrong_version),
        Err(FormatError::UnsupportedVersion(2))
    );
    let unknown_gate = "{\"format\":\"qcc.circuit\",\"version\":1,\"num_qubits\":1,\"num_clbits\":0,\"nodes\":[{\"op\":\"gate\",\"kind\":\"nope\",\"qubits\":[0],\"params\":[]}]}";
    assert_eq!(
        from_json(unknown_gate),
        Err(FormatError::UnknownGateName("nope".to_string()))
    );
    let bad_qubit = "{\"format\":\"qcc.circuit\",\"version\":1,\"num_qubits\":1,\"num_clbits\":0,\"nodes\":[{\"op\":\"gate\",\"kind\":\"h\",\"qubits\":[1],\"params\":[]}]}";
    assert!(matches!(from_json(bad_qubit), Err(FormatError::Circuit(_))));
    let nonfinite = "{\"format\":\"qcc.circuit\",\"version\":1,\"num_qubits\":1,\"num_clbits\":0,\"nodes\":[{\"op\":\"gate\",\"kind\":\"rz\",\"qubits\":[0],\"params\":[1e999]}]}";
    assert!(matches!(
        from_json(nonfinite),
        Err(FormatError::NonFiniteNumber(_))
    ));
    let unbalanced = "{\"format\":\"qcc.circuit\",\"version\":1,\"num_qubits\":1,\"num_clbits\":1,\"nodes\":[{\"op\":\"if\",\"offset\":0,\"width\":1,\"value\":1}]}";
    assert!(matches!(
        from_json(unbalanced),
        Err(FormatError::Circuit(_))
    ));
}

#[test]
fn full_width_condition_value_round_trips() {
    let mut c = Circuit::new(1, 64);
    c.add_if(Condition {
        offset: 0,
        width: 64,
        value: u64::MAX,
    });
    c.add_end_if();
    let json = to_json(&c).unwrap();
    assert_eq!(from_json(&json).unwrap(), c);
    let binary = to_binary(&c).unwrap();
    assert_eq!(from_binary(&binary).unwrap(), c);
}

#[test]
fn streaming_writers_and_readers_match_buffered_apis() {
    use qcc_format::{from_binary_reader, from_json_reader, write_binary, write_json};
    use std::io::Cursor;
    let c = sample_circuit();
    for (pretty, buffered) in [
        (false, to_json(&c).unwrap()),
        (true, to_json_pretty(&c).unwrap()),
    ] {
        let mut out = Vec::new();
        write_json(&c, &mut out, pretty).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), buffered);
        let decoded = from_json_reader(Cursor::new(buffered.as_bytes())).unwrap();
        assert_eq!(decoded, c);
    }
    let expected = to_binary(&c).unwrap();
    let mut out = Vec::new();
    write_binary(&c, &mut out).unwrap();
    assert_eq!(out, expected);
    let decoded = from_binary_reader(Cursor::new(out.as_slice())).unwrap();
    assert_eq!(decoded, c);

    // Streaming decoder errors.
    assert!(matches!(
        from_json_reader(Cursor::new(b"{\"format\":\"qcc.circuit\",\"version\":1,\"num_qubits\":1,\"num_clbits\":0,\"nodes\":[{\"op\":\"endif\"}")),
        Err(FormatError::Json(_))
    ));
    assert!(matches!(
        from_json_reader(Cursor::new(b"{\"format\":\"qcc.circuit\",\"version\":1,\"num_qubits\":1,\"num_clbits\":0,\"nodes\":[]} x")),
        Err(FormatError::Json(_))
    ));
}

#[test]
fn decode_nodes_round_trip_through_json_and_binary() {
    let mut c = Circuit::new(3, 1);
    let policy = CertPolicy {
        block_id: 0,
        decoder_id: 1,
        escalate_to: 2,
        model_id: 777,
        deadline_cycles: 250,
        gap_threshold_q16: -65536,
    };
    let idx = c.add_cert_policy(policy);
    c.add_gate(GateKind::H, &[0], &[]);
    c.add_decode(idx, &[0, 1, 2]);

    assert_eq!(from_json(&to_json(&c).unwrap()).unwrap(), c);
    assert_eq!(from_json(&to_json_pretty(&c).unwrap()).unwrap(), c);
    assert_eq!(
        qcc_format::from_json_reader(std::io::Cursor::new(to_json(&c).unwrap().into_bytes()))
            .unwrap(),
        c
    );
    assert_eq!(from_binary(&to_binary(&c).unwrap()).unwrap(), c);
}
