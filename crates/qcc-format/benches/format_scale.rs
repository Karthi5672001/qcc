//! Lossless format scale bench: streaming encode/decode for JSON and binary.
//!
//! Run with: `cargo bench -p qcc-format --bench format_scale`

use qcc_core::{Circuit, GateKind};
use qcc_format::{from_binary_reader, from_json_reader, write_binary, write_json};
use std::io::sink;
use std::time::Instant;

fn build(n: usize) -> Circuit {
    let mut c = Circuit::new(16, 0);
    for i in 0..n {
        match i % 4 {
            0 => {
                c.add_gate(GateKind::H, &[(i % 16) as u32], &[]);
            }
            1 => {
                c.add_gate(GateKind::Cx, &[(i % 15) as u32, ((i % 15) + 1) as u32], &[]);
            }
            2 => {
                c.add_gate(GateKind::U3, &[(i % 16) as u32], &[0.1, -0.2, 0.3]);
            }
            _ => {
                c.add_gate(GateKind::Rz, &[(i % 16) as u32], &[2.5e-3]);
            }
        }
    }
    c
}

fn main() {
    for &n in &[1_000_000usize, 5_000_000, 10_000_000] {
        let circuit = build(n);

        let t0 = Instant::now();
        write_binary(&circuit, &mut sink()).expect("binary encode");
        let bin_sink = t0.elapsed().as_secs_f64();

        let t0 = Instant::now();
        let mut bytes = Vec::new();
        write_binary(&circuit, &mut bytes).expect("binary encode to vec");
        let bin_vec = t0.elapsed().as_secs_f64();
        let bin_mb = bytes.len() as f64 / (1024.0 * 1024.0);

        let t0 = Instant::now();
        let decoded = from_binary_reader(bytes.as_slice()).expect("binary decode");
        let bin_dec = t0.elapsed().as_secs_f64();
        assert_eq!(decoded.len(), n);
        drop(bytes);
        drop(decoded);

        let t0 = Instant::now();
        write_json(&circuit, &mut sink(), false).expect("json encode");
        let json_sink = t0.elapsed().as_secs_f64();

        if n <= 5_000_000 {
            let t0 = Instant::now();
            let mut json = Vec::new();
            write_json(&circuit, &mut json, false).expect("json encode to vec");
            let json_vec = t0.elapsed().as_secs_f64();
            let json_mb = json.len() as f64 / (1024.0 * 1024.0);
            let t0 = Instant::now();
            let decoded = from_json_reader(json.as_slice()).expect("json decode");
            let json_dec = t0.elapsed().as_secs_f64();
            assert_eq!(decoded.len(), n);
            println!(
                "nodes={n:>9}  bin_sink={bin_sink:>5.2}s  bin_vec={bin_vec:>5.2}s ({bin_mb:.0} MiB)  bin_dec={bin_dec:>5.2}s  json_sink={json_sink:>5.2}s  json_vec={json_vec:>5.2}s ({json_mb:.0} MiB)  json_dec={json_dec:>5.2}s"
            );
        } else {
            println!(
                "nodes={n:>9}  bin_sink={bin_sink:>5.2}s  bin_vec={bin_vec:>5.2}s ({bin_mb:.0} MiB)  bin_dec={bin_dec:>5.2}s  json_sink={json_sink:>5.2}s"
            );
        }
    }
}
