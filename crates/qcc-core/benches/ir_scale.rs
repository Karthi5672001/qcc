//! IR scale bench: construction, validation, and bytes-per-gate at 1M and 10M gates.
//!
//! Run with: `cargo bench -p qcc-core --bench ir_scale`

use qcc_core::{Circuit, GateKind};
use std::hint::black_box;
use std::time::Instant;

fn build(n: usize) -> Circuit {
    let mut c = Circuit::new(8, 0);
    for i in 0..n {
        match i % 4 {
            0 => {
                c.add_gate(GateKind::Cx, &[0, 1], &[]);
            }
            1 => {
                c.add_gate(GateKind::H, &[2], &[]);
            }
            2 => {
                c.add_gate(GateKind::Rz, &[3], &[0.25]);
            }
            _ => {
                c.add_gate(GateKind::U3, &[(i % 8) as u32], &[0.1, 0.2, 0.3]);
            }
        }
    }
    c
}

fn main() {
    for &n in &[1_000_000usize, 10_000_000usize] {
        let t0 = Instant::now();
        let c = build(n);
        let build_time = t0.elapsed();

        let t1 = Instant::now();
        c.validate().expect("valid IR");
        let validate_time = t1.elapsed();

        let bytes = c.memory_bytes();
        let per_gate = bytes as f64 / c.len() as f64;
        println!(
            "n={:>10}  build={:>7.3}s  validate={:>7.3}s  bytes={:>6.1} MiB  bytes/gate={:.1}",
            n,
            build_time.as_secs_f64(),
            validate_time.as_secs_f64(),
            bytes as f64 / (1024.0 * 1024.0),
            per_gate
        );
        black_box(c);
    }
}
