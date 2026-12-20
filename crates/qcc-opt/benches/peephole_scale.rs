//! Peephole optimizer scale bench.
//!
//! Run with: `cargo bench -p qcc-opt --bench peephole_scale`
//! With the parallel feature: `cargo bench -p qcc-opt --bench peephole_scale --features parallel`

use qcc_core::{Circuit, GateKind};
use qcc_opt::peephole;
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
    for &n in &[1_000_000usize, 5_000_000, 10_000_000] {
        let mut c = build(n);
        let before = c.len();
        let t0 = Instant::now();
        let stats = peephole(&mut c);
        let dt = t0.elapsed().as_secs_f64();
        let rounds = stats.len() / 2;
        println!(
            "gates={n:>9}  time={dt:>6.3}s  nodes {before:>9} -> {:>9}  rounds={rounds}  ir={:.1} MiB  valid={}",
            c.len(),
            c.memory_bytes() as f64 / (1024.0 * 1024.0),
            c.validate().is_ok()
        );
    }
}
