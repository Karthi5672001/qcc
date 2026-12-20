//! Scheduling scale bench: ASAP + ALAP schedule on synthetic mixed circuits.
//!
//! Run with: `cargo bench -p qcc-sched --bench schedule_scale`

use qcc_core::{Circuit, GateKind};
use qcc_sched::{TimingModel, schedule};
use std::time::Instant;

fn build(n: usize) -> Circuit {
    let mut c = Circuit::new(16, 0);
    for i in 0..n {
        match i % 8 {
            0 => {
                c.add_gate(GateKind::Cx, &[0, 1], &[]);
            }
            1 => {
                c.add_gate(GateKind::H, &[2], &[]);
            }
            2 => {
                c.add_gate(GateKind::Rz, &[3], &[0.25]);
            }
            3 => {
                c.add_gate(GateKind::U3, &[((i / 8) % 16) as u32], &[0.1, 0.2, 0.3]);
            }
            4 => {
                c.add_gate(GateKind::Cx, &[4, 5], &[]);
            }
            5 => {
                c.add_gate(GateKind::Rz, &[6], &[0.1]);
            }
            6 => {
                c.add_gate(GateKind::Cz, &[7, 8], &[]);
            }
            _ => {
                c.add_gate(GateKind::Ry, &[9], &[0.4]);
            }
        }
    }
    c
}

fn main() {
    let model = TimingModel::uniform(1.0, 2.0, 3.0, 2.0).with_gate_duration(GateKind::Rz, 0.0);
    for &n in &[1_000_000usize, 5_000_000, 10_000_000] {
        let c = build(n);
        let t0 = Instant::now();
        let s = schedule(&c, &model).expect("schedule");
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "nodes={n:>9}  time={dt:>6.3}s  makespan={:.1}  valid_nodes={}",
            s.makespan(),
            s.len()
        );
    }
}
