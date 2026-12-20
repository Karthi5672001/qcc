//! Lexer throughput bench.
//!
//! Run with: `cargo bench -p qcc-parse --bench lexer_scale`

use qcc_parse::{Lexer, TokenKind};
use std::hint::black_box;
use std::time::Instant;

fn synthetic_qasm(n_gates: usize) -> Vec<u8> {
    let mut s = String::with_capacity(n_gates * 28 + 128);
    s.push_str("OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[16];\ncreg c[16];\n");
    for i in 0..n_gates {
        match i % 4 {
            0 => s.push_str(&format!("h q[{}];\n", i % 16)),
            1 => s.push_str(&format!("cx q[{}], q[{}];\n", i % 15, (i % 15) + 1)),
            2 => s.push_str(&format!("u3(0.1, -0.2, 0.3) q[{}];\n", i % 16)),
            _ => s.push_str(&format!("rz(2.5e-3) q[{}];\n", i % 16)),
        }
    }
    s.into_bytes()
}

fn main() {
    for &n in &[1_000_000usize, 10_000_000usize] {
        let src = synthetic_qasm(n);
        let mb = src.len() as f64 / (1024.0 * 1024.0);
        let t0 = Instant::now();
        let mut lx = Lexer::new(&src[..]);
        let mut tokens = 0usize;
        loop {
            let tok = lx.next_token().expect("valid input");
            tokens += 1;
            if tok.kind == TokenKind::Eof {
                break;
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "gates={n:>9}  bytes={:>7.1} MiB  tokens={tokens:>10}  time={dt:>6.3}s  {:.0} MB/s  {:.1} Mtok/s",
            mb,
            mb / dt,
            tokens as f64 / dt / 1e6
        );
        black_box(tokens);
    }
}
