//! End-to-end QASM parse bench: write a synthetic file, parse it streaming
//! with `parse_file`, and report time, IR size, and bytes per gate.
//!
//! Run with: `cargo bench -p qcc-parse --bench parse_scale`

use qcc_parse::parse_file;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

fn write_synthetic(path: &Path, n_gates: usize) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    let mut w = BufWriter::new(file);
    writeln!(w, "OPENQASM 2.0;")?;
    writeln!(w, "include \"qelib1.inc\";")?;
    writeln!(w, "qreg q[16];")?;
    writeln!(w, "creg c[16];")?;
    for i in 0..n_gates {
        match i % 4 {
            0 => writeln!(w, "h q[{}];", i % 16)?,
            1 => writeln!(w, "cx q[{}], q[{}];", i % 15, (i % 15) + 1)?,
            2 => writeln!(w, "u3(0.1, -0.2, 0.3) q[{}];", i % 16)?,
            _ => writeln!(w, "rz(2.5e-3) q[{}];", i % 16)?,
        }
    }
    w.flush()
}

fn main() {
    for &n in &[1_000_000usize, 5_000_000, 10_000_000] {
        let path = std::env::temp_dir().join(format!("qcc_parse_scale_{n}.qasm"));
        write_synthetic(&path, n).expect("write synthetic qasm");
        let file_mb = std::fs::metadata(&path).unwrap().len() as f64 / (1024.0 * 1024.0);

        let t0 = Instant::now();
        let c = parse_file(&path).expect("parse synthetic qasm");
        let dt = t0.elapsed().as_secs_f64();

        let ir_mb = c.memory_bytes() as f64 / (1024.0 * 1024.0);
        let bytes_per_gate = c.memory_bytes() as f64 / c.len() as f64;
        println!(
            "gates={n:>9}  file={file_mb:>7.1} MiB  parse={dt:>6.3}s  nodes={:>9}  ir={ir_mb:>7.1} MiB  {bytes_per_gate:.1} B/gate",
            c.len()
        );
        drop(c);
        let _ = std::fs::remove_file(&path);
    }
}
