# qcc — a self-built quantum compiler

Rust workspace for a quantum compiler designed for large circuits (target: 10M gates, ~2 GB peak RAM, a few minutes on a laptop).

## Status: M0 (foundations)

M0 delivers the correctness oracle and the IR shape that later milestones depend on:

- `qcc-core` — compact arena IR (`Circuit`), universal gate set + documented matrix conventions, validation, deterministic random circuit generation.
- `qcc-sim` — dense statevector simulator (universal, with measurement/reset) and Aaronson–Gottesman stabilizer simulator (Clifford + measurement/reset).
- `qcc-verify` — full-unitary equivalence up to global phase (small circuits) and stabilizer-vs-statevector state checking.

Nothing here is a wrapper around an existing quantum SDK: the IR, simulators, and equivalence checks are implemented in this workspace.

## Design budgets (acceptance criteria)

| Property | Budget | Where enforced |
|----------|--------|----------------|
| IR memory | ≤ 64 B/gate (measured: ~25 B/gate for a mixed 1q/2q workload) | `qcc-core` test `memory_budget_under_64_bytes_per_gate`, `ir_scale` bench |
| `Node` size | 12 bytes | `qcc-core` test `node_is_twelve_bytes` |
| IR thread safety | `Circuit: Send + Sync`, no interior mutability | `qcc-core` test `circuit_is_send_sync` |
| Pass determinism | parallel output byte-identical to serial | M2 (pass engine) |
| End-to-end scale | 10M gates, < 2 GB RSS, < 5 min | M6–M7 |

## M0 measurements (release build, Apple Silicon)

| Workload | Result |
|----------|--------|
| IR build, 1M mixed gates | 0.010 s, 25.0 B/gate |
| IR build, 10M mixed gates | 0.094 s, 238.4 MiB (25.0 B/gate) |
| IR validate, 10M gates | 0.024 s |
| Statevector, 16 qubits × 2000 gates | 0.173 s |
| Stabilizer, 256 qubits × 20k gates | 0.051 s |

## Matrix conventions

- Qubit `q` is bit `q` of the basis-state index (little-endian in the simulator).
- Two-qubit gate matrices index rows/columns as `2 * bit_a + bit_b`, where `a` is the first operand.
- `cx(a, b)` has control `a`, target `b`.
- `u3(theta, phi, lambda)` follows the Qiskit convention.

## Commands

```sh
cargo test --workspace                 # correctness oracles
cargo clippy --workspace --all-targets -- -D warnings
cargo bench -p qcc-core --bench ir_scale    # IR build/validate/bytes at 1M, 10M gates
cargo bench -p qcc-sim --bench sim_scale    # statevector + stabilizer timings
```

## Roadmap (high level)

M0 oracle + IR → M1 QASM frontend → M2 pass engine (plan/commit, deterministic parallel merge) → M3 synthesis → M4 targets + mapping/routing → M5 scheduling → M6 CLI/backends → M7 scale hardening → M8 logical QEC IR → M9 magic states + fault injection → M10 decoder interface → M11+ qLDPC, neutral-atom movement, distributed.
