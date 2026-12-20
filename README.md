# qcc — a self-built quantum compiler

Rust workspace for a quantum compiler designed for large circuits (target: 10M gates, ~2 GB peak RAM, a few minutes on a laptop).

## Status: M0–M10 complete; M11+ (qLDPC, architectures) in progress

- `qcc-core` — compact arena IR (`Circuit`) with gates, measurement, reset, barrier, and classically guarded regions (`IF ... END_IF` + condition table, conditions on clbit ranges, little-endian); universal gate set + documented matrix conventions; validation; deterministic random circuit generation.
- `qcc-sim` — dense statevector simulator (universal, with measurement/reset, classical-bit tracking, and `if` execution) and Aaronson–Gottesman stabilizer simulator (Clifford + measurement/reset + classical state); both skip guarded regions without consuming randomness.
- `qcc-verify` — full-unitary equivalence up to global phase (small circuits) and stabilizer-vs-statevector state checking.
- `qcc-parse` — streaming hand-written lexer; recursive-descent QASM 2 parser that lowers statements straight into `Circuit`; built-in `qelib1.inc` gate table with verified decompositions (`u1/u2/p/cy/ch/crz/ccx`); user-defined `gate` declarations (parameterised, nested, broadcast, barrier in bodies; recursion rejected, depth and expansion size capped); `opaque` declarations (accepted, calls rejected); `if (creg == N) op;` classical control; QASM 2 printer; round-trip, oracle, and fuzz-smoke tests.
- `qcc-pass` — `prepare → plan → commit` pass trait, `Arc` analysis cache with invalidation, sparse deterministic `RewritePlan` (rebuild apply), per-wire adjacency index `WireIndex` (disjoint-gate commutation, fences at barriers/measure/reset and guarded regions), gate-depth metric, and an order-preserving parallel map (rayon behind the `parallel` feature: parallel planning is byte-identical to serial).
- `qcc-opt` — peephole pipeline: `Fuse1q` (maximal single-qubit chains → one `U3` or nothing, ZYZ extraction) and `CancelPairs` (adjacent self-inverse `cx`/`cz`/`swap`), iterated to fixpoint; guarded regions are never touched; oracle-verified and idempotent.
- `qcc-synth` — self-built dense linear algebra (cyclic real-symmetric Jacobi, Hermitian eigendecomposition via a real embedding, one-sided Jacobi SVD, cosine-sine decomposition, unitary diagonalisation); single-qubit ZYZ/`U3` extraction; KAK two-qubit synthesis with the optimal 0–3 CX count; Quantum Shannon Decomposition for arbitrary `n`-qubit unitaries (CSD + multiplexor demultiplexing + Gray-code multiplexed rotations, with KAK as the two-qubit base case); native-basis lowering to `{U3 | Rz+Ry | Rz+Rx} × {Cx | Cz}` preserving measurements, resets, barriers, and `IF ... END_IF` regions; all oracle-verified.
- `qcc-target` — M4 target layer: generic undirected coupling graph (`CouplingMap`: custom edges plus line, ring, grid, star, complete presets); injective `Layout` with trivial, deterministic greedy interaction-based, or fixed initial placement; deterministic shortest-path routing that inserts physical SWAPs on coupling edges and preserves measurements, resets, barriers, and classically guarded regions (conditional SWAPs are undone inside each guard so the post-region layout is branch-independent); `Target` (coupling graph + native basis) with compliance checking; `transpile` = layout → route → native-basis lowering, plus dynamic/unitary oracle tests. M11+ adds module partitioning for distributed execution: `ModuleMap` (contiguous, explicit boundaries, or coupling-graph components) and `partition` (per-module circuits, cross-module gates reported in order instead of duplicated, barriers split per module, classical ops routed to their qubit's module; guarded regions rejected explicitly).
- `qcc-sched` — M5 timing-aware scheduler: configurable `TimingModel` (per-gate-kind, measurement, reset, and zero-duration virtual gates); deterministic linear-time ASAP + ALAP list scheduling with makespan and per-node slack/criticality; enforces per-qubit order, two-qubit occupancy, measurement/reset durations, classical clbit write/read ordering, nested `if ... endif` condition dependencies, and zero-duration barrier synchronization on covered qubits.
- `qcc-format` — M6 lossless serialization for every IR node, including measurements, resets, barriers, and nested `if ... endif` conditions: canonical JSON schema (`qcc.circuit` v1, compact and pretty; exact shortest-roundtrip floats; rejects non-finite numbers) and compact little-endian binary (`QCCB` v1, raw `f64` bits so every value including NaN/-0.0 is preserved); strict decoding validates through the arena builder and `Circuit::validate`. M7 adds streaming I/O (`write_json`, `write_binary`, `from_json_reader`, `from_binary_reader`) so 10M-node circuits can be written and read without materializing a second full copy in memory.
- `qcc-cli` (`qcc` binary) — M6 self-built CLI with `compile`, `targets`, `--help`, and `--version`: auto-detects QASM 2 / JSON / binary input (file or stdin), optionally runs peephole optimization, transpiles for line/ring/grid/star/complete/custom targets with selectable native bases and layouts, restores the initial physical layout by default (`--keep-final-layout` to skip), optionally reports ASAP/ALAP schedule makespan and critical-op count, and emits QASM 2, JSON (compact/pretty), or binary. QASM 2 backend reports a clear error for guarded regions it cannot express and points to the lossless formats. M7 streams input/output with bounded buffers, writes file outputs via atomic temp-file rename, drops superseded circuit arenas between routing/restoration/lowering, and restores layouts in place via `restore_layout_owned`.
- `qcc-qec` — M8 logical QEC layer: packed `PauliString` algebra with exact phases; `StabilizerCode` definitions with full validation (commuting independent Hermitian generators, canonical logical operators, CSS detection) and exact brute-force distance search, with built-ins `repetition[d]`, Steane `[[7,1,3]]`, Shor `[[9,1,3]]`, and `[[4,2,2]]` plus arbitrary CSS construction; a first-class `LogicalCircuit` arena IR (prep/reset in Z and X bases, logical Clifford gates, Z/X/Y and multi-qubit Pauli product measurements, barriers, nested `if ... endif`) with validation; deterministic `QecLayout` physical allocation (data + one ancilla per stabilizer + measurement ancilla per block); `lower` to a physical `Circuit` (CSS encoders with RREF pivot corrections, transversal gates, ancilla-based logical Pauli measurement, conditional reset feedback), verified end-to-end against a dense logical simulator and the statevector simulator; M9 adds `T`/`Tdg` via magic-state injection (physical `|T>` ancilla, logical CNOT over the X support, X-basis measurement with logical-Z correction) and gate teleportation (logical CNOT, logical-Z measurement, logical-S correction), plus a stochastic fault-injection layer (`NoiseModel`: 1q/2q depolarizing, bit/phase flips, measurement flips, reset errors; deterministic `sample_faults` and in-line `run_noisy` statevector simulation that respects guards).
- `qcc-decode` — M10 decoder interface and reference decoder: the `Decoder` trait (syndrome → Pauli correction), `syndrome_of` (anticommutation syndrome of a Pauli error against a code), `detection_events` (round-to-round syndrome changes), and `LookupDecoder` (exact minimum-weight table built by enumerating Pauli errors up to a given weight; deterministic tie-breaking; zero syndrome decodes to identity). Memory-experiment tests encode `|0_L>`, inject noise with the M9 fault layer, read out all data qubits, decode, and score logical failures: noiseless runs never fail, every single-qubit error is corrected, and logical failure rates stay suppressed below the physical rate. M11+ adds graph-based sparse decoding for CSS codes: `DecoderGraph` over one error type (checks + boundary), `GreedyMatchingDecoder` (deterministic Dijkstra nearest-defect matching whose correction has the requested syndrome by construction), and `syndrome_for`; verified on repetition and the [[18,2,3]] toric code, rejecting hyperedge codes such as Steane with a clear error; integer edge costs (`from_css_weighted`) let a hardware error model bias which syndrome-equivalent path matching chooses.
- `qcc_certificate` (`qcc-certificate`) — certificate-carrying decoder records: a 48-byte little-endian hot record (level, status, flags, latency, cost interval, class margin, confidence, model/decoder ids, syndrome/correction CRCs, parent) with structural invariants and CRC-32 integrity checks; exact logical-class probabilities for small codes by full Pauli enumeration under an i.i.d. Pauli channel; `CertifiedDecoder` attaches an exact level-2 certificate (ML class, margin, residual flag) to any decoder's correction without changing it, and flags corrections whose class is not the ML class.

Nothing here is a wrapper around an existing quantum SDK: the IR, simulators, equivalence checks, lexer, parser, printer, lossless serializers, CLI argument parser, and synthesis linear algebra are implemented in this workspace.

Known QASM 2 printer limitation: an `if` region can be printed only when its condition covers the whole classical register `c` and it guards exactly one native gate, measure, or reset (QASM 2 cannot express anything else); otherwise `write_qasm` returns an `InvalidData` error.

Design decisions and their forward obligations are recorded in [`docs/decisions.md`](docs/decisions.md).

## Design budgets (acceptance criteria)

| Property | Budget | Where enforced |
|----------|--------|----------------|
| IR memory | ≤ 64 B/gate (measured: ~25 B/gate for a mixed 1q/2q workload) | `qcc-core` test `memory_budget_under_64_bytes_per_gate`, `ir_scale` bench |
| `Node` size | 12 bytes | `qcc-core` test `node_is_twelve_bytes` |
| IR thread safety | `Circuit: Send + Sync`, no interior mutability | `qcc-core` test `circuit_is_send_sync` |
| Pass determinism | parallel output byte-identical to serial | `qcc-opt` `tests/parallel.rs` (`--features parallel`) |
| Peephole, 10M gates | < 1 s single-threaded | `peephole_scale` bench |
| QASM parse | 10M gates in < 5 s, < 1 GB peak | `parse_scale` bench, `tests/parser.rs` |
| Scheduling, 10M nodes | < 1 s (ASAP + ALAP) | `schedule_scale` bench |
| Lossless JSON/binary round-trip | exact for all IR nodes and f64 bits | `qcc-format` tests |
| End-to-end scale | 10M gates, < 2 GB RSS, < 5 min | M7 CLI measurements below (`/usr/bin/time -l`) |

## Measurements (release build, Apple Silicon)

M0:

| Workload | Result |
|----------|--------|
| IR build, 1M mixed gates | 0.010 s, 25.0 B/gate |
| IR build, 10M mixed gates | 0.094 s, 238.4 MiB (25.0 B/gate) |
| IR validate, 10M gates | 0.024 s |
| Statevector, 16 qubits × 2000 gates | 0.173 s |
| Stabilizer, 256 qubits × 20k gates | 0.051 s |

M1:

| Workload | Result |
|----------|--------|
| Lexer, 10M gates (160 MiB source, 100M tokens) | 1.31 s, 77 Mtok/s |
| Parse 1M gates | 0.33 s, 23.8 MiB IR |
| Parse 5M gates | 1.64 s, 119.2 MiB IR |
| Parse 10M gates (`parse_file`, streaming) | 3.34 s, 238.4 MiB IR (25.0 B/gate), peak RSS ≈ 131 MiB (macOS may compress zero-heavy pages) |

M2:

| Workload | Result |
|----------|--------|
| Peephole, 10M gates (synthetic, highly cancellable) | 0.39 s serial (0.36 s with `--features parallel`), 10M → 2 nodes, 2 rounds |

M3 (release build, Apple Silicon):

| Workload | Result |
|----------|--------|
| Random 2q unitary, KAK synthesis | 0.004 ms, 10 ops, 3 CX (optimal) |
| Random 3q unitary, QSD + KAK base | 0.034 ms, 70 ops, 30 CX |
| Random 4q unitary, QSD + KAK base | 0.24 ms, 346 ops, 162 CX |
| Random 5q unitary, QSD + KAK base | 1.66 ms, 1522 ops, 738 CX |
| Random 2q–4q synthesis accuracy | max error ~1e-15 to 1e-12 (oracle-checked) |

M4 (release build, Apple Silicon, random circuits on `{Rz,Ry,Cx}` targets, greedy layout):

| Workload | Result |
|----------|--------|
| Transpile 10k gates, 16q line | 2.2 ms, 16 248 SWAPs, 69 545 output gates |
| Transpile 10k gates, 4×4 grid | 1.5 ms, 5 671 SWAPs, 37 814 output gates |
| Transpile 10k gates, 64q line | 19.8 ms, 72 681 SWAPs, 238 844 output gates |

M5 (release build, Apple Silicon, synthetic mixed 16q circuit, ASAP + ALAP):

| Workload | Result |
|----------|--------|
| Schedule 1M nodes | 0.009 s |
| Schedule 5M nodes | 0.050 s |
| Schedule 10M nodes | 0.097 s |

M7 (release build, Apple Silicon, 10M-node synthetic QASM, `/usr/bin/time -l` peak RSS):

| Workload | Result |
|----------|--------|
| QASM → optimize → schedule → binary | 4.53 s, 808 MiB RSS |
| QASM → 4×4 grid target (`rz-ry-cx`) → binary | 4.53 s, 921 MiB RSS |
| QASM → 16q line target (`u3-cx`) → streaming JSON (691 MiB) | 6.62 s, 861 MiB RSS (was ~3.8 GB peak before streaming) |
| 691 MiB JSON → streaming decode → binary | 4.83 s, 358 MiB RSS |
| 248 MiB binary → streaming decode → binary | 0.55 s, 358 MiB RSS |
| `format_scale` bench: 10M nodes | binary encode 0.05 s, decode 0.28 s; JSON encode 1.38 s (5M JSON decode 1.30 s) |

## Matrix conventions

- Qubit `q` is bit `q` of the basis-state index (little-endian in the simulator).
- Two-qubit gate matrices index rows/columns as `2 * bit_a + bit_b`, where `a` is the first operand.
- `cx(a, b)` has control `a`, target `b`.
- `u3(theta, phi, lambda)` follows the Qiskit convention.

## Commands

```sh
cargo test --workspace                 # correctness oracles
cargo test --workspace --all-features  # + parallel planning determinism tests
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo bench -p qcc-core --bench ir_scale    # IR build/validate/bytes at 1M, 10M gates
cargo bench -p qcc-sim --bench sim_scale    # statevector + stabilizer timings
cargo bench -p qcc-parse --bench lexer_scale   # lexer throughput
cargo bench -p qcc-parse --bench parse_scale   # QASM file → Circuit at 1M, 5M, 10M gates
cargo bench -p qcc-opt --bench peephole_scale  # peephole optimizer at 1M, 5M, 10M gates
cargo bench -p qcc-sched --bench schedule_scale  # ASAP + ALAP scheduling at 1M, 5M, 10M nodes
cargo bench -p qcc-format --bench format_scale  # streaming JSON/binary encode + decode at 1M, 5M, 10M

# CLI (binary target name: qcc)
cargo run -p qcc-cli --bin qcc -- --help
cargo run -p qcc-cli --bin qcc -- compile input.qasm --target line --qubits 5 -o out.json
cargo run -p qcc-cli --bin qcc -- compile out.json --format binary -o out.qcc
cargo run -p qcc-cli --bin qcc -- compile out.qcc --format qasm
```

## Roadmap (high level)

M0 oracle + IR ✓ → M1 QASM frontend ✓ → M1.5 user gates, `opaque`, `if` ✓ → M2 pass engine + peephole ✓ → M3 synthesis (1q/ZYZ, KAK 2q, QSD n-qubit, native lowering) ✓ → M4 targets + mapping/routing ✓ → M5 scheduling (ASAP/ALAP timing, barriers, guards) ✓ → M6 CLI/backends + lossless JSON/binary ✓ → M7 scale hardening (streaming I/O, atomic output, in-place layout restore, 10M-node end-to-end budget met) ✓ → M8 logical QEC IR (first-class logical ops, stabilizer codes, lowering) ✓ → M9 magic states + fault injection ✓ → M10 decoder interface ✓ → M11+ qLDPC ✓ (hypergraph product codes, sparse graph decoding) + distributed partitioning ✓ , neutral-atom movement, distributed.
