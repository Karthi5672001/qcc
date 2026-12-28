# qcc Architecture and Developer Guide

*Generated 2026-12-20 from `README.md`, crate-level doc comments, and `docs/decisions.md`. Code-level details (exact signatures, private fields) must be checked against the source; this document describes roles, data flow, and contracts.*

qcc is a Rust workspace for a self-built quantum compiler aimed at large circuits: a target of 10M gates, a few GB of peak memory, and minutes rather than hours on a laptop. It is QEC-aware: codes, decoders, and reliability certificates are compiler concepts, not a separate runtime bolted on afterwards.

Priority order for design decisions (`docs/decisions.md`):

1. Correctness and QEC.
2. Compilation speed at large scale.
3. Support for multiple architectures.

---

## 1. Workspace map

| Crate | Binary/package | Role |
|---|---|---|
| `qcc-core` | `qcc-core` | Compact arena IR (`Circuit`), gate set and matrix conventions, validation, deterministic random circuits |
| `qcc-parse` | `qcc-parse` | Streaming lexer, recursive-descent QASM 2 frontend, printer |
| `qcc-format` | `qcc-format` | Lossless JSON (`qcc.circuit` v1) and binary (`QCCB` v1) serialization, streaming I/O |
| `qcc-pass` | `qcc-pass` | Pass trait, analysis cache, rewrite plans, wire index, parallel planning |
| `qcc-opt` | `qcc-opt` | Peephole optimisation (`Fuse1q`, `CancelPairs`) |
| `qcc-synth` | `qcc-synth` | Dense linear algebra, 1q ZYZ, KAK 2q, Quantum Shannon decomposition, native lowering |
| `qcc-target` | `qcc-target` | Coupling maps, layout, routing, target compliance, module partitioning |
| `qcc-sched` | `qcc-sched` | Timing-aware ASAP/ALAP scheduling |
| `qcc-sim` | `qcc-sim` | Statevector and stabilizer simulators as correctness oracles |
| `qcc-verify` | `qcc-verify` | Unitary equivalence and stabilizer-vs-statevector checks |
| `qcc-qec` | `qcc-qec` | Pauli algebra, stabilizer codes, logical IR, physical lowering, magic states, fault injection |
| `qcc-decode` | `qcc-decode` | Decoder trait, syndrome and detection-event helpers, lookup and graph-matching reference decoders |
| `qcc_certificate` | `qcc-certificate` | 48-byte certificate record, exact class certification, statistical harness, record fault sweep |
| `qcc-cli` | `qcc` | Command-line frontend and backends |

The workspace has no external quantum SDK dependency. The IR, simulators, equivalence checks, lexer, parser, printer, serializers, CLI argument parser, and synthesis linear algebra are implemented in-tree.

---

## 2. Compilation pipeline

The CLI pipeline (`qcc compile`) is:

```
input (QASM 2 | JSON | binary), file or stdin
        |
        v
 qcc-parse / qcc-format          -> qcc_core::Circuit
        |
        v
 qcc-opt::peephole (optional)    -> optimised Circuit
        |
        v
 qcc-target::transpile          -> layout -> routing -> native-basis lowering
        |
        v
 restore initial layout (default; --keep-final-layout to skip)
        |
        v
 qcc-sched (optional)           -> ASAP + ALAP makespan, critical ops
        |
        v
 output: QASM 2 | JSON (compact/pretty) | binary
```

The QEC path adds two layers below the circuit level:

```
 qcc-qec::LogicalCircuit (logical ops, nested if regions)
        |
        v
 qcc-qec::lower  -> physical Circuit (encoders, transversal gates,
        |           ancilla measurement, magic-state injection)
        v
 qcc-qec::NoiseModel::sample_faults -> fault stream
        |
        v
 qcc-decode::Decoder -> correction
        |
        v
 qcc_certificate::CertifiedDecoder -> (correction, certificate)
```

The CLI auto-detects input format, streams large inputs and outputs, writes files atomically via temp-file rename, and restores layouts in place to bound memory.

---

## 3. The core IR (`qcc-core`)

- Arena-based `Circuit`; `Node` is 12 bytes; the memory budget is ≤64 B/gate (measured ~25 B/gate for mixed 1q/2q workloads).
- Gate set with documented matrix conventions: qubit `q` is bit `q` of the basis index (little-endian in the simulator); two-qubit matrices index rows as `2*bit_a + bit_b`; `cx(a,b)` has control `a`.
- Classical control is `IF ... END_IF` bracket markers plus a condition side table (`Condition { offset, width, value }`), not per-node condition fields. Regions nest. See decision D1.
- Classical register values are little-endian (`c[0]` = least significant bit). See D2.
- `Circuit: Send + Sync`, no interior mutability.

---

## 4. Pass infrastructure (`qcc-pass`, `qcc-opt`)

- `Pass` trait: `prepare` → `plan` → `commit`.
- `Analysis` trait with an `AnalysisCache` (invalidation on mutation).
- `RewritePlan`: sparse, deterministic rewrite description with a rebuild-based `apply`.
- `WireIndex`: per-wire adjacency used to decide when gates commute; fences at barriers, measurements, resets, and guarded regions.
- Parallel planning (rayon, `parallel` feature) is byte-identical to serial (tested).
- Peephole pipeline: `Fuse1q` (maximal single-qubit chains into one `U3`, ZYZ extraction) and `CancelPairs` (adjacent self-inverse `cx`/`cz`/`swap`), iterated to a fixpoint. Guarded regions are never modified.

To add a pass: implement `Pass`, use analyses where available, emit a `RewritePlan`, and add an oracle test against `qcc-verify` plus a determinism test.

---

## 5. Front end and formats (`qcc-parse`, `qcc-format`)

- Streaming lexer; recursive-descent QASM 2 parser lowering directly into `Circuit`.
- User-defined `gate` declarations are macros, inlined at call sites (depth cap 32, expansion cap 1,000,000 nodes; recursion impossible by construction). See D4.
- `opaque` declarations parse; calls are rejected. See D5.
- `if (creg == N) op;` classical control; values that do not fit the register are rejected (D3).
- QASM 2 printer is strict: it prints an `if` region only when QASM 2 can express it exactly, otherwise returns `InvalidData` (D6). Lesson: do not stretch QASM 2; use the lossless formats.
- JSON: canonical `qcc.circuit` v1 schema, exact shortest-roundtrip floats, rejects non-finite numbers.
- Binary: little-endian `QCCB` v1, raw `f64` bits preserving NaN and -0.0.
- Streaming readers/writers avoid a second full copy of 10M-node circuits.

---

## 6. Synthesis and targeting (`qcc-synth`, `qcc-target`)

- Self-built dense linear algebra: Jacobi eigensolvers, one-sided Jacobi SVD, cosine-sine decomposition, unitary diagonalisation.
- 1q: ZYZ/`U3` extraction. 2q: KAK with optimal 0-3 CX. n-qubit: Quantum Shannon decomposition with KAK base case.
- Public entry points accept simulator/little-endian matrices; internals use kron ordering; the boundary bit-reverses once (D7).
- `CouplingMap`: undirected graph with line, ring, grid, star, complete presets.
- `Layout`: trivial, deterministic greedy interaction-based, or fixed.
- Routing: deterministic BFS shortest path, inserting SWAPs on coupling edges; inside guarded regions SWAPs are conditional and undone so the post-region layout is branch-independent (D8).
- `Target` = coupling graph + native basis; `transpile` = layout → route → native lowering; compliance checking afterwards.
- Module partitioning (`ModuleMap`, `partition`) for distributed execution: contiguous, explicit boundaries, or coupling-graph components; cross-module gates reported in order rather than duplicated; guarded regions rejected explicitly.

---

## 7. Scheduling (`qcc-sched`)

- `TimingModel` per gate kind, with measurement, reset, and zero-duration virtual gates.
- Deterministic linear-time ASAP and ALAP list scheduling.
- Respects per-qubit order, two-qubit occupancy, measurement/reset durations, classical clbit write/read ordering, nested `if` condition dependencies, and zero-duration barrier synchronisation.
- Outputs makespan, per-node slack and criticality.

---

## 8. The QEC layer (`qcc-qec`)

- `PauliString`: packed Pauli algebra with exact multiplication phases.
- `StabilizerCode`: validated commuting independent generators, canonical logical operators, CSS detection, exact brute-force distance search; built-ins `repetition[d]`, Steane `[[7,1,3]]`, Shor `[[9,1,3]]`, `[[4,2,2]]`, and arbitrary CSS.
- `LogicalCircuit`: first-class logical IR (Z/X prep and reset, logical Clifford gates, Pauli product measurements, barriers, nested `if` regions) with validation.
- `QecLayout`: deterministic physical allocation (data + one ancilla per stabilizer + measurement ancilla per block).
- `lower`: encoders with RREF pivot corrections, transversal gates, ancilla-based logical Pauli measurement, conditional reset feedback; verified against a dense logical simulator and the statevector simulator.
- Magic states: `T`/`Tdg` by injection and gate teleportation.
- `NoiseModel`: 1q/2q depolarising, bit/phase flips, measurement flips, reset errors; deterministic `sample_faults` and in-line noisy simulation that respects guards.
- Noisy stabilizer simulation: `run_noisy_stabilizer`, `run_noisy_stabilizer_segment_with` mirror the statevector noisy runners on `StabilizerState` (same fault sampling and RNG consumption; identical outcomes and faults on Clifford circuits), enabling circuit-level memory experiments beyond statevector width.

---

## 9. Decoding (`qcc-decode`)

- `Decoder` trait: syndrome → Pauli correction.
- `syndrome_of`: anticommutation syndrome of an error against a code.
- `detection_events`: round-to-round syndrome changes.
- `LookupDecoder`: exact minimum-weight table for small codes, deterministic tie-breaking, zero syndrome → identity.
- `DecoderGraph` over one error type (checks + boundary); `GreedyMatchingDecoder` (deterministic Dijkstra nearest-defect matching) whose correction has the requested syndrome by construction; `syndrome_for`.
- `from_css_weighted`: integer edge costs from a hardware error model; `dual_lower_bound` returns the exact minimum-weight T-join cost (subset DP) for at most `EXACT_DUAL_DEFECT_LIMIT` (16) defects and the feasible nearest-defect matching dual above that, never above the true minimum.
- Hyperedge codes (e.g. Steane) are rejected by the graph decoder with a clear error.
- `SpacetimeDecoder`: repeated-round detector-graph decoder. Detector slices `0..=rounds` (noisy rounds plus final perfect syndrome); spacelike edges are data errors and timelike edges are measurement errors; exact minimum-weight matching over the defect set (DP up to 16 defects, greedy fallback), optional per-edge costs, returns data correction, measurement flips and weight. Used by `tests/measurement_errors.rs` with ancilla pre-measurement flips, compared against a naive per-round spatial controller.
- `SpacetimeDecoder::decode_classified`: class-aware degenerate mode. A per-source Dijkstra over `(vertex, logical class)` states finds the minimum cost and number of shortest paths per class between each pair of defects and the boundary; the defect-matching DP keeps per-class minimum weight and matching multiplicity. The chosen class minimizes weight, then breaks ties by multiplicity and class id. Exact for at most 12 defects and 6 logical qubits on graphlike CSS codes; not a partition-function ML decoder. On the 4x4 toric code Monte Carlo test it reduced logical failures from 20 to 15 per 1000 trials by breaking 33 equal-weight ties (21 corrections changed, 5 >12-defect fallbacks).
- `CssSpacetimeDecoder`: combined X/Z spacetime decoder for graphlike CSS codes with both check types. Runs one spacetime decoder per error type on the same full-syndrome slices and combines corrections into one Pauli string (`Y` where both apply). The sectors are independent (standard CSS decomposition, ignores Y correlations). Tested on Shor `[[9,1,3]]`: depolarizing data noise plus measurement flips p=0.02, 1000 trials -> uncorrected 291 vs CSS spacetime 46 failures; toric code-capacity p=0.03 -> L=3/5/7 = 15/2/0 failures per 1000 trials.
- `SpacetimeDecoder::dual_lower_bound`: measurement-error-aware level-1 bound on total correction weight (data + measurement edges). Exact minimum-weight spacetime T-join by subset DP for at most 16 defects; feasible nearest-defect spacetime dual above (handles no-boundary toric codes). `decode_dual_certified` in `qcc-certificate` turns this into a `LEVEL_DUAL` record.
- `SpacetimeDecoder::exact_class_weights`: exact repeated-round logical-class distribution for small instances (<= `MAX_EXACT_SPACETIME_EDGES = 20` edge variables and <= 6 logical qubits), enumerating all `2^E` data/measurement edge configurations in Gray-code order. Returns `SpacetimeClassDistribution { class_weights, best_class, second_class, margin, total, edges }`. Reference oracle for level-3 calibration; verified against direct enumeration on repetition(3), one round.

---

## 10. Certificates (`qcc_certificate`)

- 48-byte hot record, explicit little-endian, field offsets asserted in tests, never `transmute`.
- Levels 0-4 (residual, dual, class, reliability, fault); statuses; 11 defined flags.
- `validate(deadline)` enforces invariants; `check_integrity` checks CRCs; Q16.16 and Q0.16 helpers.
- `exact_class_weights` enumerates all \(4^n\) Pauli errors for \(n\le9\) and returns exact class probabilities, best/second class, margin, and total syndrome probability.
- `CertifiedDecoder` attaches a level-2 exact certificate to any decoder's correction without changing it.
- `spacetime::SpacetimeCertifiedDecoder`: wraps `decode_classified` and attaches a level-2 record in matching-weight units (`primal_cost = dual_bound` = chosen-class minimum weight, `class_margin` = second weight minus best weight; `OPTIMAL` on a strict minimum-weight class, `AMBIGUOUS` + `CLASS_AMBIGUOUS` on a weight tie decided by multiplicity or class id, `UNVERIFIED` on residual mismatch). `flatten_detector_slices` defines the row-major syndrome CRC input.
- `spacetime::SpacetimeCertifiedDecoder::decode_dual_certified`: level-1 record for the plain minimum-weight spacetime decoder (`primal_cost` = data + measurement edge weight, `dual_bound` exact for <=16 defects else nearest-defect spacetime dual, `OPTIMAL`/`BOUNDED`/`UNVERIFIED`).
- `spacetime::CssSpacetimeCertifiedDecoder`: two-sector CSS certificate returning `CssCertifiedDecision { correction, x_certificate, z_certificate }`; both level-2 records share `syndrome_crc` over the flattened slices and each binds its own sector's data correction; `is_optimal()` / `is_ambiguous()` combine both sectors.
- `spacetime::spacetime_interval_record` and `spacetime_statistical_record`: level-3 repeated-round reliability records built from Hoeffding class intervals (sampled from the exact repeated-round distribution in the convenience function) plus `IntervalSideTable` keyed by `parent_id`; `BOUNDED`/`AMBIGUOUS`/`UNVERIFIED` mirror the code-capacity level-3 record, with `syndrome_crc` over flattened slices and `correction_crc` over the total data correction.
- `dual::DualCertifiedDecoder`: level-1 record from a feasible matching-relaxation dual. Cost interval is in correction-weight units: `primal_cost` = returned correction weight, `dual_bound` = lower bound on any consistent correction, `gap = primal - dual`; `OPTIMAL` when the gap is zero and residual is valid, otherwise `BOUNDED`.
- Harness: Hoeffding interval certificates, coverage experiment, record fault sweep, `IntervalCertificate::margin_lower_bound` / `best_class`, and `interval_certificate_record` which builds a validated, CRC-bound level-3 record (confidence, ESS, conservative log-margin lower bound, BOUNDED / AMBIGUOUS).
- `fault`: level-4 32-byte `FaultEvent` record (event id, round, fault class, location, detection, impact, latency delta, gap before/after, syndrome CRC), little-endian round trip with enum validation, `fault_events_from_record_sweep` (maps record bit flips to detected/silent and logical/no-impact events), `FaultSummary`, `wilson_interval`.
- `IntervalSideTable` (level-3 side table): explicit little-endian format keyed by `Certificate::parent_id` (header `QILT` + version 1 + reserved + parent_id + count; 16-byte entries class/lower Q16.16/upper Q16.16/reserved). `from_intervals` clamps and rounds, `to_le_bytes`/`from_le_bytes` validate magic, version, reserved fields, length, duplicate classes, range and ordering; `interval_certificate_record_with_table` returns the validated record and table with the same `parent_id`.
- `campaign`: `run_fault_campaign(code, config, rng)` is a seeded decoder-state fault-injection campaign over rounds: memory (decision-register logical-class flip: silent logical), message (corrupted correction on the link: detected by residual check), stale data (previous certificate: detected by syndrome integrity), control (dropped commit: detected by residual), timeout (service spike simulated through `simulate_queue_jobs`: missed deadline detected), and interface (full 48-byte record sweep per round). Detection and impact come from the pipeline checks; seed 2026 on repetition(5)/24 rounds gives 1272 events, 579 detected, 693 silent, 381 silent-logical (24 memory + 357 interface), fault-free queue stable.
- `budget`: `compose_failure_budget(logical_risk, Option<&FaultSummary>, &QueueReport)` returns a `FailureBudget` with clamped logical risk, the Wilson 95% upper bound on silent logical faults, the queue timeout fraction, and their clamped sum as a conservative union bound; `meets_target(t)`.
- `queue`: deterministic FIFO decode queue (`simulate_queue`, `simulate_queue_jobs`): arrival interval, parallel servers, deadline; reports makespan, max backlog, mean/max/p99 wait and latency, deadline misses, stability; per-job outcomes (arrival, wait, latency, missed deadline).
- `manifest`: parser for the `qcc compile --certify` sidecar.
- Measured latency: `benches/decode_queue.rs` times real decodes (plain and certified spacetime on repetition(5)/toric(4x4) slices), converts to cycles at an assumed 1 GHz reference clock, and feeds `simulate_queue`; `tests/measured_latency.rs` exercises the same path in CI with structural assertions. Release measurements on the development host: repetition(5) plain 2 defects ~0.83-0.99 us, certified 2 defects ~1.9-2.2 us, certified 6 defects ~14-17 us, toric(4x4) tie ~25-30 us. At a 1 us round the class-aware decoder is unstable in the queue; these are host wall-clock numbers, not hardware cycles.
- Not implemented: level-3 records from decoder-estimated weights (only sampled class intervals), scalable repeated-round level-3 sampling beyond the tiny exact edge-enumeration oracle, a single combined two-sector record format (X and Z certificates are a pair of 48-byte records), production hardware streaming, FPGA, multi-parameter reliability intervals, and a joint-probability (non-union-bound) budget model.
- The certificate never changes the correction; version bumps on schema change; seeded determinism.

### Certificate-aware compilation (`decode` nodes)

The IR carries a `DECODE` opcode (`OpCode::DECODE`, 0x0105) plus a side table of
`CertPolicy` records (block, decoder id, escalation id, model id, deadline,
gap threshold). A decode node is a classical fence covering the qubits of one
logical block:

- `qcc-core`: `Circuit::add_cert_policy`, `Circuit::add_decode`; nodes stay 12 bytes.
- `qcc-format`: JSON `{"op":"decode", ...}` with inline policy fields; binary
  `QCCB` v2 (tag `0x07` plus a policy table after the header). Writers emit v1
  when the table is empty, so plain circuits are byte-identical.
- `qcc-pass`: `DecodePlan` analysis, `decode_points`, `insert_decode_points`;
  `WireIndex` treats decode nodes as fences; `RewritePlan::apply` preserves them.
- `qcc-target` / `qcc-synth`: routing remaps decode qubits to current physical
  qubits; basis lowering copies decode nodes and the policy table; partitioning
  requires a decode point to lie in one module.
- `qcc-sched`: `TimingModel::decode_duration` (default 0) makes a decode point a
  timed barrier, so a schedule makespan includes decoder latency.
- `qcc-sim` / `qcc-qec`: `run_statevector_segment_with`,
  `run_stabilizer_segment_with` and `run_noisy_segment_with` take a
  `DecodeHandler`; at each decode node it receives a `DecodeEvent` (node,
  policy, qubits, outcomes since the previous decode point, clbits) and
  returns correction gates that are applied fault-free.
- `qcc` CLI: `--certify` inserts decode points after every barrier and at the
  end; `--manifest <PATH>` (or `<output>.cert.json`) writes a small JSON
  manifest; `--decode-deadline`, `--decoder-id`, `--escalate-to`, `--model-id`,
  `--gap-threshold`, `--decode-duration` configure the policy. QASM 2 output
  refuses decode nodes; use JSON or binary.
- Controller tests: `tests/controller.rs` (host loop, segmented encode/readout, commit/escalate/abort), `tests/program_controller.rs` (single-shot `decode`-node handler), `tests/repeated_round.rs` (per-round decode points, latency feedback, timeout/escalation), `tests/measurement_errors.rs` (measurement errors, spacetime detection-event decoding vs naive spatial vs class-aware certified), `tests/spacetime_certificate.rs` (optimal/ambiguous spacetime certificates, toric degeneracy, model ids), `tests/circuit_noise.rs` (real `NoiseModel` circuit-level repetition(3/5/7) scaling with certificates), `tests/measured_latency.rs` (measured decode service times into the queue), `tests/interval_side_table.rs` (level-3 side-table layout/validation), `tests/fault_campaign.rs` (seeded decoder-state campaign), `tests/failure_budget.rs` (composed union-bound budget), `tests/spacetime_measurement_certificates.rs` (spacetime level-1 dual, two-sector CSS certificate, level-3 repeated-round statistical records), plus `dual_bound.rs`, `statistical_record.rs`, `fault_events.rs` and `queue_backlog.rs`.

---

## 11. Correctness methodology

- Oracle simulators: dense statevector (universal, measurement/reset, `if` execution) and Aaronson-Gottesman stabilizer (Clifford, scalable).
- `qcc-verify`: full-unitary equivalence up to global phase for small circuits; stabilizer-vs-statevector state checks.
- Property, metamorphic, fuzz-smoke and round-trip tests across crates.
- Cross-checks between independent in-tree oracles (statevector vs stabilizer, unitary equivalence vs synthesized circuit).
- Exhaustive and oracle-checked tests for synthesis, routing, scheduling, QEC lowering and decoding.
- Every benchmark claim has a reproducible command in the README.

---

## 12. Design budgets and current measurements

| Property | Budget | Enforced by |
|---|---|---|
| IR memory | ≤64 B/gate (~25 measured) | `qcc-core` test, `ir_scale` bench |
| `Node` size | 12 bytes | `qcc-core` test |
| IR thread safety | `Send + Sync` | `qcc-core` test |
| Parallel pass determinism | byte-identical to serial | `qcc-opt` parallel test |
| Peephole, 10M gates | <1 s | `peephole_scale` bench |
| QASM parse | 10M gates <5 s, <1 GB peak | `parse_scale` bench |
| Scheduling, 10M nodes | <1 s (ASAP+ALAP) | `schedule_scale` bench |
| Lossless round-trip | exact, all IR nodes and f64 bits | `qcc-format` tests |
| End-to-end | 10M gates, <2 GB RSS, <5 min | M7 CLI measurements |

Representative M7 results (release, Apple Silicon): QASM → optimize → schedule → binary in 4.53 s at 808 MiB RSS; 10M-node JSON streaming in 6.62 s at 861 MiB RSS. See README for the full tables.

---

## 13. Build, test, and benchmark

```sh
cargo test --workspace
cargo test --workspace --all-features          # includes parallel determinism
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo fmt --all -- --check

cargo bench -p qcc-core --bench ir_scale
cargo bench -p qcc-parse --bench parse_scale
cargo bench -p qcc-opt --bench peephole_scale
cargo bench -p qcc-sched --bench schedule_scale
cargo bench -p qcc-format --bench format_scale
cargo bench -p qcc-certificate --bench decode_queue
```

CLI:

```sh
cargo run -p qcc-cli --bin qcc -- --help
cargo run -p qcc-cli --bin qcc -- compile input.qasm --target line --qubits 5 -o out.json
cargo run -p qcc-cli --bin qcc -- compile out.json --format binary -o out.qcc
cargo run -p qcc-cli --bin qcc -- compile out.qcc --format qasm
```

Toolchain: Rust edition 2024, `rust-version = 1.85` (workspace), pinned by `rust-toolchain.toml`.

---

## 14. Extension points

| Want to add... | Where | Contract to preserve |
|---|---|---|
| A pass | `qcc-pass` + a crate like `qcc-opt` | `prepare/plan/commit`; guarded regions; determinism; oracle test |
| A target backend | `qcc-target` | `CouplingMap` + `NativeBasis`; layout restoration; guard-safe SWAPs |
| A synthesizer | `qcc-synth` | Matrix convention boundary (D7); oracle vs `qcc_verify::unitary_matrix` |
| A code family | `qcc-qec::code` | Validation of generators and logicals; CSS detection; distance search |
| A decoder | `qcc-decode` | `Decoder` trait; syndrome convention; deterministic tie-breaking |
| A certificate level | `qcc_certificate` | 48-byte schema, invariants, version bump, never change the correction |
| A serialization field | `qcc-format` | Lossless round-trip; schema versioning |

---

## 15. Known limitations

- QASM 2 printer cannot express arbitrary `if` regions (use JSON/binary).
- Colour-code decoding is not implemented.
- The graph matching and spacetime decoders reject hyperedge codes; Steane needs the lookup decoder.
- Certificate levels 1-4 exist as reference implementations for code capacity and, for levels 1-3, repeated-round measurement-error-aware decisions: exact minimum-weight T-join bound up to 16 defects then nearest-defect dual (level 1, also in the spacetime graph), exact small-code classes, class-aware spacetime classes and two-sector CSS certificate pairs (level 2), sampled class intervals with a per-class side table keyed by `parent_id` (level 3, also over repeated-round exact distributions), seeded decoder-state fault campaigns with Wilson intervals (level 4), and a union-bound composed budget of logical risk, silent-logical fault upper bound and queue timeout rate. Full LP/blossom dual certificates, scalable repeated-round level-3 sampling beyond tiny exact oracles, a combined two-sector record format, measured hardware latency/FPGA work and joint-probability budget models are not implemented.
- The exact class oracle is capped at 9 qubits; class-aware spacetime decoding is capped at 6 logical qubits and 12 defects (single-sector), and combined CSS decoding treats X and Z sectors independently.
- Circuit-level experiments use stabilizer simulation with a uniform noise model (no leakage, no decoded mid-circuit feedback), not a full threshold study. Latency bench numbers are host wall-clock converted at an assumed 1 GHz clock, not hardware cycles.
- qcc is a research prototype at v0.1.0; do not compare its optimisation quality to production compilers without measurements.

---

## 16. Glossary

- **Circuit IR**: the arena representation of a quantum program.
- **Pass**: a transformation with `prepare/plan/commit`.
- **Logical circuit**: operations expressed on encoded qubits.
- **Lowering**: mapping logical operations to physical gates and measurements.
- **Syndrome**: measured check outcomes indicating errors.
- **Decoder**: classical map from syndrome to correction.
- **Certificate**: fixed-format statement about a decoder decision, with soundness semantics.
- **Transpile**: layout, routing, and native-basis lowering for a target.
- **Makespan**: schedule length.
- **ESS**: effective sample size, used in statistical certificates.
