# qcc — Handoff for the Next Agent (Windows)

*Written 2026-12-27; updated 2026-12-28 for Phase D. Repo: `/Users/karthi/qcc` (on the original machine), GitHub `git@github.com:Karthi5672001/qcc.git`, branch `main`.*

**Current state:** `main` at commit `1e19ed5` (Phase D) plus this handoff refresh, **399 tests pass**, working tree clean, CI runs on every push (`fmt`, `clippy -D warnings`, both test commands). Check `git log --oneline -8` and `git status` first — another session has touched this repo before this one, so fetch before pushing.

**What this file is:** everything a new agent (especially one working on Windows) needs to (a) verify and continue the qcc work, (b) understand the whole compiler and its QEC/certificate stack, and (c) know which claims are proved, statistical, empirical, or modelled.

For the certificate crate specifically there is a deeper companion document: `crates/qcc_certificate/HANDOFF.md`.

---

## 1. Quick start on Windows (PowerShell)

The repo needs only Rust. `rust-toolchain.toml` pins **Rust 1.101.0** with `rustfmt` and `clippy`; `rustup` installs that toolchain automatically on the first `cargo` command. Workspace `rust-version` is 1.85, edition 2024.

```powershell
git clone https://github.com/Karthi5672001/qcc.git
cd qcc
rustup show                              # should show 1.101.0 (auto-installed from rust-toolchain.toml)

cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
cargo test --workspace --all-features    # enables qcc-pass/qcc-opt `parallel` feature; checks serial == parallel output

# run the binary
cargo run -q -p qcc-cli --bin qcc -- --help
cargo run -q -p qcc-cli --bin qcc -- compile examples/bell.qasm --target line --qubits 2 --optimize --schedule -v

# benchmarks (release; numbers are host-specific)
cargo bench -p qcc-core --bench ir_scale
cargo bench -p qcc-parse --bench parse_scale
cargo bench -p qcc-opt --bench peephole_scale
cargo bench -p qcc-sched --bench schedule_scale
cargo bench -p qcc-format --bench format_scale
cargo bench -p qcc-certificate --bench decode_queue
```

Windows notes:

- No Unix-only code paths are known: the CLI tests spawn the built binary (`CARGO_BIN_EXE_qcc`) with piped stdin/stdout and use `std::env::temp_dir()`, no shell scripts or `/tmp` literals. CI itself runs on `ubuntu-latest`; treat the first native Windows `cargo test --workspace --all-features` as a platform check and report any failure.
- One-line commands work as-is in PowerShell; for multi-line continuation use backtick (`` ` ``), not `\`. Environment variables: `$env:RUST_BACKTRACE="1"`.
- Git may check out CRLF if `core.autocrlf=true`; source/tests work with either, but if diff noise matters prefer `git config core.autocrlf input`.
- `target/` and `.DS_Store` are the only `.gitignore` entries.
- Benchmark timings in this document were measured on the original Apple Silicon macOS host; do not quote them as Windows numbers — re-run the benches.
- No `LICENSE` file exists yet even though `Cargo.toml` declares `MIT OR Apache-2.0`; this is a known pre-release cleanup item.

CI (`.github/workflows/ci.yml`): `ubuntu-latest`, toolchain `1.101.0` + `rustfmt, clippy`, steps: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo test --workspace`, `cargo test --workspace --all-features`. Latest green runs: cleanup `52007585192`, Phase A `52010502454`, Phase C `52012275482`, Phase B `52014033918`.

---

## 2. What was done in this session

Starting point was commit `69b5f22` (354 tests). Five checkpoints, each with docs, tests, CI green, and an annotated tag:

| Checkpoint | Commit | Tag | Tests |
|---|---|---|---|
| Cleanup docs / adopt rewritten README | `ed2f42e` | `checkpoint-2026-12-26` | 354 |
| Phase A — class-aware spacetime decoding + certificates | `bdda69d` | `phase-a-2026-12-26` | 364 |
| Phase C — realistic noise, CSS X/Z decoding, scaling, measured latency | `abec332` | `phase-c-2026-12-26` | 375 |
| Phase B — tighter level-1 bound, level-3 side table, fault campaign, budget | `18fc684` | `phase-b-2026-12-26` | 388 |
| Phase D — measurement-error-aware certificates | `1e19ed5` | `phase-d-2026-12-28` | 399 |

### Cleanup (`ed2f42e`)
- `README_rewrite.md` (untracked short draft) was adopted as `README.md` and updated for the pinned toolchain, decode points, certificate levels, spacetime decoder, queue, CLI flags, and current limitations; the draft was deleted.
- `docs/ARCHITECTURE.md` and `crates/qcc_certificate/HANDOFF.md` refreshed to remove stale “not implemented”/old next-step text.

### Phase A — class-aware spacetime decoding + level-2 spacetime certificates (`bdda69d`)
- `qcc-decode` (`src/spacetime.rs`): `SpacetimeDecoder::decode_classified`. Per-source Dijkstra over `(vertex, logical class)` states so equal-weight paths around non-contractible loops are all represented; defect DP tracks per-class minimum weight and number of minimum-weight matchings (segment multiplicities multiply, pairing multiplicities add). Chosen class = min weight → max multiplicity → class id. Exact for ≤12 defects and ≤6 logical qubits on graphlike CSS codes (`EXACT_CLASS_MATCH_LIMIT = 12`, `MAX_CLASS_LOGICAL_QUBITS = 6`); not a partition-function ML decoder. `ClassifiedSpacetimeCorrection { correction, best_class, second_class, best_weight, second_weight, best_count, second_count, classes }`, `ClassWeight`, `is_weight_tied()`. `SpacetimeCorrection` now carries `data_by_slice`; `residuals_match()` added.
- `qcc-certificate` (`src/spacetime.rs`): `SpacetimeCertifiedDecoder::new(code, error_type, rounds, data_costs, meas_cost, decoder_id)` + `decode_certified(slices, deadline)` → `(ClassifiedSpacetimeCorrection, Certificate)`. Emits `LEVEL_CLASS` in decoder matching-weight units: `primal_cost = dual_bound` = chosen-class min weight, `class_margin` = second weight − best weight, `OPTIMAL` on a strict min-weight class with valid residual, `AMBIGUOUS` + `CLASS_AMBIGUOUS` when weight-tied, `UNVERIFIED` on residual mismatch. `model_id` = CRC of error type/rounds/costs; `syndrome_crc` covers `flatten_detector_slices()` (row-major slices); `correction_crc` covers the total data correction.
- Results:
  - 4×4 toric code: 4 X errors on qubits `[0,1,4,12]` (slice 0) → class 1 has 5 min-weight matchings vs class 0 with 1 → tie-break chooses class 1, certificate `AMBIGUOUS`, margin 0.
  - Toric 4×4 spacetime Monte Carlo (`p_data=0.015`, `p_meas=0.03`, rounds=3, 1000 trials, seed 2026): plain 20 vs class-aware 15 logical failures; 33 weight ties, 21 corrections changed, 5 >12-defect fallbacks.
  - **Negative result:** repetition(3) measurement-error experiment (1000 trials, `p_data=0.01`, `p_meas=0.05`, rounds=4) stays 3/1000 for both plain and class-aware; none of the failing shots had a weight-tied class set.

### Phase C — realistic noise, CSS X/Z decoding, scaling, measured latency (`abec332`)
- `qcc-qec` (`src/noise.rs`): `run_noisy_stabilizer`, `run_noisy_stabilizer_segment`, `run_noisy_stabilizer_segment_with` mirror the statevector noisy runners on `qcc_sim::StabilizerState` with identical fault sampling/RNG consumption. Tests confirm identical `outcomes` and `faults` vs `run_noisy` on random Clifford circuits for seeds and p ∈ {0, 0.03, 0.2}; measurement-flip and reset-flip semantics; decode-handler corrections match statevector.
- `qcc-decode` (`src/css_spacetime.rs`): `CssSpacetimeDecoder` (+ `CssSpacetimeCorrection`) runs one spacetime decoder per error type on the same full-syndrome slices and combines X and Z corrections into one Pauli string (`Y` where both apply). Sectors are independent (standard CSS decomposition; Y correlations ignored). Requires graphlike code with both check types (repetition codes stay single-sector; Steane rejected).
- `qcc-certificate/tests/circuit_noise.rs`: repeated-round repetition(3/5/7) memories starting in `|0…0>` (logical zero of the Z-check repetition code), using real `NoiseModel::uniform(0.03)` on the noisy stabilizer runner, accounting decode point after data readout. 1000 trials per distance, rounds=4, costs = `round(-100 ln p)`:
  - d=3: uncorrected 84, plain spacetime 91, certified 38; optimal 901, ambiguous 99, fallbacks 0.
  - d=5: uncorrected 85, plain 26, certified 15; optimal 976, ambiguous 24, fallbacks 0.
  - d=7: uncorrected 87, plain 3, certified 3; optimal 992, ambiguous 7, fallbacks 1.
  - Injected faults across experiment: 2889 Pauli gate faults, 1886 measurement flips, 1429 reset flips.
  - Note: uncorrected baseline is dominated by final data-readout flips and is not distance-protected; decoded failure rate is. A noiseless control is `OPTIMAL` with zero faults.
- Other scaling results:
  - Shor `[[9,1,3]]` detector-level depolarising data noise + measurement flips (`p_data=p_meas=0.02`, rounds=2, 1000 trials, seed 77): uncorrected 291 vs `CssSpacetimeDecoder` 46 failures.
  - Toric code-capacity depolarising data noise (`p=0.03`, 1000 trials, seeds 503/505/507, 0 skipped): L=3 (18 qubits) 15, L=5 (50) 2, L=7 (98) 0 failures. Odd distances only — L=4 can exceed L=3 at this p because two-error failure paths depend on loop geometry.
- Measured latency: `crates/qcc_certificate/benches/decode_queue.rs` (release) times batches of real decodes, converts ns to cycles at an assumed 1 GHz reference clock, and feeds `simulate_queue`. `tests/measured_latency.rs` does the same in CI with structural assertions only (no timing thresholds, so it cannot flake). Release numbers on the development Apple Silicon host (run-to-run jitter; re-measure on Windows):
  - repetition(5) r=4 plain 2 defects: best ~0.83 µs, median ~0.86–0.94 µs, mean ~0.98–0.99 µs.
  - certified 2 defects: ~1.9–2.2 µs; certified 6 defects: ~14–17 µs; toric(4×4) 4-defect tie: ~25–30 µs.
  - At 1 GHz reference and 1000-cycle (1 µs) arrival interval: plain is borderline stable (mean ~990 cycles); class-aware certified is unstable and builds backlog. These are host wall-clock numbers including unoptimised allocations, not hardware cycles.

### Phase B — exact small-instance level-1 bound, level-3 side table, fault campaign, composed budget (`18fc684`)
- `qcc-decode` (`src/graph.rs`): `DecoderGraph::dual_lower_bound` is now the exact minimum-weight T-join cost by subset DP over the defect metric (boundary allowed) for at most `EXACT_DUAL_DEFECT_LIMIT = 16` defects; above 16 it falls back to the feasible nearest-defect dual `y_t = min(0.5 × nearest_other_distance, boundary_distance)`. Exactness tested against brute force for every repetition(5)/(7) syndrome and sampled weight-≤3 toric syndromes; a logical-X-augmented suboptimal decoder gets `BOUNDED` with gap 3.0; a 17-defect repetition(47) syndrome exercises the 8.5 nearest-defect fallback. Formerly-loose repetition(5) case `[false,true,true,true]` is now `OPTIMAL` (primal = dual = 2).
- `qcc-certificate` (`src/harness.rs`): `IntervalSideTable` — explicit little-endian format keyed by `Certificate::parent_id`: header magic `QILT` (4), version `u8 = 1`, 3 zero reserved bytes, `parent_id` u32, entry count u32; then 16-byte entries (`class` u32, `lower_q16` i32, `upper_q16` i32, zero reserved u32). `ClassInterval { class, lower_q16, upper_q16 }`, `SideTableError`, `IntervalSideTable::{from_intervals, validate, for_class, len, is_empty, to_le_bytes, from_le_bytes}`. Validation rejects bad magic, version, non-zero reserved, truncated/trailing bytes, duplicate classes, out-of-range and inverted intervals. `interval_certificate_record_with_table(..., parent_id, deadline)` returns `(Certificate, IntervalSideTable)` with matching `parent_id` (`parent_id` is not covered by record CRCs; it is a lookup key).
- `qcc-certificate` (`src/campaign.rs`): `run_fault_campaign(code, config, rng)` with `FaultCampaignConfig { rounds, deadline_cycles, service_base_cycles, service_per_bit_cycles, arrival_interval, timeout_extra_cycles }` (defaults 24, 250, 4, 1, 12, 400) and `FaultCampaignReport { events, summary, queue }`. Per round it samples a weight-1/2 reference X error, decodes with `DualCertifiedDecoder<GreedyMatchingDecoder>`, and injects per class: **Memory** (logical-class decision register flip → silent logical), **Message** (correction bit flip on link → residual check detects), **StaleData** (previous round's certificate → syndrome integrity detects unless syndromes match), **Control** (commit gate drops correction → residual check detects unless zero syndrome), **Timeout** (service spike simulated through `simulate_queue_jobs` → missed deadline detected, latency delta recorded), **Interface** (full 48-byte record sweep per round, reclassified as `FaultClass::Interface`). Detection/impact are computed from the checks. Seed 2026 on repetition(5), 24 rounds: 1272 events, 579 detected, 693 silent, 381 silent-logical (24 memory + 357 interface).
- `qcc-certificate` (`src/queue.rs`): refactored so `simulate_queue_jobs(service_cycles, cfg)` returns per-job `JobOutcome { arrival, wait, latency, missed_deadline }` plus `QueueReport`; `simulate_queue` wraps it unchanged.
- `qcc-certificate` (`src/budget.rs`): `compose_failure_budget(logical_risk, Option<&FaultSummary>, &QueueReport) -> FailureBudget { logical_risk, fault_rate_upper, timeout_rate, total }`. `fault_rate_upper` = Wilson 95% upper bound of `silent_logical / total` (0 if no events); `timeout_rate` = `missed_deadlines / jobs` (0 if empty); terms clamped to `[0,1]`, NaN → 0; `total` = clamped sum (conservative union bound). `FailureBudget::meets_target(t)`.

### Phase D — measurement-error-aware certificates (`1e19ed5`)
- `qcc-decode` (`src/spacetime.rs`):
  - `SpacetimeDecoder::dual_lower_bound(detector_slices)`: valid lower bound on total correction weight (data + timelike measurement edges) in the spacetime graph. Exact minimum-weight spacetime T-join by subset DP for ≤16 defects; feasible nearest-defect spacetime dual `y_t = min(0.5 × nearest_other_defect_distance, boundary_distance)` above (handles codes without boundary; rejects odd defect counts when no boundary is reachable). Verified equal to the exact DP weight on repetition(5) cases (including data + measurement errors); 18-defect repetition(19) fallback gives 9.0.
  - `SpacetimeDecoder::exact_class_weights(detector_slices, p_data, p_meas)`: exact repeated-round logical-class distribution for small detector graphs by Gray-code enumeration of all `2^E` independent edge configurations (one data edge per qubit/slice at `p_data`, one measurement edge per check/noisy round at `p_meas`). Caps: `MAX_EXACT_SPACETIME_EDGES = 20` edge variables, `MAX_CLASS_LOGICAL_QUBITS = 6`; rejects out-of-range probabilities and zero-probability syndromes. Returns `SpacetimeClassDistribution { class_weights, best_class, second_class, margin, total, edges }` with `probability()` and `normalized_weights()`. Verified against a direct 256-configuration enumeration of repetition(3), one round; repetition(3) with 4 rounds (23 edges) is rejected by the cap.
- `qcc-certificate` (`src/spacetime.rs`, `src/dual.rs` q16 helpers now `pub(crate)`):
  - `SpacetimeCertifiedDecoder::decode_dual_certified(slices, deadline) -> (SpacetimeCorrection, Certificate)`: `LEVEL_DUAL` record for the plain minimum-weight spacetime decoder — `primal_cost` = data + measurement edge weight, `dual_bound` from `dual_lower_bound`, `gap`, `OPTIMAL`/`BOUNDED`/`UNVERIFIED`, `syndrome_crc` over flattened slices, `correction_crc` over total data correction.
  - `CssSpacetimeCertifiedDecoder::new(code, rounds, data_costs, meas_cost, decoder_id)` and `decode_certified(...) -> CssCertifiedDecision { correction: CssSpacetimeCorrection, x_certificate, z_certificate }`: two-sector CSS certificate as a pair of level-2 records sharing `syndrome_crc` over the same flattened slices, each binding its own sector's pure-X or pure-Z data correction (`model_id` differs by sector because error type is hashed). `is_optimal()` / `is_ambiguous()` combine sectors. Rejects repetition codes (no Z sector). Tested on Shor X/Z/Y errors and both-sector measurement flips, plus toric tie ambiguity in the X sector only.
  - `spacetime_interval_record(decoder, slices, intervals, chosen_class, correction, model_id, parent_id, deadline) -> (Certificate, IntervalSideTable)` and `spacetime_statistical_record(..., distribution, samples, alpha, ..., rng)`: `LEVEL_RELIABILITY` record + per-class side table for repeated-round decisions. Confidence Q0.16, ESS, conservative `ln(P_best/P_second)` lower-bound margin, `BOUNDED` if chosen class is the separated best, `AMBIGUOUS` + `CLASS_AMBIGUOUS` otherwise, `UNVERIFIED` on residual mismatch; `syndrome_crc` over flattened slices, `correction_crc` over total data correction. Invalid `samples == 0` / `alpha` outside `(0,1)` are rejected, not panicked on.
- Bench label fix: the repetition(5) certified workload previously labelled “4 defects” actually has 6 defects (three weight-1 errors on adjacent qubits in slices 0–2 → 2 + 2 + 2); bench and docs now say “6 defects”.
- Tests added: 5 in `qcc-decode/tests/spacetime.rs` (dual exactness, large-defect fallback, direct-enumeration oracle, data/measurement examples, cap/input rejection) and 6 in `qcc-certificate/tests/spacetime_measurement_certificates.rs` (spacetime dual optimal/fallback, CSS certificate pair on Shor/toric, level-3 record from exact distribution, coverage).

Docs written for these phases: `docs/decisions.md` **D21** (class-aware spacetime + certificates), **D22** (circuit-level noise, CSS Z decoding, scaling, measured latency), **D23** (Phase B), **D24** (Phase D: measurement-error-aware certificates). `README.md`, `docs/ARCHITECTURE.md`, `crates/qcc_certificate/HANDOFF.md` updated accordingly.

---

## 3. Full functionality of the qcc compiler

`qcc` is a self-built Rust quantum circuit compiler + QEC testbed, research prototype v0.1.0. No Qiskit/TKET/Stim/external linear-algebra or SDK dependencies. 14 workspace crates, ~23.7k lines of Rust in `src/`.

### 3.1 CLI (`qcc-cli`, binary `qcc`)

```
qcc compile <INPUT> [OPTIONS]   Compile / convert a circuit
qcc targets                     List built-in targets, bases, layouts, formats
qcc --help | --version
```

**Inputs:** QASM 2 source, lossless JSON (`qcc.circuit` v1), lossless binary (`QCCB`), auto-detected; `-` reads stdin; `--input-format auto|qasm|json|binary` overrides.

**Outputs:** default stdout; `-o/--output PATH` (atomic temp-file + rename), `-` for stdout; `--format` / `-f qasm|json|json-pretty|binary` (default inferred from output extension, else qasm).

**Pipeline flags:** `--optimize` (peephole before transpile), `--schedule` (ASAP/ALAP report to stderr), timing flags `--oneq`, `--twoq`, `--measure`, `--reset` (floats, default 1.0), `-v/--verbose` (pipeline stats on stderr).

**Certificate decode points** (inserted after transpilation, before scheduling): `--certify` (insert decode point after every barrier and at circuit end), `--manifest <PATH>` (default `<output>.cert.json` when `-o` names a file), `--decode-deadline <N>` (default 250), `--decoder-id <N>` (1), `--escalate-to <N>` (2; 0 = none), `--model-id <N>` (0), `--gap-threshold <FLOAT>` (0.0), `--decode-duration <FLOAT>` (0.0, decode service time for `--schedule`).

**Target transpilation** (omit `--target` or `--target none` to skip): `--target none|line|ring|grid|star|complete|custom`, `--qubits <N>`, `--rows <R> --cols <C>` (grid), `--edges A-B,C-D,...` (custom), `--basis u3-cx|u3-cz|rz-ry-cx|rz-ry-cz|rz-rx-cx|rz-rx-cz` (default `u3-cx`), `--layout trivial|greedy|fixed` (default trivial), `--initial-layout P0,P1,...` (implies fixed), `--keep-final-layout` (skip appending SWAPs to restore starting layout).

`qcc targets` prints available topologies, bases, layouts, formats.

Examples in `examples/`: `bell.qasm`, `teleport.qasm` (conditional X/Z via `if` regions), `routing.qasm` (CNOT 0→2 on a line; 2 SWAPs inserted, restored unless `--keep-final-layout`).

### 3.2 Compilation pipeline

```
parse (QASM / JSON / binary, file or stdin)
  -> optional peephole optimisation (--optimize)
  -> optional transpile: layout -> routing -> native-basis lowering
  -> layout restoration (default; --keep-final-layout to skip)
  -> optional certificate decode-point insertion (--certify) + manifest
  -> optional schedule report (--schedule)
  -> write QASM / JSON / binary
```

Separate QEC path (library + simulator, not a CLI flag):

```
LogicalCircuit -> lower() -> physical Circuit -> inject noise
  -> decode point (DecodeHandler at OpCode::DECODE) -> correction + certificate
```

### 3.3 Core IR (`qcc-core`)

- Arena `Circuit`; `Node` is **12 bytes**; memory budget ≤64 B/gate (~25 B/gate measured mixed 1q/2q); `Circuit: Send + Sync`; no interior mutability.
- Gate kinds (17): `I, H, X, Y, Z, S, Sdg, T, Tdg, Rx, Ry, Rz, U3, Cx, Cz, Swap, Rzz`.
- Non-gate nodes: measure, reset, barrier, `if`/`end_if` bracket markers + condition side table (`Condition { offset, width, value }`, nested regions), and `decode` (certificate decode point, see 3.12).
- Conventions: qubit `q` is bit `q` of basis index; two-qubit matrices indexed `2*bit_a + bit_b` (first operand = high bit); `cx(a,b)` control `a`, target `b`; classical registers little-endian (`c[0]` = LSB).
- Deterministic random test circuits (`qcc_core::random`), seeded RNG helpers.

### 3.4 Front end and formats (`qcc-parse`, `qcc-format`)

- `qcc-parse`: streaming lexer, recursive-descent QASM 2 parser → `Circuit`, built-in `qelib1.inc` gate library; user `gate` declarations are inlined macros (depth cap 32, expansion cap 1,000,000 nodes, recursion impossible); `opaque` parses but calls rejected; `if (creg == N) op;` supported (values not fitting register rejected); QASM 2 printer is strict — refuses `if` regions it cannot express exactly (`InvalidData`) rather than changing semantics; barriers/measure/reset/`qreg`/`creg`/`measure q -> c` supported.
- `qcc-format`: lossless JSON schema `qcc.circuit` v1 (compact + pretty; exact shortest-roundtrip floats; rejects non-finite numbers); lossless binary `QCCB` v1 (little-endian, raw `f64` bits preserving NaN/-0.0); `QCCB` v2 adds a `CertPolicy` table + decode tag `0x07` (written only when the policy table is non-empty, so plain circuits stay byte-identical to v1); streaming readers/writers for large circuits (no second full copy of 10M-node circuits); decode nodes as `{"op":"decode", ...}` JSON with inline policy fields.

### 3.5 Pass infrastructure and peephole optimisation (`qcc-pass`, `qcc-opt`)

- `Pass` trait: `prepare` → `plan` → `commit`; `Analysis` trait + `AnalysisCache` (invalidated on mutation); sparse deterministic `RewritePlan` with rebuild-based `apply`; `WireIndex` per-wire adjacency for commutation decisions with fences at barriers, measurements, resets, guarded regions and decode nodes; `DecodePlan` analysis, `decode_points`, `insert_decode_points`; optional `parallel` feature (rayon; enabled via `--all-features`) required to produce **byte-identical** output to serial.
- `qcc-opt::peephole` (fixpoint): `Fuse1q` (maximal 1q chains → one `U3` via ZYZ extraction), `CancelPairs` (adjacent self-inverse `cx`/`cz`/`swap`). Guarded regions and decode fences are never rewritten across.

### 3.6 Synthesis and targeting (`qcc-synth`, `qcc-target`)

- `qcc-synth`: in-tree dense linear algebra (Jacobi eigensolvers, one-sided Jacobi SVD, cosine-sine decomposition, unitary diagonalisation); 1q ZYZ/`U3` extraction; 2q KAK (optimal 0–3 CX); n-qubit Quantum Shannon Decomposition with KAK base case; native-basis lowering for the six bases above. Public entry points accept simulator/little-endian matrices; internals use kron ordering with a single bit-reversal boundary (D7).
- `qcc-target`: `CouplingMap` undirected graph presets `line`, `ring`, `grid(rows, cols)`, `star`, `complete`, custom from edges; `Target { coupling, native basis }` with `validate_circuit` compliance checking; `Layout` trivial / deterministic greedy interaction-based / fixed (`--initial-layout`); routing by deterministic BFS shortest path with SWAPs on coupling edges (guard-safe: inside guarded regions SWAPs are conditional and undone so post-region layout is branch-independent); `transpile` = layout → route → native lowering; layout restoration default (`restore_routed`/`restore_layout`) or `--keep-final-layout`; module partitioning (`ModuleMap::contiguous/from_boundaries/from_coupling`, `partition() -> PartitionedCircuit`): contiguous/boundary/coupling-component modules, cross-module gates reported in order (not duplicated), guarded regions rejected, decode points must stay inside one module. Module partitioning is library API (no CLI flag).

### 3.7 Scheduling (`qcc-sched`)

- `TimingModel` per gate kind plus measurement/reset and zero-duration virtual gates; optional `decode_duration` makes a decode point a timed barrier whose service time contributes to makespan.
- Deterministic linear-time ASAP and ALAP list scheduling; respects per-qubit order, two-qubit occupancy, measurement/reset durations, classical clbit write/read ordering, nested `if` condition dependencies, zero-duration barrier synchronisation; reports makespan, per-node slack, criticality.

### 3.8 Simulators (`qcc-sim`, plus noisy runners in `qcc-qec::noise`)

- `StateVector`: dense statevector simulator for universal circuits (practical up to ~30 qubits); gates, mid-circuit measurement (Born rule), reset, `if` regions, `decode` handler callbacks (`run_statevector_segment_with`).
- `StabilizerState`: Aaronson–Gottesman tableau simulator for Clifford circuits, scalable to thousands of qubits; measurement (random + deterministic, one `f64` draw in both cases to stay aligned with statevector), reset, `if` regions, `decode` handler callbacks (`run_stabilizer_segment_with`).
- **Noisy runners** (`qcc_qec::noise`): `NoiseModel { depolarize_1q, depolarize_2q, bit_flip, phase_flip, measurement_flip, reset_flip }` (builders `none`, `uniform(p)`, `with_*`, `validate`, `is_noiseless`); `sample_faults` produces `Fault { node, kind: Pauli | MeasurementFlip | ResetFlip }` without simulating; `run_noisy`, `run_noisy_segment`, `run_noisy_segment_with` on the statevector; **new** `run_noisy_stabilizer`, `run_noisy_stabilizer_segment`, `run_noisy_stabilizer_segment_with` on the stabilizer tableau. Measurement flip inverts only the reported outcome (state collapses to true outcome); reset flip applies X after reset; Pauli faults apply after gate; operations in skipped guards get no faults; correction gates returned by a `DecodeHandler` are applied fault-free. Noisy stabilizer and noisy statevector consume RNG identically, producing the same outcomes/faults for the same seed on Clifford circuits (tested).

### 3.9 Verification (`qcc-verify`)

- `unitary_matrix`, full-unitary equivalence up to global phase for small circuits, state checks between stabilizer and statevector simulators, oracle support for synthesis/routing/scheduling/QEC tests.

### 3.10 QEC layer (`qcc-qec`)

- `PauliString`: packed Pauli algebra with exact phases; `parse`, `set_label`, `x/z/label/weight`, multiplication, commutes/anticommutes checks.
- `StabilizerCode`: validated commuting independent generators, canonical logical X/Z operators (`logical_x()`, `logical_z()`), `k()`, `n()`, CSS detection (`is_css`, `x_stabilizers`, `z_stabilizers`), `has_trivial_syndrome`, `in_stabilizer_group`, `is_logical`, `distance_up_to(max_weight)`, `from_css`, `from_css_matrices`, `hypergraph_product(name, h1, n1, h2, n2)`, transversal gate declarations; built-ins `repetition(d)`, `steane` ([[7,1,3]]), `shor` ([[9,1,3]]), `four_two_two` ([[4,2,2]]). Tests build the [[144,12,12]] gross code from Bravyi et al. (2024) and a 4-site Heisenberg Trotter simulation.
- `LogicalCircuit`: first-class logical IR — `prep_z/prep_x/reset_z/reset_x`, single/two-qubit Clifford gates (`H, S, Sdg, X, Y, Z, cx, cz, swap`), `measure(MeasureZ/MeasureX/MeasureY, q, clbit)`, multi-qubit Pauli product measurements, barriers, nested `if ... endif`; validated (`validate()`).
- `QecLayout`: deterministic physical allocation (data + one ancilla per stabilizer + measurement ancilla per block).
- `lower(&logical, &layout) -> Lowered { circuit, scratch_clbits }`: encoders with RREF pivot corrections, transversal Clifford gates where declared, ancilla-based logical Pauli measurements, conditional reset feedback, magic-state `T`/`Tdg` injection/teleportation; preserves guarded regions; appends scratch clbits after program clbits; rejects unsupported gates with explicit errors.

### 3.11 Decoders (`qcc-decode`)

- `Decoder` trait (`syndrome_len`, `decode`), `syndrome_of(code, error)` (bit `i` = 1 iff error anticommutes with stabilizer `i`), `detection_events(rounds, initial)`, `syndrome_for(code, error, error_type)`.
- `LookupDecoder::from_code`: exact minimum-weight lookup table for small codes, deterministic tie-breaking, zero syndrome → identity.
- `DecoderGraph` (one error type: pure-Z checks detect X errors, pure-X checks detect Z errors; ≥3 checks per qubit → hyperedge rejection): `from_css`, `from_css_weighted`, `decode_type`, `dual_lower_bound` (exact T-join subset DP for ≤16 defects, nearest-defect dual above).
- `GreedyMatchingDecoder`: deterministic Dijkstra nearest-defect greedy matcher, X and Z graphs, correction satisfies syndrome by construction, rejects hyperedges. Full `Decoder::decode` handles both error types.
- `SpacetimeDecoder`: repeated-round detector-graph decoder. Detector slices `0..=rounds` (noisy rounds + final perfect syndrome); spacelike edges = data errors (each slice), timelike edges = measurement errors between slices; per-qubit data costs + measurement cost; `decode_detectors` exact min-weight matching DP ≤16 defects, greedy fallback; returns `SpacetimeCorrection { data, data_by_slice, measurement_flips, detectors, weight }`; `residuals_match`; `decode_classified` (Phase A) as above; `dual_lower_bound` (measurement-error-aware level-1 bound: exact spacetime T-join ≤16 defects, nearest-defect dual above); `exact_class_weights` (Phase D exact per-edge repeated-round class distribution, ≤20 edges / ≤6 logical qubits).
- `CssSpacetimeDecoder`: combined X and Z sectors, `with_costs`, `decode_detectors`, `residuals_match`, `CssSpacetimeCorrection { correction, x, z, weight(), detectors() }`.

### 3.12 Certificates and decode points (`qcc_certificate`)

- **48-byte `Certificate`** record (little-endian, explicit field serialization, layout asserted; never `transmute`): `version, level, status, decoder_id, flags, latency_cycles, block_id, round_id, primal_cost, dual_bound, class_margin, confidence, ess, model_id, syndrome_crc, correction_crc, parent_id`. Levels `LEVEL_RESIDUAL=0`, `LEVEL_DUAL=1`, `LEVEL_CLASS=2`, `LEVEL_RELIABILITY=3`, `LEVEL_FAULT=4`; statuses `UNVERIFIED, OK, OPTIMAL, BOUNDED, AMBIGUOUS, TIMEOUT, FAULT`; 11 flags (`RESIDUAL_OK, DUAL_FEASIBLE, GAP_SATURATED, CLASS_AMBIGUOUS, DEADLINE_MISS, ESCALATED, STALE_INPUT, CHECKSUM_FAIL, FAULT_DETECTED, FAULT_SILENT, MODEL_MISMATCH`). `validate(deadline)` invariants (version/level/status/flags, `primal >= dual` unless saturated/faulted, `OPTIMAL` implies zero gap + residual flag, confidence only level≥3, latency ≤ deadline unless TIMEOUT); `check_integrity` CRC-32 over syndrome and correction; `q16_16`/`from_q16_16`/`q0_16`/`from_q0_16`; `crc32`, `syndrome_crc`, `correction_crc`. **The certificate never changes the correction.**
- **Level 2 exact** (`exact.rs`): `PauliChannel { p_x, p_y, p_z }` i.i.d. per qubit, `validate`, `model_id`; `logical_class(code, error)` (bit `2j` = anticommutes with logical Z_j = X class, bit `2j+1` = logical X_j); `exact_class_weights(code, syndrome, channel) -> ExactSummary { class_weights, best_class, second_class, margin, total }` enumerating all `4^n` Paulis for `n ≤ MAX_EXACT_QUBITS = 9`; `CertifiedDecoder<D>` wraps any `Decoder`, returns `(correction, LEVEL_CLASS certificate)`, `OPTIMAL` if correction class is exact ML class else `AMBIGUOUS` + `CLASS_AMBIGUOUS`; costs are `-ln` class probabilities.
- **Level 1** (`dual.rs`): `DualCertifiedDecoder<D>::new(code, error_type, costs, inner, decoder_id)`, `decode_certified(syndrome, deadline)` → `(correction, LEVEL_DUAL certificate)`; costs weight units; `primal_cost` = correction weight, `dual_bound` = exact min weight ≤16 defects else nearest-defect dual, `gap = primal - dual`; `OPTIMAL` iff gap 0 and residual valid, else `BOUNDED`; `model_id` CRC of error type + costs. Spacetime version: `SpacetimeCertifiedDecoder::decode_dual_certified` (data + measurement edge weights, exact spacetime T-join ≤16 defects).
- **Level 2 spacetime** (`spacetime.rs`): `SpacetimeCertifiedDecoder` (`decode_certified`, class-aware) and `CssSpacetimeCertifiedDecoder` (`decode_certified`, two-sector CSS certificate pair + combined correction; `CssCertifiedDecision::{is_optimal, is_ambiguous}`). Level 3 repeated-round: `spacetime_interval_record` and `spacetime_statistical_record` (Hoeffding intervals from `SpacetimeClassDistribution` → `LEVEL_RELIABILITY` record + `IntervalSideTable` keyed by `parent_id`).
- **Level 3 statistical + side table** (`harness.rs`): `IntervalCertificate { intervals, confidence, ess }` with `covers`, `best_class`, `margin_lower_bound`, `to_certificate`; `sampled_interval_certificate(weights, samples, alpha, rng)` (Hoeffding); `coverage_experiment`; `interval_certificate_record(code, intervals, chosen_class, syndrome, correction, model_id, deadline)` → `LEVEL_RELIABILITY` record (`BOUNDED` when chosen class is separated best, `AMBIGUOUS` + `CLASS_AMBIGUOUS` otherwise, `UNVERIFIED` on residual mismatch); `IntervalSideTable` + `interval_certificate_record_with_table` (keyed by `parent_id`); `record_fault_sweep` (flip bit 0 of each record byte, classify `Detected`/`Silent`).
- **Level 4 fault events + campaign** (`fault.rs`, `campaign.rs`): 32-byte `FaultEvent { event_id, round_id, fault_class, location, detection, impact, latency_delta, reserved, gap_before, gap_after, syndrome_crc }` with `to_le_bytes`/`try_from_le_bytes`/`validate`; enums `FaultClass { Memory, Message, StaleData, Control, Timeout, Interface }`, `FaultDetection { Detected, Silent }`, `FaultImpact { None, Corrected, Logical }`; `fault_events_from_record_sweep`; `FaultSummary` (total/detected/silent/by_class/impact counts/silent_logical) with `silent_rate_interval()` and `silent_logical_rate_interval()` (Wilson 95%); `wilson_interval`; `run_fault_campaign` / `FaultCampaignConfig` / `FaultCampaignReport` (see Phase B above).
- **Queue** (`queue.rs`): `QueueConfig::new(arrival_interval, servers, deadline_cycles)`, `simulate_queue` → `QueueReport { jobs, arrival_interval, servers, stable, makespan, max_backlog, mean_service, mean_wait, max_wait, p99_wait, mean_latency, p99_latency, missed_deadlines }`, `simulate_queue_jobs` → per-job `JobOutcome { arrival, wait, latency, missed_deadline }` + report.
- **Budget** (`budget.rs`): `compose_failure_budget`, `FailureBudget`, `meets_target`.
- **Manifest** (`manifest.rs`): `parse_manifest(json) -> Result<CertManifest, String>` for the `qcc compile --certify` sidecar (`cert_schema` 1, `decode_points` entries with `node_index`, `qubits`, policy fields); no JSON dependency, rejects unsupported schema/malformed fields.
- **Decode points in compiler and simulators** (D19): `OpCode::DECODE` (0x0105) operands = covered qubits + side-table index; `CertPolicy { block_id, decoder_id, escalate_to, model_id, deadline_cycles, gap_threshold_q16 }`; JSON `{"op":"decode", ...}`; QCCB v2 tag `0x07` + policy table; `WireIndex` fence; `RewritePlan` preserves; routing remaps decode qubits and copies policy table; native-basis lowering copies it; partitioning rejects decode points spanning modules; scheduling timing barrier with `decode_duration`; QASM printer refuses decode nodes; simulators call `DecodeHandler::on_decode(&DecodeEvent)` (node, policy, qubits, outcomes since previous decode, clbits snapshot) and apply returned `CorrectionGate`s fault-free; `qcc compile --certify` inserts after barriers + end and writes manifest.
- **Controller experiment tests** (`crates/qcc_certificate/tests/`): `controller.rs` (host loop, commit/escalate/abort/deadline policies), `program_controller.rs` (single-shot decode-node handler, wrong-class escalation), `repeated_round.rs` (per-round decode points, latency, timeout, escalation; repetition + Steane; 1000-trial suppression), `measurement_errors.rs` (idealised ancilla flips vs spatial/spacetime/class-aware), `spacetime_certificate.rs`, `circuit_noise.rs`, `measured_latency.rs`, `dual_bound.rs`, `statistical_record.rs`, `interval_side_table.rs`, `fault_events.rs`, `fault_campaign.rs`, `failure_budget.rs`, `queue_backlog.rs`.

### 3.13 Determinism

- Every randomised API takes a seeded RNG (`ChaCha8Rng` in tests); no hidden entropy sources.
- Statevector and stabilizer consume RNG in the same order for measurements; noisy statevector and noisy stabilizer likewise for faults.
- Parallel planning must be byte-identical to serial.

### 3.14 Tests, CI, benchmarks

- **399 tests** across the workspace at `1e19ed5` (`cargo test --workspace --all-features`); `qcc-certificate` has 85.
- CI: fmt, clippy `-D warnings`, `cargo test --workspace`, `cargo test --workspace --all-features` on Rust 1.101.0.
- Benches (custom `harness = false` main programs): `qcc-core/benches/ir_scale.rs`, `qcc-parse/benches/{lexer_scale,parse_scale}.rs`, `qcc-opt/benches/peephole_scale.rs`, `qcc-sched/benches/schedule_scale.rs`, `qcc-format/benches/format_scale.rs`, `qcc-sim/benches/sim_scale.rs`, `qcc-certificate/benches/decode_queue.rs`.
- Historical budgets enforced in tests: `Node` 12 bytes, IR ≤64 B/gate (~25 measured), 10M gates parse/peephole/schedule budgets; M7 results (Apple Silicon release, historical — re-run locally): QASM→optimize→schedule→binary 10M nodes 4.53 s / 808 MiB; 10M-node JSON streaming 6.62 s / 861 MiB.

---

## 4. Key files map

| Path | What lives there |
|---|---|
| `README.md` | User-facing overview, CLI table, limitations, benches |
| `docs/ARCHITECTURE.md` | Full architecture/developer guide, extension points, limitations |
| `docs/decisions.md` | Design decisions **D1–D23** (read before changing conventions) |
| `crates/qcc_certificate/HANDOFF.md` | Deep certificate-crate handoff, invariants, reporting rules |
| `crates/qcc-core/src/gate.rs` | `GateKind` enum (17 gates) |
| `crates/qcc-core/src/circuit.rs` | Arena IR, `OpCode`, `Node`, `CertPolicy`, validation |
| `crates/qcc-decode/src/graph.rs` | `DecoderGraph`, `dual_lower_bound` (exact ≤16 defects), `GreedyMatchingDecoder` |
| `crates/qcc-decode/src/spacetime.rs` | `SpacetimeDecoder`, `decode_classified`, `dual_lower_bound`, `exact_class_weights`, `SpacetimeClassDistribution` |
| `crates/qcc-decode/src/css_spacetime.rs` | `CssSpacetimeDecoder` (X+Z sectors) |
| `crates/qcc-qec/src/code.rs` | `StabilizerCode` constructors incl. `hypergraph_product` |
| `crates/qcc-qec/src/noise.rs` | `NoiseModel`, `sample_faults`, statevector + stabilizer noisy runners |
| `crates/qcc_certificate/src/certificate.rs` | 48-byte `Certificate`, invariants, CRCs, fixed-point helpers |
| `crates/qcc_certificate/src/dual.rs` | `DualCertifiedDecoder` (level 1) |
| `crates/qcc_certificate/src/spacetime.rs` | `SpacetimeCertifiedDecoder` (level 1 dual + level 2 class), `CssSpacetimeCertifiedDecoder` (two-sector pair), spacetime level-3 records |
| `crates/qcc_certificate/src/harness.rs` | Level-3 intervals, `IntervalSideTable`, record sweep |
| `crates/qcc_certificate/src/fault.rs` | `FaultEvent`, `FaultSummary`, `wilson_interval` |
| `crates/qcc_certificate/src/campaign.rs` | `run_fault_campaign` |
| `crates/qcc_certificate/src/queue.rs` | `simulate_queue`, `simulate_queue_jobs` |
| `crates/qcc_certificate/src/budget.rs` | `compose_failure_budget` |
| `crates/qcc_certificate/benches/decode_queue.rs` | Measured decode service times → queue |
| `crates/qcc-cli/tests/cli.rs` | End-to-end CLI tests (temp-dir based) |

---

## 5. Conventions and invariants to preserve

- **Never rename/alter certificate semantics silently:** certificate labels trust and **never changes the correction**; schema change requires `CERT_VERSION` bump; side table has its own version (`INTERVAL_TABLE_VERSION = 1`).
- Syndrome bit `i` = 1 iff error anticommutes with stabilizer `i` (same order as `StabilizerCode`).
- A valid residual (`H c = d`) does not imply the ML class; weight-optimality does not imply class-optimality. Both are encoded in tests.
- Class bits: `2j` = X-class / logical Z of logical qubit `j`; `2j+1` = Z-class / logical X.
- Caps: exact enumeration ≤9 qubits; level-1 exact T-join ≤16 defects (`EXACT_DUAL_DEFECT_LIMIT`); class-aware spacetime ≤12 defects (`EXACT_CLASS_MATCH_LIMIT`) and ≤6 logical qubits (`MAX_CLASS_LOGICAL_QUBITS`); spacetime plain matching ≤16 defects (then greedy fallback); exact repeated-round class enumeration ≤20 edge variables (`MAX_EXACT_SPACETIME_EDGES`) and ≤6 logical qubits.
- `parent_id` on a certificate is **not** covered by record CRCs (lookup key only); syndrome/correction CRCs are.
- Guarded `if` regions are never rewritten across by a pass; decode nodes are classical fences too.
- Two-qubit matrix ordering: `2*bit_a + bit_b`; clbits little-endian; qubit `q` is bit `q` of basis index.
- Every stochastic API takes a seeded RNG; parallel output must be byte-identical to serial.
- Serialization fields are explicit little-endian; bump version on schema change; keep old readers honest.
- Any new pass needs a `Pass` impl, oracle test vs `qcc-verify`, and determinism check.
- Reporting rules (from `HANDOFF.md`): label every claim **proved**, **statistical certificate with assumptions**, or **empirical calibration**; label hardware numbers **measured**, **synthesised**, or **modelled**; record negative results; compare baselines on identical syndromes with stated seeds and shot counts.

---

## 6. Verified results and honest caveats

| Claim | Result | Label |
|---|---|---|
| Level-1 bound exact for ≤16 defects | equals brute-force min weight on all repetition(5)/(7) syndromes and sampled toric weight-≤3 syndromes; `>16` falls back to nearest-defect dual (8.5 for a 17-defect repetition(47) syndrome) | proved by T-join DP + tested |
| Suboptimal decoder detected | logical-X-augmented decoder: `BOUNDED`, primal 4, dual 1, gap 3.0 | tested |
| Toric tie-break | 4 X errors: class 1 has 5 min-weight matchings vs class 0's 1; chosen class 1, `AMBIGUOUS` | tested + empirical MC 20 → 15 failures/1000 |
| Repetition(3) measurement errors | 3/1000 failures, unchanged by class-aware decoding; no tied certificates among failures | negative empirical result |
| Circuit-level repetition(3/5/7), uniform p=0.03, rounds=4, 1000 trials | certified failures 38/15/3; plain 91/26/3; ambiguous certs 99/24/7; 1 fallback at d=7; 2889 Pauli + 1886 meas + 1429 reset faults | empirical, stabilizer-simulated uniform noise |
| Shor `[[9,1,3]]` depolarising + measurement noise | 291 → 46 failures/1000 | empirical, detector-level |
| Toric code-capacity p=0.03, L=3/5/7 | 15 / 2 / 0 failures/1000 | empirical, odd distances only |
| Host decode timing (Apple Silicon release) | plain 2 defects ~0.83–0.99 µs; certified 2 defects ~1.9–2.2 µs; certified 6 defects ~14–17 µs; toric tie ~25–30 µs; at 1 µs arrival class-aware is unstable in queue | measured wall-clock at assumed 1 GHz clock, not hardware cycles |
| Fault campaign seed 2026, repetition(5), 24 rounds | 1272 events, 579 detected, 693 silent, 381 silent-logical (24 memory + 357 interface), fault-free queue stable | empirical pipeline model |
| Composed budget | union bound of logical risk + Wilson 95% upper bound on silent-logical rate + queue timeout fraction | formula + tests; conservative, can be loose (e.g. 381/1272 silent logical gives ≈0.325 upper bound) |
| Spacetime level-1 dual | equals exact DP weight for ≤16 defects on repetition(5) data + measurement cases; 18-defect repetition(19) fallback = 9.0; weighted certificates optimal when exact | proved DP + tested |
| Two-sector CSS certificate | Shor X/Z/Y errors corrected with two valid level-2 records sharing syndrome CRC; both-sector measurement flips diagnosed; toric X-sector tie flagged ambiguous while Z sector optimal | tested |
| Exact repeated-round distribution | matches direct 256-config enumeration for repetition(3) one round; data-error slice-1 best class 1; measurement-flip syndrome best class 0; >20 edges rejected | exact enumeration + tested |
| Level-3 repeated-round record | Hoeffding intervals from exact distribution (4096 samples, alpha=0.05) → `BOUNDED` for separated best class, `AMBIGUOUS` for wrong chosen class, `UNVERIFIED` for wrong correction; coverage ≥85% over 200 trials | sampling + statistical test |

---

## 7. Known limitations / not implemented

- QASM 2 printer cannot express arbitrary `if` regions (use JSON/binary).
- Colour-code decoding is not implemented.
- All matching decoders reject hyperedge codes (Steane needs `LookupDecoder`; BB/qLDPC codes need a future BP+OSD/Relay decoder).
- `SpacetimeDecoder::decode_classified` is a degenerate minimum-weight class decoder (per-class min weight + matching multiplicity), not an exact partition-function ML decoder; single-sector only.
- `CssSpacetimeDecoder` treats X and Z sectors independently (ignores Y correlations); there is no combined two-sector certificate record yet.
- Scalable repeated-round level-3 estimates do not exist: exact repeated-round class distributions cap at 20 edge variables / 6 logical qubits (tiny instances), and there is no importance-sampling or partition-function estimator for larger repeated-round instances yet.
- A single combined two-sector certificate record does not exist: `CssSpacetimeCertifiedDecoder` returns a pair of 48-byte level-2 records (one per sector) plus the combined correction.
- Full LP/blossom dual certificates do not exist; above 16 defects the dual is the cheap nearest-defect bound and there is no branch-and-bound beyond the DP limit.
- `run_fault_campaign` injects modelled pipeline/check-level faults, not gate-level or analog bit-flip simulation of a decoder implementation.
- Composed budget is a conservative union bound, not a joint-probability/independence model; no joint shot calibration yet.
- Latency numbers are host wall-clock converted at an assumed 1 GHz clock, not hardware cycles; no FPGA interface/measurement.
- Circuit-level study is uniform-noise stabilizer simulation (no leakage, no decoded mid-circuit feedback), not a full threshold study; toric results are code-capacity.
- qcc is a research prototype v0.1.0; no standalone `LICENSE` files yet despite `MIT OR Apache-2.0` in `Cargo.toml`.

---

## 8. Suggested next steps

1. **Scalable repeated-round level-3 estimates (next):** replace the tiny exact edge-enumeration oracle with a sampling or importance-sampling estimator of repeated-round class probabilities for repetition(5/7) and toric, calibrated against the exact oracle where it applies.
2. **Large-defect level-1 scaling:** cluster/local-improvement duals or bounded branch-and-bound above 16 defects in both the code-capacity graph and the spacetime graph; test repetition(7+) and toric.
3. **Decoder speed:** class-aware spacetime decoding is allocation-heavy (2–30 µs measured); optimise before making cycle-budget claims.
4. **qLDPC / BB codes:** add hyperedge-capable BP+OSD (or Relay-style) decoder; run spacetime decoding/certificates on BB-code memory circuits.
5. **Circuit-level depth:** decoded mid-circuit feedback, leakage/reset-aware noise, circuit-level toric/Shor scaling.
6. **FPGA / hardware (optional/stretch):** only if a board and toolchain time exist; currently no hardware interface.
7. **Consolidation (F, when needed):** fold results, tables and caveats into the proposal preliminary-results section.

Keep `docs/decisions.md` (D18–D23) updated and record negative results instead of deleting them.

---

## 9. Command cheatsheet (PowerShell)

```powershell
# build + test + lint
cargo test --workspace --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo fmt --all -- --check

# examples
cargo run -q -p qcc-cli --bin qcc -- compile examples/bell.qasm --target line --qubits 2 --optimize --schedule -v
cargo run -q -p qcc-cli --bin qcc -- compile examples/teleport.qasm --format json-pretty
cargo run -q -p qcc-cli --bin qcc -- compile examples/teleport.qasm --format binary -o teleport.qcc
cargo run -q -p qcc-cli --bin qcc -- compile teleport.qcc --format qasm
cargo run -q -p qcc-cli --bin qcc -- compile examples/routing.qasm --target line --qubits 3 --keep-final-layout -v

# certificate decode points + manifest
cargo run -q -p qcc-cli --bin qcc -- compile examples/bell.qasm --certify -o bell.json --decode-deadline 250 --decode-duration 4

# focused tests
cargo test -p qcc-certificate --test circuit_noise -- --nocapture
cargo test -p qcc-certificate --test fault_campaign -- --nocapture
cargo test -p qcc-decode --test spacetime -- --nocapture
cargo test -p qcc-decode --test css_spacetime -- --nocapture
cargo test -p qcc-certificate --test spacetime_measurement_certificates -- --nocapture
cargo test -p qcc-certificate --test failure_budget -- --nocapture

# benches
cargo bench -p qcc-certificate --bench decode_queue
```

*End of handoff.*
