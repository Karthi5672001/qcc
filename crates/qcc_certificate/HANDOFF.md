# Certificate Agent Handoff

**Purpose:** give an agent everything needed to continue the certificate-carrying decoder work in the qcc compiler without re-deriving it from session history.

**Status:** certificate levels 0-4 have working implementations and tests: record/invariants/CRCs (level 0/2), dual-bound records (level 1), statistical interval records (level 3), fault-event records (level 4). Certificate decode points are wired through the compiler and simulators: a `DECODE` IR opcode with a `CertPolicy` side table, JSON and binary v2 formats, routing/lowering/scheduling support, a CLI `--certify` manifest, and `DecodeHandler` callbacks in the statevector, stabilizer and noisy runners (`docs/decisions.md` D19). Program-driven controller experiments live in `tests/program_controller.rs` (single-shot) and `tests/repeated_round.rs` (repeated-round memory with per-round decode points). Production streaming, FPGA work, measurement-error-aware certificates and the composed decoder-failure budget do **not** exist. The level-1 dual is the nearest-defect matching dual (not full LP); level-3 records use sampled class intervals only; level-4 conversion is from the record bit-flip sweep. `qcc-decode::SpacetimeDecoder` handles measurement errors in repeated rounds, its class-aware mode (`decode_classified`) tracks per-class minimum weight and matching multiplicity, and `src/spacetime.rs` wraps it in a level-2 class certificate (`SpacetimeCertifiedDecoder`). `qcc-decode::CssSpacetimeDecoder` adds combined X/Z decoding for graphlike CSS codes under depolarising noise. The stabilizer simulator now has a real-noise runner (`qcc_qec::noise::run_noisy_stabilizer_segment_with`), used by `tests/circuit_noise.rs` for circuit-level repetition(3/5/7) scaling with certificates. `queue.rs` models decode backlog, and `benches/decode_queue.rs` feeds measured wall-clock decode service times (at an assumed 1 GHz clock) into it.

**Repo:** `/Users/karthi/qcc` (Rust workspace, `main` branch).
**Crate:** `crates/qcc_certificate`, package name `qcc-certificate`.

---

## 1. Build and test

```sh
cd /Users/karthi/qcc
cargo test -p qcc-certificate                 # 66 tests (unit + controller, repeated-round, measurement-error, spacetime certificate, circuit-noise, measured-latency, dual, statistical, fault, queue tests)
cargo test --workspace --all-features        # 375 tests at handoff
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo fmt --all -- --check
```

Dependencies: `qcc-core`, `qcc-qec`, `qcc-decode`, and `rand` (regular); `qcc-sim` and `rand_chacha` are dev-dependencies. There are no external decoder or linear-algebra crates.

The Rust toolchain is pinned to 1.101.0 in `rust-toolchain.toml` and in CI.

---

## 2. What exists

All paths relative to `crates/qcc_certificate/`.

### `src/certificate.rs` — the 48-byte hot record

- `Certificate` (`repr(C)`, exactly 48 bytes; `CERT_SIZE`): `version, level, status, decoder_id, flags u16, latency_cycles u16, block_id, round_id, primal_cost i32, dual_bound i32, class_margin i32, confidence u16, ess u16, model_id, syndrome_crc, correction_crc, parent_id`.
- Explicit little-endian `to_le_bytes` / `from_le_bytes` (field offsets are asserted in tests; never use `transmute`).
- Levels: `LEVEL_RESIDUAL..LEVEL_FAULT` (0–4). Statuses: `STATUS_UNVERIFIED, OK, OPTIMAL, BOUNDED, AMBIGUOUS, TIMEOUT, FAULT`.
- Flags in `flags::*` (11 defined bits), `KNOWN_FLAGS`.
- `Certificate::validate(deadline_cycles)` enforces: supported version; known level/status/flags; `primal_cost >= dual_bound` unless `GAP_SATURATED` or `STATUS_FAULT`; `STATUS_OPTIMAL` implies zero gap and `RESIDUAL_OK`; `confidence == 0` below level 3; `latency_cycles <= deadline` unless `STATUS_TIMEOUT`.
- `Certificate::check_integrity(syndrome, correction)` checks the stored CRCs against `syndrome_crc` / `correction_crc`.
- Fixed point: `q16_16` / `from_q16_16` (signed), `q0_16` / `from_q0_16` (unsigned, clamped to `[0,1]`). CRC-32 is the IEEE polynomial (`crc32`, known vector `"123456789" -> 0xCBF43926`).

### `src/exact.rs` — exact class certification

- `PauliChannel { p_x, p_y, p_z }` per qubit (i.i.d.), `validate`, `model_id` (CRC of the bit patterns).
- `logical_class(code, error) -> u32`: bit `2j` set iff the error anticommutes with logical Z of qubit `j`; bit `2j+1` iff it anticommutes with logical X.
- `exact_class_weights(code, syndrome, channel) -> ExactSummary`: enumerates all `4^n` Pauli errors (only for `n <= MAX_EXACT_QUBITS = 9`) and accumulates exact class probabilities. Returns `class_weights`, `best_class`, `second_class`, `margin = ln(P_best/P_second)`, and total syndrome probability.
- `CertifiedDecoder<D: Decoder>`: wraps any `qcc_decode::Decoder`; `decode_certified(syndrome, deadline)` returns `(correction, certificate)` where the correction is unchanged and the certificate is level 2, `STATUS_OPTIMAL` if the correction's class is the exact ML class, otherwise `STATUS_AMBIGUOUS` with `CLASS_AMBIGUOUS`. `primal_cost = -ln P(correction class)`, `dual_bound = -ln P(best class)`.

### `src/harness.rs` — certificate simulation

- `sampled_interval_certificate(weights, samples, alpha, rng)`: multinomial draws plus Hoeffding intervals; `IntervalCertificate::covers`, `to_certificate(model_id)` (level 3 record with confidence, `ess`, width as margin).
- `coverage_experiment(weights, samples, alpha, trials, rng) -> CoverageReport`: measures how often true class probabilities are covered; width shrinks with samples.
- `record_fault_sweep(cert, syndrome, correction, deadline) -> FaultSweep`: flips bit 0 of every byte of the serialized record and classifies each as `FaultClass::Detected` or `Silent`. `silent_offsets()` reports the unprotected bytes. Known silent case: clearing `RESIDUAL_OK` on a non-optimal record.

`src/lib.rs` re-exports the public API.

### `src/manifest.rs` — manifest parser

- `parse_manifest(json) -> Result<CertManifest, String>` reads the sidecar written by `qcc compile --certify` (`cert_schema` 1, `decode_points` array with `node_index`, `qubits`, and the `CertPolicy` fields). Schema-specific, no JSON dependency; rejects unsupported schema and malformed fields.

### `src/dual.rs` — level-1 dual bounds

- `DualCertifiedDecoder<D>` wraps a graphlike CSS decoder and emits a `LEVEL_DUAL` record from `DecoderGraph::dual_lower_bound` (nearest-defect dual of the matching relaxation). Costs are weight units; `primal_cost` = correction weight, `dual_bound` = lower bound, `gap = primal - dual`; `OPTIMAL` iff gap zero and residual ok, else `BOUNDED`.

### `src/spacetime.rs` — level-2 spacetime class certificates

- `SpacetimeCertifiedDecoder::new(code, error_type, rounds, data_costs, meas_cost, decoder_id)` wraps `qcc_decode::SpacetimeDecoder::decode_classified`. `decode_certified(detector_slices, deadline)` returns `(ClassifiedSpacetimeCorrection, Certificate)`: `LEVEL_CLASS`, `primal_cost = dual_bound` = chosen-class minimum weight (weight units), `class_margin` = second weight - best weight (zero on a tie), `OPTIMAL` for a strict minimum-weight class with valid residual, `AMBIGUOUS` + `CLASS_AMBIGUOUS` when the weight is tied and multiplicity or class id decided, `UNVERIFIED` on residual mismatch. `model_id` is a CRC of error type, rounds and costs; `syndrome_crc` covers `flatten_detector_slices` (row-major over detector slices); `correction_crc` covers the total data correction.

### `src/fault.rs` — level-4 fault events

- 32-byte `FaultEvent` (`event_id`, `round_id`, `fault_class`, `location`, `detection`, `impact`, `latency_delta`, `reserved`, `gap_before`, `gap_after`, `syndrome_crc`), explicit LE round trip, enums `FaultClass` (Memory, Message, StaleData, Control, Timeout, Interface), `FaultDetection` (Detected, Silent), `FaultImpact` (None, Corrected, Logical), `fault_events_from_record_sweep`, `FaultSummary` with `wilson_interval`.

### `src/queue.rs` — decode queue

- `simulate_queue(service_cycles, QueueConfig)`: deterministic FIFO queue with arrival interval, parallel servers, deadline; `QueueReport` with makespan, max backlog, wait/latency percentiles, deadline misses, stability. Service cycles can be modelled certificate costs or measured wall-clock decoder times (`benches/decode_queue.rs`: batches timed with `Instant`, converted at an assumed 1 GHz clock).

### `src/harness.rs` — level-3 records

- `IntervalCertificate::best_class`, `margin_lower_bound`; `interval_certificate_record(code, intervals, chosen_class, syndrome, correction, model_id, deadline)` builds a validated CRC-bound `LEVEL_RELIABILITY` record (`BOUNDED` when the chosen class is the separated best, `AMBIGUOUS` otherwise, `UNVERIFIED` on residual mismatch).

### Controller experiments (tests)

- `tests/controller.rs`: host-loop segmented encode/readout experiment with `CertPolicy`-like enum (`AlwaysCommit`, `CertGated`, `AbortOnAmbiguous`, `DeadlineAware`), simulated latency cost, and a toy `decode`-node handler.
- `tests/program_controller.rs`: program-driven loop on a hand-built three-qubit repetition memory circuit with a `decode` node; `CertController` implements `DecodeHandler`, calls `CertifiedDecoder`, reads status/gap, and commits, escalates or flags.
- `tests/measurement_errors.rs`: repeated-round circuit with ancilla pre-measurement flips; `SpacetimeController` (decoder in `qcc-decode::SpacetimeDecoder`) vs `CertifiedSpacetimeController` (class-aware `SpacetimeCertifiedDecoder`, level-2 certificate) vs `SpatialController` vs unprotected. 1000 trials at p_data=0.01, p_meas=0.05: 38 unprotected vs 27 spatial vs 3 spacetime vs 3 class-aware failures; none of the failing shots had an ambiguous (weight-tied) certificate, so the residual is a min-weight/model failure, not a degeneracy tie. The improvement from multiplicity tie-breaking is shown on the 4x4 toric Monte Carlo in `qcc-decode/tests/spacetime.rs` (20 plain vs 15 class-aware failures per 1000 trials, 33 ties, 21 corrections changed, 5 >12-defect fallbacks).
- `tests/spacetime_certificate.rs`: repetition data/measurement errors get `OPTIMAL` level-2 certificates with checked CRCs and margins; 4x4 toric equal-weight degeneracy (5 vs 1 matchings) is `AMBIGUOUS` with `CLASS_AMBIGUOUS` and zero margin; unique toric class is `OPTIMAL` with a positive margin; `model_id` determinism and cost/round/hyperedge rejection.
- `tests/circuit_noise.rs`: circuit-level repetition memories under real `NoiseModel::uniform(0.03)` faults (2q depolarising CNOTs, measurement flips, reset flips) on the noisy stabilizer runner. 1000 trials per distance, rounds=4: certified failures 38 (d=3), 15 (d=5), 3 (d=7); plain spacetime 91/26/3; ambiguous certificates 99/24/7; 1 >12-defect fallback at d=7. A noiseless control is `OPTIMAL` with zero faults. The uncorrected readout baseline (84/85/87) is dominated by data-readout flips and is not distance-protected.
- `tests/measured_latency.rs`: times real plain and certified spacetime decodes on repetition(5) 2-defect slices, converts to cycles at an assumed 1 GHz clock, feeds `simulate_queue`, and checks queue accounting identities (mean service, latency = wait + service, stability). Structural assertions only, so CI timing noise cannot flake it.
- `tests/repeated_round.rs`: repeated-round memory experiment. Generic CSS Z-check syndrome-extraction circuit with one ancilla per check and a `decode` node per round; `RoundController` reconstructs the current syndrome as the cumulative XOR of `detection_events` over the round history, decodes with `CertifiedDecoder<GreedyMatchingDecoder>` (repetition) or `CertifiedDecoder<LookupDecoder>` (Steane), writes the modelled latency into `Certificate.latency_cycles`, and commits / escalates / aborts / flags `STATUS_TIMEOUT`. Covers GreedyMatchingDecoder through `CertifiedDecoder`, per-round latency, timeout and escalation, and a 1000-trial data-X-error suppression test.

### How correctness is established

- Unit tests: byte layout and round-trip, every invariant violation, CRC corruption detection, fixed-point round-trips, exact distribution normalization and ML peak, a deliberately wrong-class decoder that is flagged, coverage/width/determinism, fault-sweep classification, and manifest parsing.
- Compiler-side tests: decode-node round-trips through JSON/binary v2, peephole fence, `DecodePlan` analysis, routing/lowering preservation, scheduler decode cost, CLI `--certify` manifest consistency, and simulator callback behaviour.
- The workspace oracle tests (`qcc-verify`) underpin the code constructions the certificate uses.

---

## 3. Conventions and invariants to preserve

- The certificate **never changes the correction**. Escalation may, but the certificate only labels trust.
- Syndrome bit `i` = 1 iff the error anticommutes with stabilizer generator `i` (same order as `qcc_qec::StabilizerCode`).
- A valid residual (`H c = d`) does not imply the ML class, and weight-optimality does not imply class-optimality (degeneracy). Both are encoded in tests.
- Class bits: `2j` = X-class of logical `j`, `2j+1` = Z-class.
- Exact enumeration is capped at 9 qubits; keep the cap explicit.
- Serialization is field-by-field little-endian; a schema change must bump `CERT_VERSION`.
- Determinism: every stochastic API takes a seeded RNG.

---

## 4. What does *not* exist (do not claim otherwise)

- Full LP/blossom dual bounds: the level-1 dual is the cheap nearest-defect matching dual.
- Per-class interval side tables for level-3 records (the 48-byte record stores only a conservative margin bound, confidence and ESS).
- Measurement-error-aware level-1/3 certificates: the spacetime wrapper emits a level-2 class record only; there is no level-1 dual or level-3 statistical record over time, and repeated-round experiments still use idealised extraction.
- Exact partition-function maximum-likelihood spacetime decoding: `decode_classified` is a degenerate minimum-weight class decoder (per-class minimum weight and matching multiplicity), capped at 6 logical qubits and 12 defects.
- Production streaming / windowed decoding; the repeated-round tests use idealised extraction (data X errors plus ancilla measurement flips, final readout perfect).
- Hardware latency: `latency_cycles` in controller tests is a deterministic cost model. The `decode_queue` bench and `measured_latency` test time real decodes on one host and convert at an assumed 1 GHz clock, but these are host wall-clock numbers (allocation-heavy, unoptimised), not hardware cycles; there is no FPGA or cycle-accurate interface.
- Circuit-level threshold claims: `tests/circuit_noise.rs` is a uniform-noise stabilizer simulation (no leakage, no decoded mid-circuit feedback); toric results are code-capacity Monte Carlo (L=3/5/7, 15/2/0 failures per 1000 trials at p=0.03), not a circuit-level toric threshold.
- Combined CSS certificates: `CssSpacetimeDecoder` decodes X and Z sectors independently and the certificate wrapper covers single-sector class-aware decisions; there is no combined two-sector certificate record yet.

Open questions that must stay hypotheses with gates, not premises: whether a matching dual gap predicts logical failure at useful AUC; whether class-interval composition is practical on BB codes; whether the certificate fits the cycle budget; whether decoder hardware faults matter at realistic upset rates; whether reliability intervals are non-vacuous.

---

## 5. Suggested next steps

1. **Tighter level-1 dual and scaling (next, Phase B):** replace the greedy fallback above 16 defects with cluster decomposition or branch-and-bound using the dual bound; tighten the dual with blossom/odd-set variables; test on repetition(5/7) and toric codes.
2. **Level-3 side table and level-4 campaigns (Phase B):** per-class interval side record keyed by `parent_id`; seeded decoder-state fault injection (matching state, messages, stale data, timeouts from the queue) producing `FaultEvent` logs and Wilson intervals; then compose the decoder-failure budget with the queue.
3. **Measurement-error-aware level-1/3 certificates:** extend spacetime decisions beyond the level-2 class wrapper to level-1 dual and level-3 statistical records, including a two-sector CSS certificate and per-class classes for both X and Z sectors.
4. **Decoder speed and BB codes:** the measured-latency bench shows class-aware spacetime decode at ~2-30 us per call (allocation-heavy Dijkstra); optimise the class-aware DP (integer/graph reuse, avoid per-call allocation) before making cycle-budget claims, then add a hyperedge-capable BP/OSD decoder for BB codes.
5. **Circuit-level depth:** add decoded mid-circuit feedback, leakage/reset-aware noise, and circuit-level toric/Shor scaling studies. Keep `docs/decisions.md` (D18-D22) updated, and record negative results.

---

## 6. Reporting rules

- Label every claim **proved**, **statistical certificate with assumptions**, or **empirical calibration**.
- Label hardware numbers **measured**, **synthesised**, or **modelled**.
- Record negative results.
- Compare baselines on identical syndromes with stated seeds and shot counts.
