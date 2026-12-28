# qcc — Implementation Plan for Remaining Work

*Written 2026-12-28. Baseline: `main` at `0df8b91` (Phase D), 399 tests, CI green.*

This plan covers the remaining compiler/QEC work after Phases A–D. Each work package (WP) is sized to be one checkpoint: implementation + tests + docs + CI-green commit + annotated tag, following the existing convention. The proposal/write-up is intentionally out of scope here (handled separately).

---

## 0. Baseline and constraints

**Already implemented (do not redo):**
- Full compiler stack: QASM 2 front end/printer, lossless JSON/QCCB v1/v2 formats, arena IR, pass framework + peephole passes, synthesis (ZYZ/KAK/QSD) and native bases, target coupling maps/layout/routing/restoration/partitioning, ASAP/ALAP scheduling, statevector/stabilizer simulators, verification oracles, CLI.
- QEC stack: stabilizer codes (built-ins, CSS, hypergraph product, gross code test), logical IR, lowering/magic states, noise model and noisy statevector/stabilizer runners, lookup/greedy/spacetime/class-aware/CSS decoders.
- Certificate stack: 48-byte record + invariants + CRCs + fixed-point helpers, decode points in IR/formats/passes/CLI/simulators, levels 0–4, exact small-code classes, exact level-1 T-join bound ≤16 defects (code capacity and spacetime), two-sector CSS certificate pair, level-3 Hoeffding intervals + `IntervalSideTable`, fault-event sweep + seeded campaign, queue + per-job outcomes, composed union-bound budget, measured-latency bench/test.

**Non-negotiable invariants (from `docs/decisions.md` / `crates/qcc_certificate/HANDOFF.md`):**
- Certificates never change the correction; schema changes bump the relevant version (`CERT_VERSION`, `INTERVAL_TABLE_VERSION`, or a new container's own version).
- Syndrome convention: bit `i` = 1 iff error anticommutes with stabilizer `i`; class bits `2j` (X class) / `2j+1` (Z class).
- Guarded `if` regions and decode nodes are fences; passes are deterministic; parallel == serial bytes.
- Every stochastic API takes a seeded RNG.
- Reporting labels: proved / statistical certificate with assumptions / empirical calibration; measured / synthesised / modelled.
- Every checkpoint: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo test --workspace`, `cargo test --workspace --all-features`, docs updated (`docs/decisions.md` D25+, `docs/ARCHITECTURE.md`, `README.md`, `crates/qcc_certificate/HANDOFF.md`, `HANDOFF_NEXT_AGENT.md`, Proton Drive `CHANGES.md`), commit + push, CI green, tag.

**Known hard caps to preserve/extend deliberately:**

| Cap | Value | Where |
|---|---|---|
| Exact code-capacity Pauli enumeration | ≤9 qubits | `qcc_certificate::exact` |
| Level-1 exact T-join | ≤16 defects | `EXACT_DUAL_DEFECT_LIMIT` / `EXACT_MATCH_LIMIT` |
| Class-aware spacetime DP | ≤12 defects, ≤6 logical qubits | `EXACT_CLASS_MATCH_LIMIT`, `MAX_CLASS_LOGICAL_QUBITS` |
| Exact repeated-round enumeration | ≤20 edge variables, ≤6 logical qubits | `MAX_EXACT_SPACETIME_EDGES` |

---

## 1. Work package overview

| WP | Title | Priority | Effort (focused days) | Depends on |
|---|---|---|---|---|
| WP1 | Class-aware decoder speed + latency budget | P0 | 1–2 | — |
| WP2 | Scalable repeated-round level-3 estimates (Fourier transfer) | P0 | 2–4 | — |
| WP3 | Tighter level-1 bounds above 16 defects | P1 | 1–2 (ascent) + 3–5 (blossom, optional) | — |
| WP4 | Budget calibration and joint failure study | P1 | 1–2 | WP1 optional |
| WP5 | Certificate completeness (combined pair record, repeated-round fault campaign) | P1/P2 | 2–3 | — |
| WP6 | Circuit-level depth (mid-circuit feedback, Shor/toric circuit-level) | P2 | 4–6 | WP1 helps |
| WP7 | Hyperedge decoder for qLDPC/BB codes (BP+OSD) | P2 | 10–15 | — |
| WP8 | Hardware/FPGA cycle model + interface spec (optional) | P3 | separate | WP1, WP5 |
| WP9 | Housekeeping (licenses, Windows CI, doc sync) | P0 | 0.5 | — |

**Recommended sequence:**
1. **Stage 1 (quick wins, ~1 week):** WP9 + WP1 + WP2 → checkpoint tag `phase-e-<date>`.
2. **Stage 2 (certificate depth, ~1 week):** WP3a + WP4 + WP5 → `phase-f-<date>`.
3. **Stage 3 (realism, ~1–2 weeks):** WP6 + optional WP3b.
4. **Stage 4 (qLDPC/BB, ~2–3 weeks):** WP7.
5. **Optional:** WP8 after Stage 2/3 if a board or cycle-accurate collaboration exists.

---

## WP1 — Class-aware decoder speed and latency budget (P0)

**Problem.** `cargo bench -p qcc-certificate --bench decode_queue` on the development host measures: plain repetition(5) r=4 2 defects ≈0.83–0.99 µs; certified 2 defects ≈1.9–2.2 µs; certified 6 defects ≈14–17 µs; toric(4×4) 4-defect tie ≈25–30 µs. At a 1 GHz reference clock and 1 µs arrival, certified decoding is unstable. The path allocates per defect (Dijkstra heaps/vectors), per DP mask (`candidates` + sort), and re-checks residual/integrity redundantly.

**Design.**
1. **Precompute shortest-path tables in `SpacetimeDecoder::with_costs` (gated by caps):**
   - Plain graph: vertices `V = (rounds + 1) * num_checks + 1`; when `V ≤ PRECOMPUTE_PLAIN_VERTICES` (suggest 256), precompute all-pairs distances (`u64`) and a compact predecessor edge table (`u32` previous vertex + adjacency edge id) once. `decode_detectors` reads distances instead of running `dijkstra` per defect; reconstruction walks the predecessor table.
   - Class-aware state graph: states `S = V * 2^k`; when `S ≤ PRECOMPUTE_CLASS_STATES` (suggest 512, memory bounded ≈ S² × 12 bytes ≤ ~3 MiB), precompute all-pairs distances + predecessor state/edge once in construction. `decode_classified` takes segment distances/counts from the table. Above the cap, keep current on-demand `segment_dijkstra`.
   - Assign adjacency edge ids once; keep `Edge` reconstruction unchanged in output semantics.
2. **Reduce per-call overhead:**
   - Reuse a single scratch `candidates` buffer across DP masks; merge by class using a dense array indexed by class (size ≤ 2^6 = 64) instead of sort.
   - Avoid duplicate residual verification: `decode_classified` already verifies `residuals_match`; `SpacetimeCertifiedDecoder::decode_certified` can build the certificate directly from the verified correction (keep a debug assertion).
   - Compute `syndrome_crc` directly over slices without allocating a flattened `Vec<bool>` (add helper alongside `flatten_detector_slices`).
3. **Re-measure and report honestly:** keep `tests/measured_latency.rs` structural-only; update bench numbers; update measured claims in `README.md`, `docs/ARCHITECTURE.md`, `docs/decisions.md` (new D25), `HANDOFF.md`, `HANDOFF_NEXT_AGENT.md`.

**Files:** `crates/qcc-decode/src/spacetime.rs`, `crates/qcc-certificate/src/spacetime.rs`, `crates/qcc_certificate/benches/decode_queue.rs`, tests.

**Tests / acceptance.**
- All existing spacetime/certificate tests pass unchanged; add equivalence tests comparing precomputed-fast-path output to the fallback path (e.g., construct via a test-only cap override or compare against recomputation helper) on repetition/toric syndromes.
- Release bench targets (relative to baseline on same host; record actual numbers even if missed):
  - plain repetition(5) r=4, 2 defects: ≥3× faster (≤0.3 µs);
  - certified 2 defects: ≥3× faster (≤0.7 µs);
  - certified 6 defects: ≥5× faster (≤3 µs);
  - toric(4×4) tie: ≥5× faster (≤6 µs);
  - at 1 GHz reference/1 µs arrival, certified 2-defect queue stable with zero deadline misses.
- Document precompute memory caps and fallback behaviour.

**Risks.** Larger decoders memory blow-up → strict caps; reconstruction mismatch → exhaustive equivalence tests; benchmarking noise → report best batch and median.

---

## WP2 — Scalable repeated-round level-3 estimates (P0)

**Problem.** `SpacetimeDecoder::exact_class_weights` (Gray-code edge enumeration) scales as `2^(n·(rounds+1) + m·rounds)` and is capped at 20 edge variables, excluding repetition(5) multi-round, Shor, toric. Level-3 statistical records therefore only cover tiny repeated-round instances.

**Design — exact Fourier transfer-matrix class distribution.**
For one error type on a graphlike CSS code:
- Detector slices are `D_s = A_s ⊕ M_{s-1} ⊕ M_s` for `s = 0..=rounds`, where `A_s` is the data-error syndrome contribution in slice `s`, `M_s` is the measurement-flip vector for round `s` (`M_{-1} = M_rounds = 0`), both in `(Z2)^m` (m = detecting checks), and the total logical class is `c ∈ (Z2)^k`.
- Build slice factor `F(x, c) = P(A_s = x, class = c)` once by iterating over qubits: `F ← (1-p_data) F + p_data · shift_gq(F)` in `O(n · 2^{m+k})` where `g_q = (check incidence column, data_class[q])`.
- Measurement vector distribution `μ(x) = p_meas^{|x|}(1-p_meas)^{m-|x|}`.
- Transfer DP on group `G = (Z2)^m × (Z2)^k`: `DP_s(m_s, C) = μ(m_s) · (DP_{s-1} * F)(d_s ⊕ m_s, C)` where `*` is XOR convolution, computed with a Walsh–Hadamard transform in `O((m+k) 2^{m+k})` per slice; final `DP_rounds(0, C)` with `m = 0` gives joint class probabilities.
- New API on `SpacetimeDecoder`:
  `pub fn transfer_class_weights(&self, detector_slices: &[Vec<bool>], p_data: f64, p_meas: f64) -> Result<SpacetimeClassDistribution, DecodeError>`.
  Reuses `SpacetimeClassDistribution`. Cap: `MAX_TRANSFER_STATE_BITS = 18` (`N = 2^{m+k}` ≤ 262,144 f64 = 2 MiB per working vector); validate probabilities; reject too many state bits and zero-probability syndromes. Project slices onto detecting-check bits via existing `syndrome_index`.
- Keep `exact_class_weights` as the small-instance Gray-code oracle and use it to validate `transfer_class_weights` (agreement within 1e-12).

**Stretch (only if needed):** importance-sampling estimator for `m+k > 18` with explicit weighted confidence intervals; document as open until then.

**Files:** `crates/qcc-decode/src/spacetime.rs`, `crates/qcc-decode/src/lib.rs`, `crates/qcc-decode/tests/spacetime.rs`, `crates/qcc-certificate/tests/spacetime_measurement_certificates.rs`, docs.

**Tests / acceptance.**
- Exact agreement with Gray-code enumeration on repetition(3) rounds=1–2 for several syndromes (data error, measurement flip, empty).
- New cases: repetition(5) rounds=4, repetition(7) rounds=3, Shor X sector rounds=2, toric L=3 rounds=2 (m=8, k=2 → 1024 states): probabilities normalized, positive on expected classes, best class agrees with `decode_classified` on low-noise examples; invalid probabilities and cap exceeded rejected.
- Build a level-3 record via `spacetime_statistical_record` from a transfer distribution for repetition(7) rounds=3; validate/check integrity; status `BOUNDED` for separated best class.
- Debug test runtime target: under ~1 s total for the new tests.

**Risks.** Probability underflow for very long rounds (f64): cap documented; keep test rounds modest. FWT implementation errors: validate against brute-force enumeration and algebraic checks (sum of class weights = total syndrome probability; empty syndrome total matches product interval). Cap/state-size guard.

---

## WP3 — Tighter level-1 bounds above 16 defects (P1)

**Problem.** Above 16 defects both code-capacity and spacetime `dual_lower_bound` fall back to the loose nearest-defect dual `y_t = min(0.5·nearest_other, boundary)`.

**Stages.**
- **3a — Dual ascent (1–2 days, recommended):**
  - Start from the nearest-defect feasible vector `y_i` (satisfying `y_i + y_j ≤ d_ij`, `y_i ≤ d_iB`).
  - Deterministic coordinate-ascent sweeps in fixed defect order: `y_i ← min(d_iB, min_{j≠i}(d_ij − y_j))` (only raise; clamp `≥ current y_i`). Iterate until no change or max sweeps (`k+1`). Complexity `O(k²)` per sweep using pairwise distances already computed for the DP.
  - Applies to both `DecoderGraph::dual_lower_bound` and `SpacetimeDecoder::dual_lower_bound` for `k > 16`.
  - Add tests that compute the exact T-join by test-only subset DP for `k = 17..20` instances and assert `nearest ≤ ascent ≤ exact ≤ greedy weight`; report gap distributions on repetition(7)/repetition(19..37)/toric; accept strict improvement on at least one documented large-defect case; no change for `k ≤ 16`.
- **3b — Exact matching / blossom (optional stretch, 3–5 days):**
  - Weighted Edmonds blossom on the defect metric for arbitrary `k`, replacing the fallback with exact minimum weight; optionally extract feasible dual variables (vertex + odd-set) for proof-carrying dual bounds.
  - Alternatively bounded branch-and-bound using ascent lower bound + greedy upper bound, keeping worst-case caps.
  - Gate behind extensive property tests against test-only DP for `k ≤ 16` and random large instances, and deterministic tie-breaking.

**Files:** `crates/qcc-decode/src/graph.rs`, `crates/qcc-decode/src/spacetime.rs`, tests (`dual_bound.rs`, `spacetime.rs`, `spacetime_measurement_certificates.rs`), docs.

**Acceptance:** bound never exceeds exact minimum or any feasible correction weight; strict improvement on documented large-defect cases; deterministic; existing tests unchanged.

---

## WP4 — Budget calibration and joint failure study (P1)

**Problem.** `compose_failure_budget` is a union bound over logical risk, Wilson upper bound on silent-logical classical faults, and queue timeout fraction; it can be very conservative (campaign example ≈0.325 upper bound on 381/1272 silent-logical events) and has not been compared to observed joint failures.

**Design.**
- Add seeded joint-shot experiment (integration test plus small helper in `budget.rs`):
  - Logical failure: sample from a known logical-error model (or run repetition/Shor memory trials under a specified channel) to get shot-level logical failure indicator.
  - Classical fault: inject silent-logical faults at specified per-shot probability consistent with the campaign summary (or replay sampled campaign events).
  - Timeout: draw service times/spikes and run `simulate_queue_jobs`; mark deadline misses.
  - Joint failure indicator = any of the three; accumulate observed rate + Wilson interval over N seeded shots.
- Compare observed joint rate to `compose_failure_budget(...).total`; assert the union bound holds (with sampling-noise-safe margin); report looseness and term overlap.
- Optional API addition: `FailureBudget::slack()` / `JointFailureReport { observed_rate, observed_interval, budget }` or `calibrate` helper; document that budget remains a conservative union bound unless a joint model is supplied.
- Update docs with a calibration table (seeds, trials, terms, observed rate, ratio).

**Files:** `crates/qcc_certificate/src/budget.rs` (optional helpers), `crates/qcc_certificate/tests/budget_calibration.rs` (new), docs.

**Acceptance:** deterministic for seed; observed joint rate ≤ union bound across the reported configurations; quantified looseness; no claim of joint-probability optimality beyond evidence.

---

## WP5 — Certificate completeness (P1/P2)

**5a — Combined two-sector certificate container (0.5–1 day).**
- Add a versioned container (not a change to the 48-byte `Certificate`): e.g. `CssCertificatePair { x: Certificate, z: Certificate }` with explicit little-endian serialization: magic `QCCP` (4), version u8 = 1, reserved 3 bytes, then 48-byte x record, 48-byte z record (100 bytes total).
- `validate(deadline)`, `check_integrity(detector_slices, x_correction, z_correction)`, and convenience accessor from `CssSpacetimeCertifiedDecoder::decode_certified` (e.g., `decision.certificate_pair()`), plus `to_le_bytes`/`from_le_bytes` with structural validation (flags, level/status, CRC matching both sector corrections and shared flattened syndrome).
- Tests: round-trip on Shor X/Z/Y decisions, corruption at every byte rejected (or classified), mismatch between records/sectors rejected, no change to `CERT_VERSION`.

**5b — Repeated-round level-4 fault campaign (1–2 days).**
- Add `run_spacetime_fault_campaign` (new function in `campaign.rs` or module) targeting the spacetime certified decoder pipeline on repetition(3) small slices (edges ≤20 to use exact oracle) and/or synthetic slices:
  - Inject per class: Memory (decision-register class flip → silent logical), Measurement-buffer/Memory (flip one slice bit before decode → detected by residual/CRC), Message (corrupted link correction → detected), StaleData (previous round's slices/certificate → detected unless equal), Control (dropped commit → detected unless already identity), Timeout (spike through `simulate_queue_jobs`), Interface (48-byte record sweep per sector, classified as Interface).
  - Reuse `FaultEvent`, `FaultSummary`, `FaultCampaignConfig/Report` shapes; compute detection/impact from actual checks (`residuals_match`, `check_integrity`, class comparison).
  - Tests: seed determinism, all 6 classes present, timestamps/IDs monotone, serialization round trip, Wilson intervals, spurious logical impossible where checks reject.

**5c — Optional: sample-count level-3 helper.**
- Add `intervals_from_counts(counts, alpha)` for empirical shot samples (Hoeffding intervals from observed class counts) to complement `sampled_interval_certificate`; tests + docs.

**Files:** `crates/qcc_certificate/src/campaign.rs`, `src/spacetime.rs` / new `src/css_pair.rs`, `src/harness.rs`, tests, docs.

---

## WP6 — Circuit-level depth (P2, 4–6 days)

**6a — Decoded mid-circuit feedback (2–3 days).**
- Build repetition memory circuits where each `decode` node invokes a controller that decodes the partial detector history and returns actual Pauli correction gates (not accounting-only); verify with statevector and stabilizer simulators (noise-free and noisy) that logical failure is suppressed; compare with accounting-only.
- Ensure corrections are fault-free (`run_noisy_stabilizer_segment_with`) and deterministic; check decode-duration scheduling still works.
- Tests: deterministic seed; correction applied only on data qubits; parity checks; controller policy variants (always commit, cert-gated).

**6b — Circuit-level Shor/toric scaling (2–3 days).**
- Generic CSS memory-circuit builder from a `StabilizerCode`: ancillas per check, reset, X/Z check CNOTs (orientation per CSS type), measurement, decode nodes; state prep via `qcc_qec::lower` on `LogicalCircuit::prep_z/prep_x` or direct encoding; final logical readout via lowered logical measurement or transversal decision.
- Run with `NoiseModel::uniform(p)` on the noisy stabilizer runner; decode X sector (repetition/Shor/toric) and both sectors (Shor/toric via certified CSS pair where check counts fit caps); report failure-rate curves vs baseline/unprotected across a small p grid, seeded, with CI-sized trial counts.
- Tests/acceptance: seeded, threshold-like suppression (certified failures < baseline), correct syndrome convention, runtime bounded (< few seconds debug).

**6c — Noise-model extensions (optional/research).**
- Erasure/flagged-leakage surrogate (classical erasure flags) or idle/crosstalk noise; true leakage to a third level is out of scope for the qubit stabilizer/statevector simulators and should be a documented research spike.

---

## WP7 — Hyperedge decoder for qLDPC/BB codes (P2, 10–15 days)

**Goal.** Decode general CSS/stabilizer codes that matching rejects (Steane, BB codes, gross `[[144,12,12]]`), and support spacetime/detector-error-model decoding later.

**Phases.**
1. **BP+OSD core** (`qcc-decode/src/bp_osd.rs`): min-sum belief propagation on a binary parity-check matrix (detectors × error mechanisms), with normalization/schedule parameters; when BP leaves a syndrome residual, run OSD-0: rank columns by posterior LLR reliability, Gaussian-eliminate over GF(2), solve for the most reliable independent set. Deterministic tie-breaking; optional OSD combination sweep later.
2. **Code-capacity decoder:** construct from `StabilizerCode` CSS matrices (`x_stabilizers`/`z_stabilizers` support rows → Hx/Hz) and decode full syndromes sector-wise, returning a Pauli correction (combined X/Z like `GreedyMatchingDecoder`).
3. **Tests:** Steane `[[7,1,3]]` single-error correction and low-weight Monte Carlo; `[[4,2,2]]`; Shor sanity; gross code `[[144,12,12]]` (reuse builder from `crates/qcc-qec/tests/gross_code.rs`; move/shared helper if needed) single-error and sampled low-weight checks; determinism.
4. **Detector-error-model + repeated rounds:** build phenomenological/circuit-level DEM (error mechanisms → detector toggles + observable flips) from a code + noise schedule; run BP+OSD over repeated-round detectors; compare with matching decoders on repetition/Shor/toric.
5. **Certificates + experiments:** BP+OSD wrapper emitting candidate certificate levels (e.g., posterior/soft class margin as an empirical/level-3-style record, honest about assumptions; exact small-instance validation via `CertifiedDecoder` on Steane ≤9 qubits); BB-code memory experiment at small shot counts; runtime benchmarks.
6. **Caps/CI:** keep debug tests small (single/low-weight syndromes; gross code may need `#[ignore]` or release-only bench if slow); document determinant/OSD complexity.

**Acceptance:** decodes hyperedge codes with valid syndrome residual and deterministic behaviour; beats trivial baselines on sampled low-weight noise; CI runtime budget respected; clearly documented as approximate (BP+OSD is not maximum-likelihood).

---

## WP8 — Hardware/FPGA cycle model + interface spec (P3, optional)

- Deliverable: cycle-accurate software model in Rust of the decode-point/certificate interface (CRC32 over syndrome/correction, record validation, DP/matching service costs as parameterized cycle counts) and a hardware interface spec (fields, handshake, deadlines).
- Feed modelled cycles into `simulate_queue` and compare against WP1's optimised host wall-clock converted at the assumed clock.
- Real FPGA synthesis/board measurements remain outside this repo unless a board/toolchain collaboration exists; label any numbers measured vs modelled.

---

## WP9 — Housekeeping / CI / docs (P0, 0.5 day)

- Add `LICENSE-MIT` and `LICENSE-APACHE` files matching `Cargo.toml`; add a license section to `README.md` (currently missing standalone files).
- Add a `windows-latest` CI job (`cargo test --workspace` at minimum; optionally fmt/clippy/all-features) to validate the Windows handoff assumptions.
- Decide canonical location for the change summary: either commit `CHANGES.md` to the repo or keep it Proton-Drive-only; keep both in sync after each phase.
- Update `HANDOFF_NEXT_AGENT.md`, `crates/qcc_certificate/HANDOFF.md`, Proton Drive `CHANGES.md` at every checkpoint.

---

## Cross-cutting delivery checklist (per WP)

1. Design note appended to `docs/decisions.md` (next D-number) with decision, why, obligations.
2. Unit + integration tests (seeded determinism, property/oracle tests, error paths).
3. `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo test --workspace`, `cargo test --workspace --all-features`.
4. Benchmarks for any hot-path change (`decode_queue`); report host-specific numbers with labels.
5. Update `README.md`, `docs/ARCHITECTURE.md`, `crates/qcc_certificate/HANDOFF.md`, `HANDOFF_NEXT_AGENT.md`, Proton Drive `CHANGES.md`.
6. Commit with a clear message, push `main`, confirm CI green, add annotated tag `phase-<letter>-<date>`.

## Definition of done for the remaining roadmap

- WP1 + WP2 + WP9: a checked-in, fast class-aware spacetime decoder and scalable exact repeated-round level-3 distributions with measured latency fitting the 1 µs queue budget (or an honest documented miss).
- WP3a + WP4 + WP5: tighter certified bounds above 16 defects, a calibrated budget study, a serialized two-sector certificate container, and a repeated-round fault campaign.
- WP6: circuit-level mid-circuit feedback and Shor/toric scaling curves.
- WP7: BP+OSD decoding of hyperedge/BB codes with tests and certificates.
- Everything recorded with consistent evidence labels and reproducible seeded commands.
