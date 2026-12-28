# Design decisions

Decisions that later milestones depend on. Each entry records the choice, why
it was made, and the obligations it creates. Criteria, in priority order:
(1) correctness and QEC, (2) compilation speed at large scale (10M gates,
many qubits), (3) support for multiple architectures.

## D1. Classical control is `IF ... END_IF` brackets plus a condition side-table

**Decision.** `Circuit` stores conditionals as an `OpCode::IF` marker, the
guarded nodes, and an `OpCode::END_IF` marker. `IF` nodes hold an index into
`Circuit::conditions: Vec<Condition>`, where `Condition { offset, width, value }`
describes a clbit range and the expected unsigned value. Regions can nest.

**Why.** QASM `if` guards a whole quoted operation, which can lower to many
nodes (broadcast, alias or user-gate expansion). Brackets represent that extent
explicitly and validate pairing; they add zero bytes per node when unused and
emit naturally in the streaming parser. Per-node condition fields break the
memory budget; body-length fields need patching after emission.

**Obligations.** Every pass that rewrites nodes must respect guard boundaries
(see D4/D6 and `WireIndex` in `qcc-pass`). Conditions generalize to richer
classical expressions and nested blocks for QASM 3 / dynamic circuits.

## D2. Classical register values are little-endian (`c[0]` = least significant bit)

**Decision.** The integer value of a register is `sum(c[i] * 2^i)`.

**Why.** Matches QASM 2, Qiskit, and the IR's own qubit/clbit indexing (index
`i` has weight `2^i` in the statevector). One shared implementation,
`qcc_sim::condition_holds`, is used by both simulators.

**Obligations.** Any hardware format with MSB-first bit numbering converts at
the target boundary, never in the IR.

## D3. Condition values that do not fit the register are rejected

**Decision.** `if (c == N)` is a compile error when `N >= 2^width` (for
`width < 64`).

**Why.** Such a branch can never execute; failing at the exact token is better
than silently emitting dead code. Correctness-first.

## D4. User-defined QASM 2 gates are inlined at call sites

**Decision.** `gate` declarations are macros: every call expands to native gates
(and `barrier`s) at lowering. Bodies may call built-ins and earlier-declared
gates only (recursion is impossible by construction). Nesting depth is capped
at 32 and the expansion size of one call at 1,000,000 native nodes.

**Why.** QASM 2 defines gates as macros. Inlining keeps the IR free of
call/return semantics. Depth and size caps keep pathological declarations from
overflowing the stack or memory.

**Obligations.** QEC-level logical operations and protocols must be
**first-class IR operations**, never inlined QASM macros (see D5/D6). Gate
reuse at the target level (calibrations, pulse templates) belongs in the
target layer (M4).

## D5. `opaque` declarations parse, calls are rejected

**Decision.** `opaque name(params) qargs;` is accepted. Any call (top level,
inside a gate body, or under `if`) is an error: there is no body to lower.

**Why.** Silently dropping an operation would produce a wrong circuit. The
declaration table is the natural hook for hardware-specific gates.

**Obligation (M4).** Target backends may bind opaque names to device-native
operations or calibrations; until then, calls fail at the call site.

## D6. The QASM 2 printer is strict; lossless output is the primary path

**Decision.** `write_qasm` prints an `if` region only when QASM 2 can express
it: condition covers the whole flattened register `c` and the region is exactly
one native gate, measure, or reset. Everything else returns
`io::ErrorKind::InvalidData`.

**Why.** Emitting several `if` lines changes semantics (the condition would be
re-evaluated between nodes). Refusing is the only correctness-preserving
option for the legacy format.

**Obligation (M6).** Add a lossless machine-readable serialization (JSON or
binary) as the primary output for dynamic and QEC circuits; keep QASM 2 as a
convenience format for static and simple dynamic programs. Do not invest in
stretching QASM 2.

## D7. Synthesis accepts simulator/little-endian matrices; internals use kron ordering

**Decision.** The public `qcc-synth` entry points (`synthesize_unitary`,
`synthesize_to_circuit`) accept a row-major `2^n x 2^n` matrix in the
simulator's little-endian convention relative to the `qubits` slice:
`qubits[0]` is the least significant basis bit (matching
`qcc_verify::unitary_matrix`). Synthesis bit-reverses rows and columns at the
boundary into the kron convention used by `qcc_core::gate_matrix` (logical qubit
0 is the MSB), runs KAK for two qubits and Quantum Shannon Decomposition with a
KAK base case for larger blocks, and emits logical qubit `l` onto physical
`qubits[l]`. The lower-level `kak_decompose` documents and uses the kron
convention directly.

**Why.** Callers can take a matrix straight from the verification oracle and
get a circuit back without silently transposing qubit order. KAK is optimal in
CX count for every two-qubit block; QSD gives a self-contained recursive
`n`-qubit construction built only on the in-crate linear algebra.

**Obligations.** Future synthesis seams (M4 target-aware resynthesis, M8 logical
blocks) must cross this boundary in one place and test with
`qcc_verify::unitary_matrix`. `qcc-synth` must stay free of external quantum
SDK and external linear-algebra dependencies; native-basis lowering is separate
from synthesis so the same unitary block can target different hardware bases.

## D8. Targets own coupling + native basis; routing restores layout around guarded regions

**Decision.** `qcc-target` represents a hardware target as an undirected
`CouplingMap` plus a `qcc_synth::NativeBasis`. `transpile` runs three stages in
order: initial layout (`Trivial`, deterministic `Greedy`, or `Fixed`), routing
(`route`: deterministic BFS shortest path; for a non-adjacent two-qubit gate
the first logical operand is moved along the path by SWAPs on graph edges
until the operands are adjacent), then native-basis lowering. Measurements,
resets, and barriers map to the current physical location of their logical
qubits. Inside `if ... endif` regions, inserted SWAPs are conditional, so
routing records the SWAPs made directly in that region (excluding nested
regions, which restore themselves) and emits the same edge SWAPs in reverse
order before `endif`. The physical layout after `endif` is therefore identical
whether the branch executes or not.

**Why.** Treating coupling and native gates as one target keeps transpilation
correctness checkable with `Target::validate_circuit`. The reverse-SWAP guard
rule is the minimal way to route arbitrary conditional two-qubit gates without
changing the static layout seen by subsequent unconditional gates; it avoids
restricting conditional regions to already-adjacent gates.

**Obligations.** Routing SWAPs on edges remain valid when native lowering
expands `swap` into `Cx`/`Cz` on the same pair. Future M5 scheduling must treat
the conditional SWAPs as part of the guarded region, and M7 may replace the
baseline shortest-path router with lookahead/SABRE-style routing behind the
same `route`/`transpile` API and oracle tests. Disconnected interaction graphs
fail explicitly with `MapError::NoRoute` rather than silently producing an
invalid circuit.

## D9. Scheduler semantics: wire order + classical/guard constraints, synchronous barriers

**Decision.** `qcc-sched` computes ASAP and ALAP start/end times over the
existing circuit arena without rewriting it. A `TimingModel` gives per-gate-kind
durations plus measurement and reset durations; barriers, `if`, and `endif`
take zero time. Operations on a shared qubit are serialized in program order.
Accesses to a clbit (a measurement write or an `if` condition read) are
serialized in program order: a measurement makes its clbit available at its end
time, and a condition evaluation waits for every condition clbit and marks
those clbits read-through at that instant. A nested guard inherits the latest
bound of all enclosing guards. A barrier on a set of qubits waits for every
covered qubit and releases all of them at the same time; uncovered qubits are
unaffected. ALAP latest starts are computed backward from the ASAP makespan,
yielding non-negative slack for timed operations and barriers/`if` markers;
`endif` markers are metadata and carry zero slack.

**Why.** Using program-order wire/clbit serialization and conservative
worst-case guard bounds keeps schedules valid for dynamic/QEC circuits without
building an explicit dependency graph, so the scheduler stays O(circuit size)
and reaches 10M nodes in under 0.1 s in release mode. Synchronous barriers
respect the compiler-fence contract and match the M2 `WireIndex` fence model.

**Obligations.** Any future pass that reorders operations across barriers or
classical control must preserve these constraints; M6 output may serialize the
schedule alongside the circuit, and M7 may add explicit dependency-graph or
resource-constrained scheduling behind the same `Schedule`/`TimingModel` API.

## D10. Lossless JSON/binary are the primary backends; QASM 2 stays strict; CLI restores layout by default

**Decision.** `qcc-format` defines two versioned lossless encodings covering every
IR node and condition. JSON (`format: "qcc.circuit"`, `version: 1`) uses a
canonical node schema with compact and pretty emitters and Rust's shortest
round-tripping `f64` formatting; it rejects non-finite parameters because JSON
has no NaN/Infinity literal. Binary (`magic "QCCB"`, `version: 1`) is a
compact little-endian tagged node stream whose parameters are raw IEEE-754
bits, preserving every value (including NaN and `-0.0`). Decoders rebuild only
through the public `Circuit` builder methods and finish with
`Circuit::validate`, so malformed inputs become `FormatError`s rather than
invalid circuits.

The `qcc` CLI (`qcc-cli`) accepts QASM 2, JSON, or binary with auto-detection,
optionally runs peephole optimization, target layout/routing/native lowering,
and an ASAP/ALAP schedule report, and can emit QASM 2, compact/pretty JSON, or
binary. For standalone target compilation, routing's final layout is restored
to the initial physical layout by appending SWAP gates on coupling edges (using
a deterministic spanning-forest token-restoration pass in `qcc-target`);
`--keep-final-layout` keeps the router's output without restoration and reports
the final layout in verbose output. The QASM 2 backend remains strict per D6:
unprintable guarded regions return an error directing users to lossless JSON or
binary.

**Why.** This fulfils D6's M6 obligation and makes dynamic/QEC circuits
round-trippable without QASM 2 limitations. Restoring the initial layout by
default makes a standalone compiled circuit's logical ordering match its input
(important for QASM output, which has no layout metadata), while keeping the
fewer-SWAP hardware mode available explicitly. Everything — including the CLI
argument parser and JSON parser — is self-built with no new external
dependencies.

**Obligations.** Adding new IR operations in M8+ requires a JSON `op` variant
and a binary node tag with a version bump if the header layout changes; old
version errors must stay explicit. M7 should add scale benchmarks for JSON and
binary encode/decode (and streaming if needed for 10M-gate outputs), and future
CLI flags/subcommands should preserve deterministic output.

## D11. M7 scale hardening: streaming lossless I/O, atomic CLI output, fewer live arenas

**Decision.** Large-circuit paths avoid buffering complete serialized outputs
or full JSON value trees. `qcc-format` exposes streaming writers/readers:
`write_json`/`write_binary` write directly to any `Write`, and
`from_json_reader`/`from_binary_reader` decode directly from `Read` with a
64 KiB buffer (the streaming JSON decoder requires header fields before
`nodes`, which is the canonical order emitted by `write_json`; `from_json`
remains the arbitrary-order in-memory decoder). The CLI writes output through
a `BufWriter`, and file outputs go to a uniquely named temp file in the target
directory that is renamed into place only on success, so backend errors never
leave partial output or clobber an existing file. `stdout` QASM output is
preflighted to keep stdout clean on unrepresentable guarded regions.

The CLI target pipeline drops the logical input arena immediately after
routing, restores layouts in place with `qcc-target`'s
`restore_layout_owned`, and drops the physical arena after native lowering
before target validation/output. No format or CLI behavior changes were
required in the JSON/binary schemas (`qcc.circuit` v1, `QCCB` v1).

**Why.** Before M7, 10M-node JSON output peaked around 3.8 GB RSS because the
CLI built the whole JSON string in memory while also holding intermediate
circuits. Streaming reduced the same workload to ~861 MiB RSS. End-to-end
10M-node compilations (parse → optimize → schedule → binary, and parse →
target layout/routing/native lowering → binary/JSON) now run in 4.5–6.6 s with
808–921 MiB peak RSS, comfortably inside the 2 GB / 5 min budget.

**Obligations.** Any new IR operation (M8+) must be added to both streaming and
buffered decoders plus both writers and the binary node tags; keep the
`format_scale` and M7 end-to-end measurements current. The streaming JSON
decoder's canonical field-order requirement should be documented for any new
top-level schema fields; avoid introducing paths that require multiple full
circuit arenas or full-document serialization for 10M-gate workloads.

## D12. Logical QEC programs are a first-class IR in `qcc-qec`, lowered explicitly

**Decision.** QEC-level logical operations are real IR nodes in a dedicated
`LogicalCircuit` arena (`qcc-qec`) rather than inlined QASM macros (fulfilling
D4). Logical ops are code-independent and include prep/reset in Z and X bases,
logical Clifford gates, Z/X/Y and multi-qubit Pauli product measurements,
barriers, and nested `if ... endif` regions with a condition table. Codes are
`StabilizerCode` definitions (Hermitian generators with exact phases,
canonical logical X/Z, CSS detection, exact distance search) with built-ins
`repetition[d]`, Steane `[[7,1,3]]`, Shor `[[9,1,3]]`, `[[4,2,2]]`, and a
`from_css` constructor for arbitrary CSS codes. `QecLayout` assigns each
logical qubit to a code block and each block to contiguous physical qubits
(`n` data, `n-k` stabilizer ancillas, one measurement ancilla). `lower` emits a
physical `Circuit`: CSS encoders reset data and measure the wrong-type
stabilizers using RREF rows with unique pivots and conditional Pauli
corrections; gates use the code's declared transversal implementations;
measurements use one shared ancilla across all blocks involved. Non-Clifford
gates (`T`, `Tdg`) are rejected until magic-state injection (M9), and prep/reset
plus single-qubit transversal gates are restricted to `k = 1` codes (a block's
encoder prepares all `k` logicals, which would destroy other logicals).

**Why.** Keeping the physical 12-byte-node arena IR unchanged preserves its
memory budget while giving logical programs their own opcodes, validation, and
arena. Explicit lowering makes correctness testable end-to-end: tests build
each code's encoded basis by projecting `|0...0>` onto the code space,
simulate the logical program densely, lower, run the physical circuit on the
statevector simulator, decode the logical subspace, and compare states and
classical outcomes up to global phase. `T` gates staying explicit errors now
leaves a clean seam for M9.

**Obligations.** M9 must add magic-state injection and the `T`/`Tdg` lowering
paths (with the same decode-and-compare tests). M10 owns the decoder interface:
syndrome extraction is currently internal to lowering, and a first-class
syndrome/detection-event op plus serialization of `LogicalCircuit`s should be
added there. Surface-code/lattice-surgery layouts, non-CSS encoder synthesis,
logical-gate corrections for `k > 1` blocks, and `S`/`Sdg` transversal support
for codes where the naive implementation carries a logical Pauli correction
are future extensions; `from_css` already accepts user-defined surface codes.

## D13. Magic-state injection uses a physical `|T>` ancilla and logical teleportation; faults are sampled in-line

**Decision.** `qcc-qec` lowers logical `T`/`Tdg` with a scratch code block
(`QecLayout::with_scratch_blocks`) as follows. The scratch block is encoded in
`|0_L>`; a physical ancilla is prepared in `|T>` (or `|T†>`) with a physical
`H` + `T`; CNOTs from the ancilla onto the logical-X support of the block
entangle it; measuring the ancilla in the X basis leaves the block in the
magic state up to a logical-Z correction (applied when the outcome is 1). The
`T` is then teleported into the target block with a transversal logical CNOT,
a logical-Z measurement of the magic block, and a logical-S (or S†)
correction. For the `k = 1` CSS codes here, the transversal `S^{⊗n}` equals
`S_L Z_L` (verified by tests), so the correction emits `S` (or `Sdg`)
followed by `Z` on every data qubit. The consumed scratch block is reset to
`|0...0>`. This requires `k = 1`, a CSS code, and transversal logical `Z`.

Fault injection is an in-line stochastic layer over the physical circuit:
`NoiseModel` rates drive 1q/2q depolarizing, independent bit/phase flips,
measurement-report inversion (the state still collapses to the true outcome),
and post-reset X errors. `sample_faults` samples locations without simulating;
`run_noisy` runs the statevector simulator with faults injected in execution
order, honoring `if` guards (skipped regions receive no faults) and logging
every fault. Zero rates consume no randomness, so zero-noise runs are exactly
the clean simulator with the same seed.

**Why.** A physical-ancilla injection circuit is the standard non-distilled
magic-state source and fits the existing lowering machinery (the encoder,
transversal CNOT/Z, and logical Pauli measurement are already verified). The
in-line noise layer keeps fault locations faithful (especially measurement
errors, which a gate-insertion model cannot represent) and needs no new IR
opcodes.

**Obligations.** Magic-state distillation/factories (e.g. Reed-Muller
distillation), code deformation/lattice surgery, and a decoder-driven
logical failure-rate harness belong to M10+; the current injection is not
fault-tolerant (the physical `T` is a single-qubit non-Clifford gate on an
ancilla). Surface-code layouts and `k > 1` magic-state schemes remain future
work. Keep fault injection deterministic for a fixed seed and keep the
zero-noise/clean equality tested when adding channels.

## D14. Decoder interface: syndrome bits are stabilizer anticommutation flags; lookup decoding is exact for small codes

**Decision.** `qcc-decode` defines `Decoder` with `syndrome_len()` and
`decode(&[bool]) -> Result<PauliString, DecodeError>`. Syndrome bit `i` is `1`
iff the error anticommutes with stabilizer generator `i` (the measured outcome
is `-1` relative to the code state), matching `qcc_qec::StabilizerCode`'s
generator order. `LookupDecoder::from_code(code, max_weight)` enumerates
non-identity Pauli errors of increasing weight and stores the first error per
syndrome (deterministic), with the zero syndrome mapped to the identity. With
`max_weight = floor((d-1)/2)` it corrects every correctable error; the weight
is a parameter because codes such as the repetition code correct more X errors
than their quantum distance suggests. `detection_events` turns syndrome rounds
into the XOR-difference bits consumed by matching-style decoders, with the
expected first-round syndrome supplied by the caller. The reference
memory-experiment tests use a Z-basis data readout, which reveals the X part
of the error up to a codeword; the decoder is fed that X part's true Pauli
syndrome (codewords have trivial syndrome), and a run fails when the decoded
correction changes the measured logical-Z outcome.

**Why.** This keeps the decoder interface independent of any particular
hardware readout while making the reference decoder exact and reproducible on
small codes. It also matches the existing QEC lowering: syndrome extraction is
emitted internally, so the decoder only needs Pauli syndromes and classical
records.

**Obligations.** M11+ should add graph-based decoders (minimum-weight perfect
matching, union-find) behind the same trait, a first-class syndrome /
detection-event operation in the logical IR, decoder benchmarks over repeated
rounds with measurement errors, and lossless serialization of
`LogicalCircuit`s. Decoder statefulness (for streaming hardware decoders) can
be expressed as interior mutability or a `&mut self` variant without changing
the syndrome convention.

## D15. qLDPC support is built from GF(2) linear algebra and hypergraph products

**Decision.** `qcc-qec` computes logical operators for CSS codes directly
from parity-check matrices (`StabilizerCode::from_css_matrices`): Z logicals
are representatives of `ker(H_X) / rowspace(H_Z)`, X logicals of
`ker(H_Z) / rowspace(H_X)`, paired by inverting the GF(2) symplectic pairing
matrix. Stabilizer rows are reduced to an independent generating set (input
matrices may have dependent rows). Hypergraph product codes
(`StabilizerCode::hypergraph_product`) are built on this with
`H_X = [H1 ⊗ I | I ⊗ H2ᵀ]`, `H_Z = [I ⊗ H2 | H1ᵀ ⊗ I]`. All GF(2) routines
(RREF, kernel, span membership, coefficient solving, matrix inversion) are
implemented in-crate over packed `u64` vectors.

**Why.** This unlocks real qLDPC families (toric/surface codes, hypergraph
products) without external dependencies and without hand-supplied logical
operators. The toric code HGP is validated end-to-end: n = 18, k = 2, and
distance 3 by brute-force search. Automatic logical computation also
strengthens the existing `from_css` path.

**Obligations.** Further M11+ work: sparse-decoder integration (union-find,
BP+OSD) through the M10 `Decoder` trait, larger qLDPC families (lifted
products, bicycle codes), neutral-atom movement (a new IR opcode with
simulator/format updates), and distributed/module partitioning. Keep GF(2)
routines exact (XOR-only) and validate new codes through `StabilizerCode::validate`
plus distance checks on small instances.

## D16. Sparse graph decoding for CSS codes: one graph per error type, greedy nearest-defect matching

**Decision.** `qcc-decode::graph` builds, for one error type of a CSS code, a
graph whose nodes are the detecting stabilizers plus a boundary node and whose
edges are data qubits connecting the checks that contain them (one endpoint
means a boundary edge). `GreedyMatchingDecoder` repeatedly matches the
lowest-index unmatched defect with the nearest unmatched defect or boundary by
deterministic Dijkstra shortest path, toggling path qubits into the correction;
it decodes X and Z parts independently and multiplies the corrections. The
correction's syndrome equals the input syndrome by construction. Codes where a
qubit touches more than two checks of one type (for example Steane) are
rejected with `DecodeError::InvalidCode`, because matching requires a graph
rather than a hypergraph.

**Why.** This gives qLDPC codes a sparse reference decoder behind the M10
`Decoder` trait without external dependencies, and it is exact for single
faults (verified for every single-qubit X/Z error on the [[18,2,3]] toric
code). Hyperedge handling and optimal matching are separate concerns.

**Decision (follow-up).** Edge costs are integer weights per data qubit
(`DecoderGraph::from_css_weighted`, e.g. rescaled `-ln(p_q)`), summed by
Dijkstra; the unweighted constructor uses unit costs. All costs must be
positive.

**Obligations.** Remaining M11+ work: hyperedge expansion (or union-find /
belief-propagation+OSD decoders) to cover codes such as Steane and general
qLDPC codes, repeated-round detection-event decoding, neutral-atom movement (a new IR opcode with
simulator/format support), and distributed/module partitioning. Keep the
exact-syndrome invariant tested when adding decoders.

## D17. Distributed execution starts with module partitioning

**Decision.** `qcc-target::partition` splits a physical circuit across
modules described by a `ModuleMap` (contiguous split, explicit boundaries, or
one module per connected component of a coupling graph). One- and two-qubit
gates local to a module go to that module; cross-module two-qubit gates are
recorded as `RemoteGate`s in program order and are *not* duplicated into
either module; measurements and resets follow their qubit's module; barriers
are split into per-module barriers over each module's subset. Classically
guarded regions are rejected until distributed classical control is designed,
and every module circuit keeps the full qubit/clbit space so it can be
simulated independently.

**Why.** Distributed execution needs an explicit notion of which operation
stays local and which needs inter-module entanglement. Recording remote gates
instead of silently duplicating them preserves semantics and gives the next
stage (remote-gate scheduling / entanglement generation) an exact work list.

**Obligations.** Remaining M11+ work: inter-module entanglement and remote-gate
scheduling, a distributed classical-control model for guarded regions,
neutral-atom movement (a new IR opcode with simulator/format support),
hyperedge or union-find/BP+OSD decoders, and repeated-round detection-event
decoding. The partitioning equivalence test (concatenated module circuits equal
the original when all gates are local) must be kept when extending the split
rules.

## D18. Decoder certificates are fixed-width records that label trust without changing corrections

**Decision.** `qcc-certificate` (folder `crates/qcc_certificate`) implements the
C1–C4 slice of the certificate-carrying decoder idea: a 48-byte little-endian
hot record with explicit field offsets, an invariant checker (version, level,
status, known flags, `primal_cost >= dual_bound` unless saturated/faulted,
`Optimal` implies zero gap and a valid residual flag, confidence only at
level 3+, latency within deadline unless `Timeout`), CRC-32 integrity checks
over syndrome and correction, and fixed-point Q16.16/Q0.16 helpers. For codes
with at most 9 qubits, all `4^n` Pauli errors are enumerated under an i.i.d.
Pauli channel to obtain exact class probabilities, the ML class, and the margin;
`CertifiedDecoder` wraps any `qcc_decode::Decoder` and returns
`(correction, certificate)` where the correction is unchanged and the
certificate records whether its class is the exact ML class.

**Why.** This establishes the trust-record contract (`P(ω ∈ γ(c)) ≥ 1−α`)
incrementally with an exact reference: on small codes the certificate can be
checked against true ML probabilities instead of a heuristic. It also encodes
the two discipline facts from the design: a valid residual does not imply the
ML class, and weight-optimality does not imply class-optimality (a test
deliberately returns a valid correction in the wrong class and the certificate
flags `CLASS_AMBIGUOUS`).

**Obligations.** Dual bounds from matching/LP (level 1), statistical
reliability intervals (level 3), fault-event records (level 4), escalation
policies with latency-tail constraints, streaming/window integration, FPGA
interface work, and the composed budget experiment remain open. The open
questions from the handoff (does a matching dual gap predict logical failure at
useful AUC; is class-interval composition practical on BB codes; does the
certificate fit the cycle budget; do decoder hardware faults matter; are
reliability intervals non-vacuous) remain hypotheses with gates, not premises.

## D19. Certificate decode points are first-class IR nodes with a policy side table

**Decision.** The physical IR carries a `DECODE` opcode (`OpCode::DECODE`,
0x0105) whose operands are the covered qubits plus a side-table index into a
`CertPolicy` table (`block_id`, `decoder_id`, `escalate_to`, `model_id`,
`deadline_cycles`, `gap_threshold_q16`). Nodes stay 12 bytes. A decode node is
a classical fence: `WireIndex` breaks wire links on its qubits, `RewritePlan`
preserves it, routing remaps its qubits and copies the policy table,
native-basis lowering copies it verbatim, and partitioning requires it to stay
inside one module. JSON encodes `{"op":"decode", ...}` with the policy fields
inline; binary `QCCB` v2 (tag `0x07` plus a policy table after the header) is
written only when the table is non-empty, so plain circuits stay byte-identical
to v1. The QASM 2 printer refuses decode nodes.

**Why.** The certificate record is a runtime contract; the compiler needs to
know *where* a decode happens, *which* block it covers, and *what* deadline
and escalation policy apply, without importing decoder code. Making the decode
point an IR node lets scheduling include decoder service time, lets the
formats round-trip policies losslessly, and lets simulators invoke a
`DecodeHandler` mid-circuit (`run_*_segment_with`). `qcc compile --certify`
inserts decode points after barriers and at the end, and writes a sidecar
manifest (`cert_schema` 1) parsed by `qcc_certificate::manifest`.

**Obligations.** Keep the node 12 bytes and version bump on schema change.
Decode nodes must remain fences for every optimisation and routing pass. Any
new pass must copy the policy table before emitting decode nodes with the same
side-table indices. Hardware latency is still modelled (`decode_duration`,
fixed-point `latency_cycles`), not measured.


## D20. Certificate levels 1, 3, 4 and the decode queue

**Decision.** Certificate levels beyond the exact level-2 class record are
implemented as separate, small modules in `qcc-certificate`:
* **Level 1 (`dual.rs`)** — `DualCertifiedDecoder` wraps a graphlike CSS
  decoder and derives a feasible dual of the matching relaxation from
  `DecoderGraph::dual_lower_bound`: each defect gets
  `y = min(0.5 * nearest-other-defect distance, boundary distance)`. Costs are
  correction-weight units; `primal_cost` is the returned correction weight,
  `dual_bound` the sum of `y`, and the gap is their difference. Exact for one
  or two defects; loose for larger sets; never above the true minimum.
* **Level 3 (`harness.rs`)** — `interval_certificate_record` turns per-class
  Hoeffding intervals into a validated, CRC-bound `LEVEL_RELIABILITY` record:
  confidence and ESS from the sample count, `class_margin` = conservative
  lower bound on `ln(P_best / P_second)` when the intervals separate a best
  class, `BOUNDED` if that class was chosen, `AMBIGUOUS` otherwise.
* **Level 4 (`fault.rs`)** — a 32-byte `FaultEvent` record with explicit
  little-endian layout, fault class, detection and impact enums;
  `fault_events_from_record_sweep` maps the 48-byte record bit-flip sweep to
  events (detected -> no impact; silent with decision-field change ->
  logical impact); `FaultSummary` adds counts and Wilson intervals.
* **Queue (`queue.rs`)** — a deterministic FIFO decode queue with arrival
  interval, parallel servers and deadline, reporting makespan, backlog and
  wait/latency percentiles. Service times can be certificate `latency_cycles`.

**Why.** The certificate record only becomes a reliability statement when
each level has a concrete, tested producer: a bound with a proof (level 1), a
statistical claim with stated confidence (level 3), and an accounting of the
decoder's own classical faults (level 4). Keeping level-specific cost units
and semantics explicit (level 1 = weights, level 2 exact = negative log class
probabilities, level 2 spacetime class records = matching-weight units as
described in D21) avoids conflating a weight gap with a likelihood gap.

**Obligations.** Level-1 bounds must remain <= the true minimum (test against
brute force for every small-code syndrome). Level-3 margins must remain
conservative (interval lower bound vs true margin test). Fault-event enum or
layout changes require a size/layout test update. The queue is a model, not
measured hardware latency.

## D21. Class-aware spacetime decoding and level-2 spacetime certificates

**Decision.** `SpacetimeDecoder::decode_classified` runs the defect DP over
logical classes. Shortest segments between defects (and to the boundary) are
computed by Dijkstra over `(vertex, class)` states, so equal-weight paths
around non-contractible loops are all represented; the defect-matching DP
keeps, per class, the minimum cost and the number of minimum-cost matchings
(products of segment multiplicities, sums over pairings). The chosen class
minimizes weight, breaks ties by matching multiplicity, and finally by class
id. The mode supports graphlike CSS codes with at most 6 logical qubits and
12 defects; above those limits it returns an error and callers fall back to
`decode_detectors`. `SpacetimeCertifiedDecoder` wraps this mode and emits a
`LEVEL_CLASS` record: `primal_cost = dual_bound` = minimum weight of the
chosen class, `class_margin` = second weight - best weight (zero on a weight
tie), `status = OPTIMAL` when the chosen class has a strict minimum weight
and the correction reproduces the detectors, `AMBIGUOUS` (with
`CLASS_AMBIGUOUS`) when the minimum weight is tied and multiplicity or class
id decided, and `UNVERIFIED` if the residual fails. Costs in these spacetime
class records are decoder matching-weight units (scaled `-ln p` when costs are
log-likelihood derived), not exact `-ln` probabilities as in the level-2
exact enumeration records; the producer's documentation states which applies.

**Why.** Minimum-weight matching picks an arbitrary logical class when two
classes have equal minimum weight; on the 4x4 toric code, four X errors can
give 5 minimum-weight matchings in class 1 and 1 in class 0. Multiplicity
tie-breaking prefers the class with more equal-cost error patterns, and the
certificate flags exactly when the choice relied on it instead of a strict
weight margin. Negative result: on the 1000-trial repetition(3)
measurement-error experiment (`p_data=0.01`, `p_meas=0.05`, `rounds=4`) the
class-aware decoder still fails 3/1000 shots, the same as plain minimum-weight
decoding, because none of the failing shots has a weight-tied class set; that
residual is a min-weight/model failure, not a degeneracy tie. The accepted
improvement is on the 4x4 toric Monte Carlo (`p_data=0.015`, `p_meas=0.03`,
`rounds=3`, 1000 trials, seed 2026): 20 plain vs 15 class-aware logical
failures, 33 weight ties, 21 corrections changed, 5 >12-defect fallbacks.

**Obligations.** The per-class DP is not a partition-function maximum-
likelihood decoder (it ignores non-minimum-weight errors within a class);
keep the defect and logical-qubit caps explicit. Keep the tie flag: never
report `OPTIMAL` for a class decided by multiplicity. A future exact
partition-function or sampler-based decoder should replace the multiplicity
proxy, and measurement-error-aware level-1/3 records remain open.

## D22. Circuit-level noise, combined CSS spacetime decoding, scaling and measured-latency queue

**Decision.** Phase C makes the decoder/certificate testbed quantitative:

* **Noisy stabilizer path** (`qcc-qec::noise`): `run_noisy_stabilizer`,
  `run_noisy_stabilizer_segment` and `run_noisy_stabilizer_segment_with`
  mirror the statevector noisy runners on `qcc_sim::StabilizerState` with the
  same fault sampling and RNG consumption. For a Clifford circuit the same
  seed yields identical outcomes and faults in both simulators (tested).
* **Combined CSS spacetime decoding** (`qcc-decode::CssSpacetimeDecoder`):
  runs one spacetime decoder per error type on the same full-syndrome
  detector slices and combines X and Z corrections into one Pauli string (`Y`
  where both apply). The sectors are decoded independently: this is the
  standard CSS decomposition and it ignores Y correlations. Codes must be
  graphlike and have both check types; repetition codes stay single-sector.
* **Circuit-level scaling** (`qcc-certificate/tests/circuit_noise.rs`):
  repeated-round repetition(3/5/7) memories start in `|0...0>` (the encoded
  logical zero of the Z-check repetition code), run real `NoiseModel::uniform`
  faults (two-qubit depolarizing on every extraction CNOT, measurement flips
  on ancilla and final data readouts, reset flips after ancilla resets) on the
  noisy stabilizer runner, and decode at a final accounting decode point with
  plain and class-aware spacetime decoders plus level-2 certificates.
* **Measured decoder latency into the queue**
  (`qcc-certificate/benches/decode_queue.rs`, `tests/measured_latency.rs`):
  batches of real decodes are timed with `Instant`, converted to cycles at an
  assumed 1 GHz reference clock (1 ns = 1 cycle), and fed to `simulate_queue`.

**Why and results (empirical calibration, seeded, one development host).**

* Circuit-level repetition, uniform noise p=0.03, rounds=4, 1000 trials per
  distance: d=3 plain 91 vs certified 38 failures (99 ambiguous certificates,
  901 optimal); d=5 plain 26 vs certified 15 (24 ambiguous, 976 optimal);
  d=7 plain 3 vs certified 3 (7 ambiguous, 992 optimal, 1 >12-defect
  fallback). Injected faults across the sweep: 2889 Pauli gate faults, 1886
  measurement flips, 1429 reset flips. The uncorrected readout baseline (84,
  85, 87) is dominated by final data-readout flips and is not
  distance-protected; the decoded failure rate is.
* Shor `[[9,1,3]]` detector-level depolarizing data errors plus measurement
  flips, p_data=p_meas=0.02, rounds=2, 1000 trials: uncorrected 291 vs
  combined CSS spacetime 46 logical failures.
* Toric code-capacity depolarizing data noise, p=0.03, 1000 trials:
  L=3 (18 qubits) 15 failures, L=5 (50 qubits) 2, L=7 (98 qubits) 0. Odd
  distances only: even distances are not strictly ordered between L=3 and
  L=4 because two-error failure paths depend on the loop geometry.
* Release bench on the development host: repetition(5) r=4 plain 2 defects
  ~0.83-0.99 us; certified 2 defects ~1.9-2.2 us; certified 6 defects
  ~14-17 us; toric(4x4) 4-defect tie ~25-30 us. At a 1 GHz reference clock and
  1 us arrival interval, plain decoding is borderline stable while class-aware
  certified decoding is unstable and builds backlog. The class-aware decoder
  is allocation-heavy and unoptimised; the measurements expose that it does
  not fit a 1 us round on this implementation.

**Obligations.** Latency numbers are wall-clock on one host converted at an
assumed clock, not hardware cycles. The circuit-level study is a uniform-noise
stabilizer simulation, not a full threshold study (no leakage, no mid-circuit
feedback). Combined CSS decoding ignores Y correlations; keep that caveat in
any comparison against a correlated decoder.

## D23. Phase B: exact small-instance level-1 bound, level-3 side table, fault campaign and composed budget

**Decision.**

* **Tighter level-1 bound** (`qcc-decode::DecoderGraph::dual_lower_bound`):
  for at most `EXACT_DUAL_DEFECT_LIMIT = 16` defects the returned bound is the
  exact minimum-weight T-join cost, computed by subset DP over the defect set
  in the shortest-path metric with boundary matching. It equals the minimum
  weight of any consistent correction, so it is the tightest valid lower bound
  (`OPTIMAL` exactly when the wrapped decoder's correction has that weight).
  Above 16 defects the feasible nearest-defect dual
  `y_t = min(0.5 * nearest_other_defect_distance, boundary_distance)` remains
  the fallback. The 48-byte record layout is unchanged.
* **Level-3 per-class side table** (`qcc-certificate::harness`):
  `IntervalSideTable` is keyed by the record's `parent_id` and serialized
  explicitly little-endian: magic `QILT` (4 bytes), version 1 (1), zero
  reserved (3), `parent_id` u32, entry count u32, then 16-byte entries
  (class u32, lower Q16.16 i32, upper Q16.16 i32, zero reserved u32).
  `from_intervals` clamps to `[0, 1]` and rounds to Q16.16;
  `to_le_bytes`/`from_le_bytes` validate magic, version, reserved fields,
  declared length, duplicate classes, range and ordering.
  `interval_certificate_record_with_table` returns both the level-3 record
  and the side table sharing `parent_id`.
* **Level-4 seeded decoder-state fault campaign** (`campaign.rs`):
  `run_fault_campaign(code, config, rng)` samples weight-1/2 reference X
  errors per round, decodes with the greedy matching decoder and dual
  certificate, and injects one seeded fault of each class per round:
  memory (decoder decision-register logical-class bit flip -> silent
  logical), message (flipped correction bit on the decoder-controller link ->
  detected by residual verification), stale data (previous round's
  certificate -> detected by syndrome integrity unless syndromes match),
  control (commit gate drops the correction -> detected by residual unless
  the syndrome was zero), timeout (service-time spike through
  `simulate_queue_jobs` -> missed deadline detected, latency delta recorded),
  and interface (full 48-byte record sweep per round, classified as
  `FaultClass::Interface`). Detection and impact are computed from the
  pipeline checks. Seed 2026 on repetition(5), 24 rounds: 1272 events, 579
  detected, 693 silent, 381 silent-logical (24 memory + 357 interface);
  fault-free queue stable with 0 deadline misses.
* **Composed decoder-failure budget** (`budget.rs`):
  `compose_failure_budget(logical_risk, Option<&FaultSummary>, &QueueReport)`
  returns the clamped logical risk, the Wilson 95% upper bound on the silent
  logical-fault fraction, the queue timeout fraction
  (`missed_deadlines / jobs`, 0 for an empty queue), and their clamped sum as
  a conservative union bound. `FailureBudget::meets_target(t)` compares the
  total with a target.

**Why.** Phase B closes the certificate-stack gaps that were open since D20:
the level-1 bound is now tight on every instance up to 16 defects (the old
nearest-defect dual turned out to be loose only through the fallback, while
repetition(5) greedy decoding itself is suboptimal on some syndromes, so
`BOUNDED` now means a real optimality gap rather than a weak bound); level-3
records can carry the full per-class intervals they were derived from; level-4
fault accounting is driven by a seeded pipeline campaign rather than a single
record sweep; and the logical, classical-fault and timeout terms are composed
into one auditable union bound.

**Obligations.** Keep the 16-defect threshold explicit; the exact DP is
exponential in defect count and is meant for small syndromes. The side table
is a separate versioned format (not inside the 48-byte hot record); a schema
change must bump its version. Campaign outcomes must remain computed by the
pipeline checks, not hand-labelled; silent-logical rates are dominated by
interface sweep events in the current pipeline, so the union bound is
deliberately conservative. The budget is a union bound, not an independence
model; do not present it as a calibrated joint probability.

## D24. Measurement-error-aware certificates: spacetime level-1 bound, two-sector CSS pair, level-3 statistical records

**Decision.**

* **Spacetime level-1 bound**
  (`qcc-decode::SpacetimeDecoder::dual_lower_bound` +
  `qcc-certificate::SpacetimeCertifiedDecoder::decode_dual_certified`): the
  spacetime detector graph includes timelike measurement-error edges, so the
  minimum-weight spacetime T-join is the measurement-error-aware correction
  weight. For at most `EXACT_MATCH_LIMIT` (16) defects the bound is the exact
  minimum-weight spacetime T-join (subset DP over defect shortest-path
  distances with boundary matching); above that the feasible nearest-defect
  spacetime dual `y_t = min(0.5 * nearest_other_defect_distance,
  boundary_distance)` is used (boundary distance is infinite on a code without
  boundary; an odd defect count without boundary reachability is rejected).
  `decode_dual_certified` wraps the plain minimum-weight `SpacetimeDecoder`
  and emits a `LEVEL_DUAL` record: `primal_cost` = returned correction weight
  (data plus measurement edges), `dual_bound` = lower bound, `gap = primal -
  dual`, `OPTIMAL` iff gap zero and residual valid, `BOUNDED` otherwise,
  `UNVERIFIED` on residual mismatch; `syndrome_crc` covers flattened slices and
  `correction_crc` covers the total data correction.
* **Two-sector CSS certificate** (`CssSpacetimeCertifiedDecoder`): wraps one
  certified spacetime decoder per error type and returns
  `CssCertifiedDecision { correction: CssSpacetimeCorrection, x_certificate,
  z_certificate }`. A single 48-byte record cannot carry independent X and Z
  class evidence, so the two-sector certificate is a pair of level-2 records
  sharing `syndrome_crc` over the same flattened slices, each binding its own
  sector's pure-X or pure-Z data correction through `correction_crc`; model
  ids differ because the error type is hashed. `is_optimal()` and
  `is_ambiguous()` combine both sectors. Requires a graphlike CSS code with
  both check types (repetition stays single-sector).
* **Exact repeated-round class distribution**
  (`qcc-decode::SpacetimeDecoder::exact_class_weights`,
  `MAX_EXACT_SPACETIME_EDGES = 20`): enumerates all `2^E` independent edge
  configurations (one data-edge variable per qubit/slice with `p_data`, one
  measurement-edge variable per check/noisy round with `p_meas`) in Gray-code
  order, accumulating joint probabilities per logical class for a fixed
  detector syndrome. Rejects more than 20 edge variables, more than 6 logical
  qubits, probabilities outside `[0, 1]`, and zero-probability syndromes.
  Returns `SpacetimeClassDistribution { class_weights, best_class,
  second_class, margin, total, edges }` with `probability()` and
  `normalized_weights()`. Verified against a direct 256-configuration
  enumeration on repetition(3), one round.
* **Level-3 statistical spacetime records** (`spacetime_interval_record`,
  `spacetime_statistical_record`): samples Hoeffding class intervals from the
  normalized exact distribution (or accepts any `IntervalCertificate`), and
  builds a validated `LEVEL_RELIABILITY` record plus an `IntervalSideTable`
  keyed by `parent_id`: confidence Q0.16, ESS, conservative
  `ln(P_best / P_second)` margin lower bound, `BOUNDED` when the chosen class
  is the separated best, `AMBIGUOUS` + `CLASS_AMBIGUOUS` otherwise,
  `UNVERIFIED` on residual mismatch; `syndrome_crc` covers flattened slices
  and `correction_crc` covers the total data correction.

**Why.** Before D24 the spacetime wrappers produced only single-sector level-2
class records: there was no measurement-error-aware optimality bound, no
two-sector certificate under depolarising noise and no statistical
reliability statement over repeated rounds. Levels 1, 2 and 3 now each have a
repeated-round, measurement-error-aware producer, using the same exact
small-instance oracle strategy as code capacity: an exact repeated-round
class distribution for tiny instances calibrates the sampled intervals and
class-aware decisions.

**Obligations.** Keep the edge-count and logical-qubit caps explicit;
`exact_class_weights` is exponential and is a reference oracle, not a scalable
estimator. Scalable repeated-round level-3 estimates need a sampling or
importance-sampling scheme (not implemented). The two-sector certificate is a
pair of 48-byte records, not a new combined record format; any combined
format needs a schema/version decision.
