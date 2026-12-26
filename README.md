# qcc — a quantum compiler written from scratch in Rust

> **In one sentence:** qcc takes a quantum circuit written by a human, checks it, simplifies it, adapts it to a specific quantum computer, estimates how long it will take, and writes it back out in a form that computer (or another program) can use.

This README is written for a curious programmer who has never used a quantum compiler before. Technical sections are marked as you go, and everything is explained before it is used. If you only read one part, read [Quick start](#quick-start-five-minutes) and [Try the examples](#try-the-examples).

**Status:** research prototype, version 0.1.0. Milestones M0-M10 are complete; M11+ (more qLDPC machinery, distributed execution) is in progress. It is not a wrapper around Qiskit, TKET, Cirq or any other SDK: the compiler, simulators, checkers and file formats are implemented in this repository.

---

## Table of contents

- [What is a quantum compiler, and why does one exist?](#what-is-a-quantum-compiler-and-why-does-one-exist)
- [Quick start (five minutes)](#quick-start-five-minutes)
- [Try the examples](#try-the-examples)
- [Key ideas, explained simply](#key-ideas-explained-simply)
- [How the compiler pipeline works](#how-the-compiler-pipeline-works)
- [Input and output formats](#input-and-output-formats)
- [Command reference](#command-reference)
- [The pieces of the project](#the-pieces-of-the-project)
- [Quantum error correction in qcc](#quantum-error-correction-in-qcc)
- [Decoders and certificates](#decoders-and-certificates)
- [Performance goals and measurements](#performance-goals-and-measurements)
- [Limitations, honestly](#limitations-honestly)
- [Project history (milestones)](#project-history-milestones)
- [For developers](#for-developers)
- [Appendix A: every source file, explained](#appendix-a-every-source-file-explained)
- [Appendix B: tests and benchmarks](#appendix-b-tests-and-benchmarks)
- [Appendix C: glossary](#appendix-c-glossary)

---

## What is a quantum compiler, and why does one exist?

A quantum computer does not run the circuit you wrote. It runs a sequence of physical operations that:

1. use only the gate types that machine actually supports,
2. only connect qubits that are physically linked in that machine,
3. respect timing: two gates on the same qubit cannot overlap,
4. respect classical control: a gate guarded by a measurement result must wait for that measurement.

A **quantum compiler** is the program that performs that translation, and checks its own work.

Think of it like a normal compiler that turns source code into machine code, except the "machine" is a quantum processor and the "source code" is a list of gates.

qcc currently does this:

```text
your circuit  ->  check it  ->  simplify it  ->  fit it to a target machine
              ->  estimate its runtime  ->  write it back out
```

It also models the layer underneath: quantum error correction (QEC), which protects logical qubits from noise, and decoding, which turns measurements back into corrections.

---

## Quick start (five minutes)

### What you need

- Rust 1.85 or newer (the workspace uses edition 2024 and pins the toolchain in `rust-toolchain.toml`).
- A terminal.

No quantum hardware, account, or external SDK is required.

### Build and test

```sh
git clone https://github.com/Karthi5672001/qcc.git
cd qcc

# Run the full test suite
cargo test --workspace

# Build the command-line compiler
cargo build --release -p qcc-cli
```

### Run your first circuit

This compiles the Bell-pair example for a two-qubit line-shaped machine, optimises it, prints a schedule, and shows pipeline statistics:

```sh
cargo run -q -p qcc-cli --bin qcc -- compile examples/bell.qasm \
  --target line --qubits 2 --optimize --schedule -v
```

You should see statistics on stderr, followed by the compiled circuit:

```text
parsed: 4 nodes, 2 qubits
peephole: 4 -> 4 nodes
transpiled: initial_layout=[0, 1] final_layout=[0, 1] swaps=0 nodes=4
schedule: makespan=3 critical_ops=4 nodes=4
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
u3(1.5707963267948966, 0.0, 3.141592653589793) q[0];
cx q[0], q[1];
measure q[0] -> c[0];
measure q[1] -> c[1];
```

Notice that `h q[0]` became a `u3(...)` gate: the default target basis speaks `u3` and `cx`, so the compiler rewrote the Hadamard into that vocabulary. That rewriting is compilation.

---

## Try the examples

Three complete QASM programs live in [`examples/`](examples/). Run all of them from the repository root.

### 1. `bell.qasm`: make an entangled pair

```qasm
OPENQASM 2.0;
include "qelib1.inc";

qreg q[2];
creg c[2];

h q[0];
cx q[0],q[1];
measure q -> c;
```

Line by line:

- `qreg q[2];` declares two quantum bits (qubits).
- `creg c[2];` declares two classical bits to store measurement results.
- `h q[0];` puts the first qubit into superposition.
- `cx q[0],q[1];` entangles the second qubit with the first (a Bell pair).
- `measure q -> c;` measures both qubits into the classical register.

Compile it as shown in the quick start.

### 2. `teleport.qasm`: teleportation with feedback

This program measures two qubits, then *conditionally* applies corrections depending on the results. That conditional part is classical control, and it is where QASM 2's text format is weak.

```qasm
OPENQASM 2.0;
include "qelib1.inc";

qreg q[3];
creg c[3];

h q[0];              // state to teleport
h q[1];              // Bell pair part 1
cx q[1],q[2];        // Bell pair part 2
cx q[0],q[1];        // Bell measurement
h q[0];
measure q[0] -> c[0];
measure q[1] -> c[1];
if (c==1) x q[2];    // feed-forward correction
if (c==2) z q[2];
measure q[2] -> c[2];
```

Convert it to qcc's lossless JSON format:

```sh
cargo run -q -p qcc-cli --bin qcc -- compile examples/teleport.qasm \
  --format json-pretty -o teleport.json
```

Inside the JSON, the conditional corrections appear as explicit bracket markers:

```json
{"op":"if","offset":0,"width":3,"value":1},
{"op":"gate","kind":"x","qubits":[2],"params":[]},
{"op":"endif"}
```

Convert to compact binary and back to QASM to see the round-trip:

```sh
cargo run -q -p qcc-cli --bin qcc -- compile examples/teleport.qasm --format binary -o teleport.qcc
cargo run -q -p qcc-cli --bin qcc -- compile teleport.qcc --format qasm
```

### 3. `routing.qasm`: when qubits are not next to each other

```qasm
OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
h q[0];
cx q[0],q[2];   // q[0] and q[2] are NOT neighbours on a line of 3 qubits
h q[2];
```

Compiled for a line target, the compiler must move information across the middle qubit:

```sh
cargo run -q -p qcc-cli --bin qcc -- compile examples/routing.qasm \
  --target line --qubits 3 -v
```

It reports `swaps=2`: two SWAP operations (each decomposed into three CNOTs) are inserted so the two operands become neighbours, and then the original layout is restored.

### Two more examples in the test suite

These are not CLI programs; they are tests you can read and run.

- **Gross code** (`crates/qcc-qec/tests/gross_code.rs`): builds the famous
  [[144,12,12]] bivariate-bicycle code from Bravyi et al., *Nature* 627,
  778 (2024), and checks it through qcc's public stabilizer-code API.
  Run with `cargo test -p qcc-qec --test gross_code`.
- **Heisenberg chain** (`crates/qcc-sim/tests/heisenberg.rs`): a Trotter step
  of the spin-1/2 Heisenberg model \(H=\sum(XX+YY+ZZ)\), the canonical model
  of a magnetic material, checked against exact evolution. Halving the time
  step quarters the error, as first-order Trotter theory predicts.
  Run with `cargo test -p qcc-sim --test heisenberg`.

---

## Key ideas, explained simply

### Qubit, gate, circuit

- A **qubit** is one quantum bit. Unlike a classical bit, it can be in a superposition of 0 and 1.
- A **gate** is an operation on one or two qubits: `h` (Hadamard) makes a superposition, `cx` (controlled-X / CNOT) entangles two qubits.
- A **circuit** is an ordered list of gates, measurements and resets.

### Measurement and classical bits

Measuring a qubit produces a classical 0 or 1, stored in a **classical bit** (`clbit`). Later gates can be *guarded* by those bits: "if the measurement says 1, apply X". In qcc's IR this is written as `IF ... END_IF` regions with a condition held in a side table, so a guarded operation can involve many gates without wasting memory per gate.

### Target, coupling map, layout, routing

A **target** describes one specific machine: which qubits are physically linked (its **coupling map**) and which native gates it understands (its **native basis**).

- **Layout** assigns each logical qubit (in your program) to a physical qubit (on the machine), injectively: no two logical qubits share a physical one.
- **Routing** inserts SWAP gates so that every two-qubit gate acts on linked physical qubits.
- Many machines are mostly lines or grids, so routing is usually unavoidable.

### Native basis

Different machines speak different gate vocabularies. qcc supports:

| Basis | Single-qubit gates | Two-qubit gate |
|---|---|---|
| `u3-cx` (default) | `u3` | `cx` |
| `u3-cz` | `u3` | `cz` |
| `rz-ry-cx` | `rz`, `ry` | `cx` |
| `rz-ry-cz` | `rz`, `ry` | `cz` |
| `rz-rx-cx` | `rz`, `rx` | `cx` |
| `rz-rx-cz` | `rz`, `rx` | `cz` |

### Schedule and makespan

A **schedule** assigns start and end times to every operation, respecting that a qubit cannot do two things at once, measurements take time, and a conditional gate must wait for its measurement. The **makespan** is the total time. qcc computes both the earliest-start (ASAP) and latest-start (ALAP) schedules, so you can see critical operations and slack.

### Simulation (oracles)

qcc contains two simulators used to *check* the compiler, not to run chemistry at scale:

- a **statevector simulator** for arbitrary circuits, exact but exponential in qubit count (up to 30 qubits);
- a **stabilizer simulator** (Aaronson-Gottesman) for Clifford circuits, which scales to thousands of qubits.

Both honour measurements, resets and `if` regions, and consume randomness in the same order so tests can be compared exactly.

### Quantum error correction (QEC), in one paragraph

Physical qubits are noisy, so one logical qubit is encoded into many physical qubits using a **code**. The code is described by checks (**stabilizers**) over the data qubits. Measuring ancilla qubits gives a **syndrome**: a pattern of check outcomes that reveals where errors occurred without revealing the logical information. A **decoder** reads the syndrome and proposes a correction. Lowering a logical circuit means expanding each logical operation into the physical gates of the chosen code.

### Decoder and certificate

A **decoder** maps a syndrome to a Pauli correction. A **certificate** is a small fixed-format record that travels with the correction and states what is known about it: a cost interval, a logical-class margin, optional statistical confidence, identifiers, and integrity checksums. The certificate never changes the correction; it labels how much the answer can be trusted. `qcc_certificate` implements the record, exact small-code class probabilities, a statistical-interval harness, and a bit-flip sweep over the record itself. Dual-bound computation, streaming integration, escalation policies and FPGA support are *not* implemented yet (see [Limitations](#limitations-honestly)).

---

## How the compiler pipeline works

```mermaid
flowchart LR
    subgraph IN["Input"]
        Q[QASM 2 text]
        J[JSON qcc.circuit]
        B[Binary QCCB]
    end
    IN --> P["parse<br/>qcc-parse / qcc-format"]
    P --> IR["Circuit IR<br/>qcc-core"]
    IR --> O["optimise (optional)<br/>qcc-opt"]
    O --> T["transpile (optional)<br/>layout -> route -> native lowering<br/>qcc-target / qcc-synth"]
    T --> S["schedule report (optional)<br/>qcc-sched"]
    S --> OUT["output<br/>QASM 2 | JSON | binary"]
```

The quantum-error-correction path is a second pipeline below the circuit level:

```mermaid
flowchart LR
    LC["LogicalCircuit<br/>qcc-qec"] --> LO["lower to physical circuit<br/>qcc-qec::lower"]
    LO --> NM["inject noise (optional)<br/>qcc-qec::NoiseModel"]
    NM --> DEC["decode syndrome<br/>qcc-decode"]
    DEC --> CERT["attach certificate<br/>qcc_certificate"]
```

Design priorities, in order (see `docs/decisions.md`): (1) correctness and QEC, (2) speed at large scale, (3) support for many architectures.

---

## Input and output formats

| Format | Extension / flag | Best for | Notes |
|---|---|---|---|
| QASM 2 | `.qasm`, `--format qasm` | Human-readable, compatibility | Cannot express arbitrary guarded regions; the printer refuses rather than silently changing meaning |
| JSON | `.json`, `--format json` / `json-pretty` | Debugging, inspection, tools | Canonical `qcc.circuit` v1 schema; rejects non-finite float parameters |
| Binary | `.qcc`, `--format binary` | Large circuits, exact round-trips | Little-endian `QCCB` v1; preserves every `f64` bit pattern, including NaN and -0.0 |

Input format is auto-detected from content (or set with `--input-format`). Output defaults to QASM unless the output file extension says otherwise.

> **Novice tip:** if a program uses `if` regions, always use JSON or binary for output. QASM 2 simply cannot say some of the things qcc's IR can say.

---

## Command reference

```text
qcc compile <INPUT> [OPTIONS]   Compile / convert a circuit
qcc targets                     List built-in targets, bases, formats
qcc --help | --version
```

### Compile options

| Option | Meaning |
|---|---|
| `-i, --input <PATH>` | Input path (`-` = stdin). Alternative to the positional argument |
| `-o, --output <PATH>` | Output path (default stdout; `-` = stdout) |
| `--input-format auto\|qasm\|json\|binary` | Force an input format (default: auto-detect) |
| `-f, --format qasm\|json\|json-pretty\|binary` | Output format (default: inferred from extension, else QASM) |
| `--optimize` | Run peephole optimisation before transpilation |
| `--schedule` | Print ASAP/ALAP schedule information to stderr |
| `--oneq <FLOAT>` | One-qubit gate duration for scheduling (default 1.0) |
| `--twoq <FLOAT>` | Two-qubit gate duration (default 1.0) |
| `--measure <FLOAT>` | Measurement duration (default 1.0) |
| `--reset <FLOAT>` | Reset duration (default 1.0) |
| `-v, --verbose` | Print pipeline statistics to stderr |

### Target options

| Option | Meaning |
|---|---|
| `--target none\|line\|ring\|grid\|star\|complete\|custom` | Hardware topology (omit or `none` to skip transpilation) |
| `--qubits <N>` | Physical qubit count for line/ring/star/complete/custom |
| `--rows <R> --cols <C>` | Grid dimensions |
| `--edges <A-B,C-D,...>` | Custom coupling edges |
| `--basis u3-cx\|u3-cz\|rz-ry-cx\|rz-ry-cz\|rz-rx-cx\|rz-rx-cz` | Native gate basis (default `u3-cx`) |
| `--layout trivial\|greedy\|fixed` | Initial layout strategy (default `trivial`) |
| `--initial-layout P0,P1,...` | Explicit logical-to-physical layout (implies `fixed`) |
| `--keep-final-layout` | Do not restore the initial layout after routing (fewer SWAPs) |

---

## The pieces of the project

qcc is a Rust workspace of 14 crates. In plain English:

| Crate | Plain-English job |
|---|---|
| `qcc-core` | The internal representation of a circuit: compact, fast, thread-safe |
| `qcc-parse` | Reads QASM 2 text (and writes it back, within QASM 2's limits) |
| `qcc-format` | Lossless JSON and binary files for circuits |
| `qcc-pass` | The framework every optimisation plugs into |
| `qcc-opt` | Two safe simplifications: fuse single-qubit chains, cancel gate pairs |
| `qcc-synth` | Turns arbitrary unitary matrices into gate sequences for a target basis |
| `qcc-target` | Fits a circuit onto a machine: layout, routing, native gates, module splits |
| `qcc-sched` | Estimates when each operation happens and how long the circuit takes |
| `qcc-sim` | Simulators used to check the compiler's work |
| `qcc-verify` | Equivalence checkers: "do these two circuits do the same thing?" |
| `qcc-qec` | Error-correction codes, logical operations, physical lowering, noise |
| `qcc-decode` | Reference decoders: syndrome in, correction out |
| `qcc-certificate` | The 48-byte trust record attached to a correction |
| `qcc-cli` | The `qcc` command-line program |

Nothing here wraps an existing quantum SDK. The parsers, simulators, linear algebra and file formats are implemented in this workspace.

---

## Quantum error correction in qcc

For readers who want the next layer down.

- **Codes** (`StabilizerCode`): validated stabilizer definitions with canonical logical operators, CSS detection, and exact brute-force distance search. Built-ins: repetition codes, Steane [[7,1,3]], Shor [[9,1,3]], [[4,2,2]], hypergraph-product codes, and arbitrary CSS codes from parity-check matrices. The [[144,12,12]] gross code is constructed in `crates/qcc-qec/tests/gross_code.rs`.
- **Logical circuits** (`LogicalCircuit`): preparations, resets, logical Clifford gates, Pauli-product measurements, barriers, and nested `if` regions, independent of any particular code.
- **Lowering** maps a logical circuit onto a chosen code and layout: encoders with pivot corrections, transversal gates, ancilla-based logical measurement, conditional feedback, and magic-state injection for `T` gates.
- **Noise** (`NoiseModel`): per-location error rates for 1q/2q depolarising, bit/phase flips, measurement and reset errors, with deterministic seeded sampling and in-line noisy simulation.

Decoding and certificates sit on top of this; see the next section.

---

## Decoders and certificates

- `qcc_decode::Decoder` maps a syndrome (a list of check outcomes) to a Pauli correction.
- `LookupDecoder` is an exact minimum-weight table for small codes: it enumerates low-weight errors and stores the lightest correction per syndrome.
- `GreedyMatchingDecoder` is a deterministic graph matcher for CSS codes; its correction has the requested syndrome by construction, is verified on repetition and [[18,2,3]] toric codes, and rejects hyperedge codes with a clear error.
- `qcc_certificate::CertifiedDecoder` wraps any decoder and attaches a certificate. For codes of at most 9 qubits it enumerates all Pauli errors to get exact logical-class probabilities, then records whether the correction's class is the exact maximum-likelihood class.

The certificate record is 48 bytes, little-endian, with invariants enforced by `validate(deadline)` and CRC-32 integrity checks. A simulation harness measures statistical coverage (Hoeffding intervals) and sweeps single-bit corruptions of the record.

---

## Performance goals and measurements

qcc is designed for **10 million gates** on a laptop. The enforced budgets are:

| Property | Budget | Enforced by |
|---|---|---|
| IR memory | ≤ 64 bytes per gate (~25 measured) | `qcc-core` tests and `ir_scale` bench |
| Node size | 12 bytes | `qcc-core` test |
| Peephole optimisation, 10M gates | < 1 s | `peephole_scale` bench |
| QASM parsing, 10M gates | < 5 s, < 1 GB | `parse_scale` bench |
| Scheduling, 10M nodes | < 1 s | `schedule_scale` bench |
| End to end, 10M gates | < 2 GB RAM, a few minutes | `qcc` CLI measurements in the repo history |

Selected release-build measurements (Apple Silicon): parsing 10M gates takes 3.34 s using 238 MiB of IR; a full QASM -> optimise -> schedule -> binary pipeline over a synthetic 10M-node circuit takes 4.53 s at 808 MiB peak memory. See the milestone notes in `docs/` for complete tables. Always re-measure on your machine before quoting numbers.

---

## Limitations, honestly

- **Research prototype (0.1.0).** APIs will change. Do not build a product on it without expecting churn.
- **QASM 2 output is limited.** Guarded regions that QASM 2 cannot express produce an error, by design. Use JSON or binary.
- **Decoding is reference-grade, not state-of-the-art.** `LookupDecoder` is for small codes; `GreedyMatchingDecoder` is a deterministic baseline, not a maximum-likelihood decoder, and it rejects hyperedge codes.
- **Certificates are partial.** Implemented: the 48-byte record, invariants, CRCs, exact class certification for ≤9 qubits, a statistical-interval harness, and a record-corruption sweep. Not implemented: matching/LP dual bounds (level 1), streaming integration, escalation policies, FPGA measurement, and a composed decoder-failure budget.
- **Simulation is for checking, not discovery.** The statevector simulator stops at 30 qubits. The stabilizer simulator only handles Clifford circuits.
- **No hardware backend.** There is no pulse-level output and no vendor SDK integration.

---

## Project history (milestones)

| Milestone | What was built |
|---|---|
| M0 | Core IR, gate conventions, simulators, equivalence oracles |
| M1 / M1.5 | QASM 2 frontend, user gates, `opaque`, classical `if` |
| M2 | Pass manager and peephole optimiser |
| M3 | Unitary synthesis (1q, KAK, QSD) and native-basis lowering |
| M4 | Targets, layout, routing |
| M5 | Timing-aware scheduling (ASAP/ALAP) |
| M6 | CLI and lossless JSON/binary formats |
| M7 | Scale hardening: streaming I/O, 10M-gate budgets |
| M8 | Logical QEC IR, stabilizer codes, physical lowering |
| M9 | Magic states and fault injection |
| M10 | Decoder interface and reference decoders |
| M11+ | Hypergraph-product codes, sparse graph decoding, module partitioning, certificates (in progress) |

Design decisions, each with its rationale and obligations, live in [`docs/decisions.md`](docs/decisions.md). Architecture notes are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## For developers

```sh
cargo test --workspace                                   # correctness oracles
cargo test --workspace --all-features                    # + parallel determinism
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo fmt --all -- --check

cargo bench -p qcc-core --bench ir_scale
cargo bench -p qcc-sim --bench sim_scale
cargo bench -p qcc-parse --bench lexer_scale
cargo bench -p qcc-parse --bench parse_scale
cargo bench -p qcc-opt --bench peephole_scale
cargo bench -p qcc-sched --bench schedule_scale
cargo bench -p qcc-format --bench format_scale
```

Conventions worth knowing before contributing:

- **Matrix conventions are documented, not assumed.** Qubit `q` is bit `q` of the basis index (little-endian). Two-qubit matrices index rows as `2*bit_a + bit_b`. `cx(a, b)` has control `a`.
- **Guarded regions are sacred.** Passes must respect `IF ... END_IF` boundaries.
- **Determinism is a feature.** Parallel planning must be byte-identical to serial; stochastic APIs take seeded RNGs.
- **Certificates never change corrections.** Escalation may; certificates only label trust.
- **Schema changes bump versions.** JSON `qcc.circuit` v1, binary `QCCB` v1, certificate `CERT_VERSION`.
- **Record negative results.** A test that documents a limitation is a contribution.

To add a pass: implement the `Pass` trait (`prepare -> plan -> commit`), declare the analyses you need, emit a sparse `RewritePlan`, and add an oracle test plus a determinism test.

---

## Appendix A: every source file, explained

Paths are relative to the repository root. Tests and benchmarks are listed in Appendix B.

### `qcc-core`: the circuit representation

| File | What it does |
|---|---|
| `crates/qcc-core/src/lib.rs` | Crate root: documents the arena IR and re-exports the public API |
| `crates/qcc-core/src/gate.rs` | The 17 gate kinds, their arity, names, and exact matrices (`gate_matrix`), plus the matrix-convention rules |
| `crates/qcc-core/src/circuit.rs` | The compact arena `Circuit`: nodes, flat operand/parameter pools, `IF` condition table, builders, validation |
| `crates/qcc-core/src/random.rs` | Seeded deterministic random-circuit generators for tests and benchmarks |

### `qcc-parse`: reading QASM 2

| File | What it does |
|---|---|
| `crates/qcc-parse/src/lib.rs` | Crate root: lexer, parser, printer, gate library |
| `crates/qcc-parse/src/token.rs` | Token types, source spans, and the symbol interner |
| `crates/qcc-parse/src/lexer.rs` | Streaming lexer: turns bytes into tokens without loading the whole file |
| `crates/qcc-parse/src/ast.rs` | Expression trees for gate parameters (the only AST the front end keeps) |
| `crates/qcc-parse/src/error.rs` | Lexer and parser diagnostics with source positions |
| `crates/qcc-parse/src/qelib.rs` | Built-in `qelib1.inc` gate table and verified decompositions (`u1`, `u2`, `p`, `cy`, `ch`, `crz`, `ccx`, ...) |
| `crates/qcc-parse/src/parser.rs` | Recursive-descent parser: statements are lowered straight into `Circuit`; supports registers, broadcasts, user gates, `opaque`, and `if` |
| `crates/qcc-parse/src/printer.rs` | QASM 2 output writer; refuses guarded regions QASM 2 cannot express |

### `qcc-format`: lossless files

| File | What it does |
|---|---|
| `crates/qcc-format/src/lib.rs` | Crate root: format error types and the two format entry points |
| `crates/qcc-format/src/json.rs` | Canonical JSON (`qcc.circuit` v1): writer, reader, streaming variants; rejects non-finite numbers |
| `crates/qcc-format/src/binary.rs` | Compact binary (`QCCB` v1): little-endian tagged nodes preserving every `f64` bit pattern |

### `qcc-pass` and `qcc-opt`: transforming circuits

| File | What it does |
|---|---|
| `crates/qcc-pass/src/lib.rs` | Crate root: analysis, plan, manager, parallel map |
| `crates/qcc-pass/src/analysis.rs` | Read-only analyses and their cache; gate-depth metric; `WireIndex` per-wire adjacency |
| `crates/qcc-pass/src/plan.rs` | Sparse deterministic `RewritePlan` and its rebuild-based `apply` |
| `crates/qcc-pass/src/manager.rs` | The `Pass` trait (`prepare -> plan -> commit`) and `PassManager` |
| `crates/qcc-pass/src/parallel.rs` | Order-preserving parallel map; identical output with or without rayon |
| `crates/qcc-opt/src/lib.rs` | Peephole pipeline driver: `Fuse1q`, then `CancelPairs`, to a fixpoint |
| `crates/qcc-opt/src/fuse.rs` | Fuses maximal single-qubit chains into one `U3` (or nothing) |
| `crates/qcc-opt/src/cancel.rs` | Cancels adjacent self-inverse two-qubit gate pairs (`cx`, `cz`, `swap`) |
| `crates/qcc-opt/src/u3.rs` | 2x2 matrix helpers and ZYZ/`U3` extraction for fusion |

### `qcc-synth`: arbitrary unitaries to gates

| File | What it does |
|---|---|
| `crates/qcc-synth/src/lib.rs` | Crate root: public synthesis APIs and the little-endian/kron boundary rule |
| `crates/qcc-synth/src/matrix.rs` | Dense complex matrices in kron ordering, with the bit-reversal boundary converters |
| `crates/qcc-synth/src/linalg.rs` | From-scratch dense linear algebra: Jacobi eigensolvers, one-sided Jacobi SVD, cosine-sine decomposition |
| `crates/qcc-synth/src/one_qubit.rs` | Single-qubit ZYZ/`U3` extraction from a 2x2 unitary |
| `crates/qcc-synth/src/kak.rs` | Optimal two-qubit synthesis via the KAK decomposition (0-3 CX by Weyl coordinates) |
| `crates/qcc-synth/src/qsd.rs` | Quantum Shannon decomposition for n-qubit unitaries, with KAK as the base case |
| `crates/qcc-synth/src/native.rs` | Lowering any circuit to a chosen native basis, preserving measurements, resets, barriers and guarded regions |

### `qcc-target` and `qcc-sched`: fitting to hardware

| File | What it does |
|---|---|
| `crates/qcc-target/src/lib.rs` | Crate root: `transpile` (layout -> route -> native lowering -> restore) and error types |
| `crates/qcc-target/src/topology.rs` | `CouplingMap`: undirected hardware graphs, with line/ring/grid/star/complete presets |
| `crates/qcc-target/src/layout.rs` | Injective logical-to-physical layouts; trivial, greedy, and fixed strategies |
| `crates/qcc-target/src/route.rs` | Deterministic shortest-path routing with SWAP insertion; guard-safe undoing |
| `crates/qcc-target/src/target.rs` | `Target` = coupling map + native basis, with compliance checking |
| `crates/qcc-target/src/restore.rs` | Appends SWAPs to restore the initial layout after routing |
| `crates/qcc-target/src/partition.rs` | Splits a circuit across hardware modules; cross-module gates are reported, never duplicated |
| `crates/qcc-sched/src/lib.rs` | Crate root: schedule result types and the `makespan` helper |
| `crates/qcc-sched/src/timing.rs` | `TimingModel`: per-operation durations; barriers and markers take zero time |
| `crates/qcc-sched/src/schedule.rs` | ASAP (forward) and ALAP (backward) list scheduling with slack and criticality |

### `qcc-sim` and `qcc-verify`: checking the work

| File | What it does |
|---|---|
| `crates/qcc-sim/src/lib.rs` | Crate root: shared condition evaluation and both simulator entry points |
| `crates/qcc-sim/src/statevector.rs` | Dense statevector simulator for arbitrary circuits (≤30 qubits), with measurement/reset and `if` execution |
| `crates/qcc-sim/src/stabilizer.rs` | Aaronson-Gottesman stabilizer tableau simulator for Clifford circuits at scale |
| `crates/qcc-verify/src/lib.rs` | Oracles: full-unitary equivalence up to global phase (≤8 qubits) and stabilizer-vs-statevector state checks |

### `qcc-qec`: error correction

| File | What it does |
|---|---|
| `crates/qcc-qec/src/lib.rs` | Crate root: codes, logical IR, layout, lowering, noise, Pauli algebra |
| `crates/qcc-qec/src/pauli.rs` | Packed `PauliString` algebra (X/Z bit vectors plus exact phase exponent) with parsing |
| `crates/qcc-qec/src/gf2.rs` | Exact GF(2) linear algebra over packed bit vectors: RREF, nullspaces, span tests |
| `crates/qcc-qec/src/code.rs` | `StabilizerCode`: validation, CSS detection, logical operators, distance search, built-in codes, CSS and hypergraph-product constructors |
| `crates/qcc-qec/src/logical.rs` | `LogicalCircuit` IR: logical preparations, Clifford gates, Pauli-product measurements, nested `if` regions |
| `crates/qcc-qec/src/layout.rs` | `QecLayout`: assigns logical qubits to code blocks and physical ranges (data + ancillas) |
| `crates/qcc-qec/src/lower.rs` | Lowers a logical circuit to physical gates: encoders, transversal gates, measurements, magic-state injection/teleportation |
| `crates/qcc-qec/src/noise.rs` | `NoiseModel`, seeded fault sampling, and in-line noisy statevector simulation |

### `qcc-decode` and `qcc_certificate`: syndrome to correction to trust

| File | What it does |
|---|---|
| `crates/qcc-decode/src/lib.rs` | The `Decoder` trait, `syndrome_of`, and round-to-round `detection_events` |
| `crates/qcc-decode/src/lookup.rs` | `LookupDecoder`: exact minimum-weight table for small codes (deterministic tie-breaking) |
| `crates/qcc-decode/src/graph.rs` | CSS decoder graph and `GreedyMatchingDecoder`: deterministic Dijkstra matching with syndrome-correct corrections by construction |
| `crates/qcc_certificate/src/lib.rs` | Crate root: the certificate re-exports and the "never changes the correction" rule |
| `crates/qcc_certificate/src/certificate.rs` | The 48-byte record, little-endian layout, levels/statuses/flags, `validate`, CRC-32, Q16.16/Q0.16 helpers |
| `crates/qcc_certificate/src/exact.rs` | Exact class probabilities by full Pauli enumeration (≤9 qubits) and `CertifiedDecoder` |
| `crates/qcc_certificate/src/harness.rs` | Statistical coverage experiment (Hoeffding intervals) and the record bit-flip fault sweep |

### `qcc-cli`

| File | What it does |
|---|---|
| `crates/qcc-cli/src/main.rs` | The `qcc` binary (~740 lines): hand-written argument parsing, input auto-detection, pipeline orchestration, output writing, `targets` listing |

---

## Appendix B: tests and benchmarks

Tests are the executable specification. Notable suites:

| Area | Where | What it proves |
|---|---|---|
| Core IR and gates | `crates/qcc-core/` tests | Node size, memory budget, matrix conventions, determinism |
| Parser | `crates/qcc-parse/tests/` (`lexer`, `parser`, `qelib`, `m15_gates`, `m15_if`, `roundtrip`, `semantics`, `expr`, `fuzz_smoke`) | Tokenisation, lowering, gate decompositions, user gates, guards, round-trips |
| Optimiser | `crates/qcc-opt/tests/` | Oracle equivalence, idempotence, parallel = serial output |
| Synthesis | `crates/qcc-synth/tests/` | KAK optimality, QSD correctness, native-basis lowering |
| Targeting | `crates/qcc-target/tests/` | Routing, layout restoration, module partitioning |
| Scheduling | `crates/qcc-sched/tests/` | ASAP/ALAP correctness on guarded circuits |
| Formats | `crates/qcc-format/tests/roundtrip.rs` | Lossless JSON/binary round-trips, exact float bits |
| QEC | `crates/qcc-qec/tests/lowering.rs`, `noise.rs`, `gross_code.rs` | End-to-end lowering, fault statistics, the [[144,12,12]] code |
| Decoding | `crates/qcc-decode/tests/memory.rs` | Noiseless never fails, single errors corrected, logical rate suppressed, seeded determinism |
| CLI | `crates/qcc-cli/tests/cli.rs` | End-to-end compile/convert behaviour |

Benchmarks (release profile, `cargo bench -p <crate> --bench <name>`): `ir_scale`, `sim_scale`, `lexer_scale`, `parse_scale`, `peephole_scale`, `schedule_scale`, `format_scale`. Each prints timings and memory figures comparable to the budgets above; re-run them on your machine rather than trusting published numbers.

---

## Appendix C: glossary

- **Arena IR**: a circuit stored as flat indexed arrays instead of a tree of objects; cheap to share across threads.
- **ASAP / ALAP**: as-soon-as-possible / as-late-as-possible scheduling.
- **Certificate**: a small fixed-format record stating what is known about a decoder correction.
- **Clbit**: a classical bit holding a measurement outcome.
- **Coupling map**: which physical qubits are directly linked.
- **CSS code**: a stabilizer code whose checks separate into pure-X and pure-Z types.
- **Decoder**: classical map from syndrome measurements to a correction.
- **Detection event**: a change between consecutive syndrome rounds.
- **Gate**: one operation on one or two qubits.
- **Guarded region**: operations executed only if a classical condition holds (`IF ... END_IF`).
- **Layout**: assignment of logical qubits to physical qubits.
- **Logical qubit**: an error-corrected qubit encoded in many physical qubits.
- **Makespan**: total scheduled duration of a circuit.
- **Native basis**: the gate vocabulary a target machine actually implements.
- **Routing**: inserting SWAPs so gates act on neighbouring qubits.
- **Schedule**: start/end times for every operation.
- **Stabilizer**: a check operator whose +1 eigenspace defines the code.
- **Syndrome**: the pattern of check outcomes revealing where errors are.
- **Transpile**: layout + route + native lowering for a target.
- **Unitary**: a reversible quantum operation described by a matrix.

---

*Design rationale and forward obligations: [`docs/decisions.md`](docs/decisions.md). Architecture notes: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). The workspace declares the license expression `MIT OR Apache-2.0` in `Cargo.toml`; check the repository for license files at release time.*
