# qcc

`qcc` is a quantum circuit compiler written in Rust. You give it a circuit
(QASM 2, or qcc's own JSON/binary formats), and it can:

- simplify the circuit,
- rewrite it for a particular machine (only gates that machine supports, and
  only between qubits that are physically connected),
- estimate how long it would take to run,
- write the result back out in QASM, JSON, or a compact binary format.

Underneath that it also has the pieces needed for error correction: stabilizer
codes, lowering logical circuits to physical ones, noise injection, reference
decoders (lookup, graph matching, spacetime matching), and certificate records
that a decoder can attach to its correction. Compiled circuits can carry
`decode` points with a certificate policy, and the simulators call a
`DecodeHandler` there.

This is a research prototype (0.1.0), built from scratch. It does not wrap
Qiskit, TKET or any other SDK. The parser, optimiser, synthesiser, simulators
and file formats in this repo are the real thing, which also means some parts
are deliberately incomplete. The limitations section near the bottom says
which ones, so you don't waste an afternoon finding out the hard way.

## Build it, run something

The Rust toolchain is pinned to 1.101.0 in `rust-toolchain.toml`; `rustup` installs it automatically on first use. Besides Rust, nothing is needed.

```sh
git clone https://github.com/Karthi5672001/qcc.git
cd qcc

cargo test --workspace          # check everything still works
```

Compile the Bell pair example:

```sh
cargo run -q -p qcc-cli --bin qcc -- compile examples/bell.qasm \
    --target line --qubits 2 --optimize --schedule -v
```

You'll get a few lines of statistics on stderr, then the rewritten circuit
on stdout. The `h` gate has become a `u3` because the default target basis
only speaks `u3` and `cx`. That translation is most of what a compiler does.

## The examples

There are three small programs in `examples/`. They are meant to be read,
not just run.

`bell.qasm` is the smallest useful quantum program: put qubit 0 into
superposition, entangle qubit 1 with it, measure both.

```qasm
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0],q[1];
measure q -> c;
```

`teleport.qasm` does teleportation. The interesting part is in the middle:
it measures two qubits and then *conditionally* applies an X or a Z to the
third qubit depending on the results. In qcc's internal representation those
conditionals are explicit `if ... endif` regions. QASM 2 can only express a
very restricted form of that, so if you want to keep the program intact,
convert it to JSON or binary:

```sh
# human-readable, good for debugging
cargo run -q -p qcc-cli --bin qcc -- compile examples/teleport.qasm --format json-pretty

# compact, preserves everything bit-for-bit
cargo run -q -p qcc-cli --bin qcc -- compile examples/teleport.qasm --format binary -o teleport.qcc
cargo run -q -p qcc-cli --bin qcc -- compile teleport.qcc --format qasm
```

`routing.qasm` applies a CNOT to qubits 0 and 2 on a machine where only
neighbours are connected. The compiler inserts SWAPs to bring them together
and puts everything back afterwards. Run it and look at the `swaps=2` in the
verbose output; then compare with `--keep-final-layout`, which skips putting
things back.

Two more examples live in the test suite rather than `examples/`:

- `crates/qcc-qec/tests/gross_code.rs` builds the [[144,12,12]] gross code
  from Bravyi et al. (Nature 2024) and runs it through the public stabilizer
  API.
- `crates/qcc-sim/tests/heisenberg.rs` Trotter-steps a 4-site Heisenberg
  chain (a toy magnetic material) and compares against exact evolution.
  Halving the step size quarters the error, as it should.

## Words we use a lot

If terms like "layout" or "syndrome" are new to you, this is the short
version. The long version is in `docs/decisions.md`.

A **qubit** is one quantum bit. A **gate** acts on one or two of them (`h`,
`cx`, `u3`, ...). A **circuit** is the ordered list of gates plus
measurements and resets. Measuring a qubit gives a classical 0 or 1, stored
in a classical bit. A later gate can be guarded by that bit: "only run this
if the measurement said 1".

A **target** is a specific machine: a set of physical qubits, a graph saying
which pairs are connected, and a native gate set. qcc ships with line, ring,
grid, star, complete and custom topologies, and six native bases (`u3-cx` is
the default).

**Layout** chooses which physical qubit each of your logical qubits sits on.
**Routing** inserts SWAP gates so that every two-qubit gate ends up between
neighbours. **Scheduling** assigns start/end times and reports the total
time (the *makespan*); qcc computes both earliest-start and latest-start
schedules so you can see which operations are critical.

**Simulation** here means the in-repo checkers, not a product feature. There
is a statevector simulator for arbitrary circuits up to 30 qubits, and a
stabilizer simulator that handles Clifford circuits on thousands of qubits.
Both know about measurements, resets and `if` regions, and they consume
randomness in the same order, which is what makes the tests below meaningful.

**Error correction** is the layer underneath. One logical qubit is spread
over many physical qubits. The checks you measure are called **stabilizers**;
their outcomes are the **syndrome**. A **decoder** looks at the syndrome and
guesses a correction. qcc has logical-level circuits, code definitions (with
validation and logical operators worked out for you), lowering to physical
gates, and a noise model for injecting faults.

A **certificate** is a 48-byte record a decoder can attach to its correction.
It does not change the correction. It records bounds on its cost, a margin
between logical classes, confidence, identifiers, and checksums, so a caller
can tell how much to trust the answer. There are four kinds of evidence:

- level 2: exact logical-class probabilities for small codes (≤9 qubits),
  which say whether the correction had the right class, or class-aware
  spacetime decisions (minimum weight per logical class with multiplicity
  tie-breaking; certified optimal or flagged ambiguous);
- level 1: a certified lower bound on the weight of any consistent correction
  (exact minimum weight for up to 16 defects, nearest-defect dual above),
  giving a certified optimality gap — also over the spacetime graph, so
  measurement-error corrections are covered;
- level 3: statistical class intervals (Hoeffding) with a confidence and a
  conservative margin bound, plus a per-class interval side table keyed by
  the record's `parent_id` — available for code capacity and for repeated-round
  syndromes calibrated against an exact small-instance edge oracle;
- level 4: 32-byte fault-event records for classical decoder faults, plus a
  seeded decoder-state fault-injection campaign (memory, message, stale data,
  control, queue timeout, interface) with Wilson intervals.

A compiled circuit can carry **decode points** with a certificate policy
(decoder id, deadline, gap threshold, escalation target). `qcc compile
--certify` inserts them, and the simulators call a `DecodeHandler` at each one
so a controller can commit, escalate, flag or abort. There is also a spacetime
decoder for repeated-round measurement errors with a class-aware mode
(`decode_classified`) and a certificate wrapper (`SpacetimeCertifiedDecoder`)
that flags equal-weight class ties as ambiguous and can also emit a spacetime
level-1 dual record, plus a combined X/Z mode (`CssSpacetimeDecoder`) and a
two-sector certificate pair (`CssSpacetimeCertifiedDecoder`) for graphlike CSS
codes under depolarising noise. Repeated-round level-3 records come from
Hoeffding intervals sampled from an exact edge-enumeration distribution for
small instances.
Circuit-level noise experiments use the real `NoiseModel` faults on a
stabilizer simulator (repetition 3/5/7, plus Shor and toric scaling), and the
queue model takes either modelled latency costs or measured wall-clock decode
service times. `compose_failure_budget` combines the logical risk, the Wilson
upper bound on silent logical decoder faults and the queue timeout rate into
a conservative union-bound failure budget. Measurement-error-aware level-1/3
certificates, measured hardware latency and FPGA support are not there yet.

## How a compile actually goes

```text
parse (QASM / JSON / binary)
  -> optional peephole optimisation
  -> optional transpile: layout, routing, native-basis lowering
  -> optional layout restoration
  -> optional schedule report
  -> write QASM / JSON / binary
```

The QEC path is separate and below this one:

```text
LogicalCircuit -> lower() -> physical Circuit -> inject noise
  -> decode point (DecodeHandler) -> correction + certificate
```

Adding `--certify` to a compile places decode points after every barrier and at
the end, with a sidecar manifest (`<output>.cert.json` unless `--manifest` is
given).

Input format is detected automatically. Output format follows the file
extension, or `--format` if you give one.

One warning that will save you time: if your program contains `if` regions,
do not ask for QASM 2 output unless they are the simple kind QASM 2 can
express. qcc will refuse rather than quietly change what your program means.
Use JSON or binary instead.

## Command line

```text
qcc compile <INPUT> [OPTIONS]
qcc targets
```

The flags worth knowing:

| Flag | What it does |
|---|---|
| `-o, --output <PATH>` | Write to a file instead of stdout (`-` is stdout) |
| `-f, --format qasm\|json\|json-pretty\|binary` | Output format |
| `--optimize` | Run the peephole optimiser first |
| `--schedule` | Print schedule/makespan info to stderr |
| `-v` | Print pipeline statistics to stderr |
| `--target line\|ring\|grid\|star\|complete\|custom\|none` | Machine topology |
| `--qubits / --rows / --cols / --edges` | Size and shape of that machine |
| `--basis u3-cx\|...` | Native gate vocabulary |
| `--layout trivial\|greedy\|fixed`, `--initial-layout` | Where logical qubits start |
| `--keep-final-layout` | Skip restoring the starting layout after routing |
| `--certify` | Insert certificate decode points (after barriers and at the end) |
| `--manifest <PATH>` | Write the certificate manifest JSON (default `<output>.cert.json`) |
| `--decode-deadline`, `--decoder-id`, `--escalate-to`, `--model-id`, `--gap-threshold`, `--decode-duration` | Certificate policy and modelled decode latency |

`qcc targets` prints the built-in options. `qcc compile --help` is the
authoritative list.

## What's in the repo

Roughly, from the bottom up:

```text
qcc-core          circuit IR: gates, arena, validation, random test circuits
qcc-parse         QASM 2 lexer/parser/printer, built-in gate library
qcc-format        lossless JSON and binary circuit files, streaming versions
qcc-pass          pass trait (prepare -> plan -> commit), analyses, rewrite plans
qcc-opt           peephole optimiser: fuse 1q chains, cancel gate pairs
qcc-synth         unitaries to gates: 1q extraction, KAK, QSD, native lowering
qcc-target        coupling maps, layout, routing, module partitioning
qcc-sched         ASAP/ALAP scheduling and timing model
qcc-sim           statevector + stabilizer simulators (the oracles)
qcc-verify        unitary equivalence and state checks
qcc-qec           stabilizer codes, logical IR, physical lowering, noise
qcc-decode        Decoder trait, lookup and greedy graph decoders, spacetime decoder
                  with class-aware degenerate mode
qcc-certificate   certificate records (levels 0-4), spacetime class
                  certificates, decode-point manifest parser, controller
                  harness, decode queue
qcc-cli           the qcc binary
```

A file-by-file tour used to live here; it moved to `docs/ARCHITECTURE.md`
because listing 60 files in a README mostly helps people who already know
the codebase. Start with each crate's `src/lib.rs`: the module docs there
are written to be read top to bottom.

Key conventions, because they bite newcomers:

- Qubit `q` is bit `q` of the basis index. Two-qubit matrices are indexed
  `2*bit_a + bit_b`, first operand is the high bit. `cx(a, b)` means control
  `a`, target `b`.
- Classical registers are little-endian (`c[0]` is the least significant bit).
- Guarded `if` regions are never rewritten across by a pass.
- Parallel planning is required to produce byte-identical output to serial.
- Anything randomised takes a seeded RNG. No hidden entropy sources.

## Performance, briefly

The original design target was 10 million gates in a few minutes on a
laptop, under about 2 GB of memory. The budgets that are actually enforced
in tests: IR at most 64 bytes per gate (about 25 measured), peephole under a
second at 10M gates, parsing 10M gates under 5 s, scheduling 10M nodes under
a second. End-to-end measurements from the M7 milestone (release build,
Apple Silicon) put a 10M-node QASM -> optimise -> schedule -> binary run at
about 4.5 s and 800 MB. Bench commands are in the developer section below;
please re-run them on your machine instead of quoting these.

## Honest limitations

- It's a prototype. APIs move. There is no vendor backend and no pulse-level
  output.
- QASM 2 output is intentionally limited (see above).
- The decoders are reference implementations. `LookupDecoder` is exact but
  only for small codes. `GreedyMatchingDecoder` and `SpacetimeDecoder` are
  minimum-weight baselines for graphlike CSS codes; the spacetime decoder's
  class-aware mode breaks equal-weight class ties by matching multiplicity
  (exact per-class DP up to 12 defects and 6 logical qubits), but it is a
  degenerate minimum-weight decoder, not an exact partition-function
  maximum-likelihood decoder. `CssSpacetimeDecoder` decodes X and Z sectors
  independently (ignoring Y correlations) and needs a graphlike code with both
  check types; repetition codes use the single-sector decoder. All of these
  matchers reject hyperedge codes outright (Steane needs the lookup decoder).
- Certificates are reference-grade. Implemented: the 48-byte record with
  invariants and CRCs, exact class certification (≤9 qubits), weight bounds
  that are exact for up to 16 defects and use the nearest-defect matching dual
  above, class-aware spacetime certificates (optimal or ambiguous class with
  multiplicity tie-breaking), sampled statistical interval records with a
  per-class side table keyed by `parent_id`, repeated-round measurement-error-
  aware level-1/2/3 records (spacetime dual bound, class-aware and two-sector
  CSS certificates, statistical records from exact small-instance edge
  enumeration), 32-byte fault-event records and a seeded decoder-state fault
  campaign, a union-bound failure budget over logical risk, silent-logical
  fault rate and queue timeout rate, and decode-point policies with a manifest.
  Not implemented: full LP/blossom dual certificates, scalable repeated-round
  level-3 sampling beyond the tiny exact edge oracle, a single combined
  two-sector record format, a joint-probability budget model, and FPGA support.
- Circuit-level experiments are stabilizer-simulated with a uniform noise
  model, not a full threshold study. Decoder latency numbers come from
  wall-clock timing on one development host converted at an assumed 1 GHz
  clock; they are not hardware cycles.
- Colour-code decoding is not implemented.

## Development

```sh
cargo test --workspace
cargo test --workspace --all-features     # also checks parallel == serial output
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo fmt --all -- --check

cargo bench -p qcc-core --bench ir_scale
cargo bench -p qcc-parse --bench parse_scale
cargo bench -p qcc-opt --bench peephole_scale
cargo bench -p qcc-sched --bench schedule_scale
cargo bench -p qcc-format --bench format_scale
cargo bench -p qcc-certificate --bench decode_queue
```

If you add a pass, it needs three things: a `Pass` implementation, an oracle
test against `qcc-verify`, and a determinism check. If you change a serialised
format, bump its version and keep the old reader honest. Design decisions and
their reasons are in `docs/decisions.md`; read the relevant entry before
arguing with it.

## Status

M0-M10 are done (IR, front end, passes, synthesis, targets, scheduling,
formats, scale hardening, logical QEC, magic states and noise, decoders).
M11+ is in progress: hypergraph-product codes, graph and spacetime decoding
(including combined CSS X/Z decoding), module partitioning, decode-point
integration, certificate levels 0-4 (including measurement-error-aware
repeated-round certificates, a level-3 per-class side table, seeded fault
campaigns and a composed failure budget), the decode queue, and circuit-level
noise scaling. `Cargo.toml` declares `MIT OR Apache-2.0`;
there are no standalone license files in the tree yet, which is on the list
to fix before any release.
