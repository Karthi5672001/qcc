//! Deterministic fuzz smoke test: the parser must never panic and must never
//! return a circuit that fails validation, no matter what bytes it is given.

use qcc_parse::parse_str;

/// Tiny deterministic LCG so the smoke test is reproducible without extra deps.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

const PIECES: &[&str] = &[
    "OPENQASM",
    "2.0",
    "3.0",
    "2",
    ";",
    "include",
    "\"qelib1.inc\"",
    "\"x\"",
    "qreg",
    "creg",
    "q",
    "c",
    "r",
    "[",
    "]",
    "h",
    "cx",
    "u3",
    "u1",
    "rx",
    "cy",
    "ccx",
    "rzz",
    "(",
    ")",
    ",",
    "-",
    ">",
    "->",
    "==",
    "=",
    "pi",
    "sin",
    "cos",
    "sqrt",
    "if",
    "gate",
    "opaque",
    "measure",
    "reset",
    "barrier",
    "0",
    "1",
    "42",
    "70000",
    "/*",
    "*/",
    "//",
    "\n",
    " ",
    "\t",
    ".",
    "e",
    "x",
    "@",
    "\"",
    "π",
    "é",
    "9999999999999999999999",
    "0.5",
    "1e-3",
    "-+",
    "foo",
    "{",
    "}",
];

const VALID: &str = "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg q[3];
creg c[3];
h q[0];
cx q[0], q[1];
u3(0.1, -0.2, pi/2) q[2];
barrier q;
measure q -> c;
";

fn exercise(src: &str) {
    // Must not panic; if parsing succeeds, the circuit must be valid.
    if let Ok(c) = parse_str(src) {
        assert_eq!(c.validate(), Ok(()), "invalid circuit from {src:?}");
    }
}

#[test]
fn random_token_soup_never_panics() {
    let mut rng = Lcg(0x1234_5678_9abc_def0);
    for _ in 0..4000 {
        let len = 1 + rng.below(40);
        let mut src = String::new();
        for _ in 0..len {
            src.push_str(PIECES[rng.below(PIECES.len())]);
        }
        exercise(&src);
    }
}

#[test]
fn random_unicode_never_panics() {
    let mut rng = Lcg(0x0fed_cba9_8765_4321);
    for _ in 0..2000 {
        let len = rng.below(60);
        let mut src = String::new();
        for _ in 0..len {
            let code = match rng.below(4) {
                0 => 0x20 + rng.below(0x5f) as u32, // printable ASCII
                1 => [0x09, 0x0a, 0x0d][rng.below(3)],
                2 => 0x80 + rng.below(0x7f0) as u32,
                _ => rng.below(0x11000) as u32,
            };
            if let Some(ch) = char::from_u32(code) {
                src.push(ch);
            }
        }
        exercise(&src);
    }
}

#[test]
fn mutations_of_a_valid_program_never_panic() {
    let mut rng = Lcg(0xdead_beef_cafe_f00d);
    let chars: Vec<char> = VALID.chars().collect();
    for _ in 0..3000 {
        let mut mutated: Vec<char> = chars.clone();
        let edits = 1 + rng.below(6);
        for _ in 0..edits {
            let pos = rng.below(mutated.len() + 1);
            match rng.below(3) {
                0 if pos < mutated.len() => {
                    mutated.remove(pos);
                }
                1 => {
                    let piece = PIECES[rng.below(PIECES.len())];
                    let insert: Vec<char> = piece.chars().collect();
                    mutated.splice(pos..pos, insert);
                }
                _ if pos < mutated.len() => {
                    mutated[pos] = (0x20 + rng.below(0x5f) as u32) as u8 as char;
                }
                _ => {}
            }
        }
        let src: String = mutated.into_iter().collect();
        exercise(&src);
    }
}
