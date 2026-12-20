//! Executable specification for the qcc QASM lexer.
//!
//! `Lexer::next_token` starts as a `todo!()`; these tests are the definition
//! of done for that implementation.

use qcc_parse::{Interner, LexError, Lexer, Span, TokenKind};
use std::io::{BufRead, Read};

/// Token kinds with identifiers and strings resolved to owned text, so tests
/// can read naturally and don't depend on interner numbering.
#[derive(Clone, Debug, PartialEq)]
enum T {
    Ident(String),
    Str(String),
    Int(u64),
    Float(f64),
    Semi,
    Comma,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Arrow,
    EqEq,
    Eof,
}

fn conv(kind: TokenKind, interner: &Interner) -> T {
    match kind {
        TokenKind::Ident(s) => T::Ident(interner.resolve(s).to_owned()),
        TokenKind::Str(s) => T::Str(interner.resolve(s).to_owned()),
        TokenKind::Int(v) => T::Int(v),
        TokenKind::Float(v) => T::Float(v),
        // Exhaustive match: a new TokenKind forces these tests to be updated.
        TokenKind::Semicolon => T::Semi,
        TokenKind::Comma => T::Comma,
        TokenKind::LParen => T::LParen,
        TokenKind::RParen => T::RParen,
        TokenKind::LBracket => T::LBracket,
        TokenKind::RBracket => T::RBracket,
        TokenKind::LBrace => T::LBrace,
        TokenKind::RBrace => T::RBrace,
        TokenKind::Plus => T::Plus,
        TokenKind::Minus => T::Minus,
        TokenKind::Star => T::Star,
        TokenKind::Slash => T::Slash,
        TokenKind::Caret => T::Caret,
        TokenKind::Arrow => T::Arrow,
        TokenKind::EqEq => T::EqEq,
        TokenKind::Eof => T::Eof,
    }
}

fn lex_reader<R: BufRead>(mut lx: Lexer<R>) -> Result<Vec<(T, Span)>, LexError> {
    let mut out = Vec::new();
    loop {
        let tok = lx.next_token()?;
        let eof = tok.kind == TokenKind::Eof;
        out.push((conv(tok.kind, lx.interner()), tok.span));
        if eof {
            break;
        }
    }
    Ok(out)
}

fn lex(src: &str) -> Result<Vec<(T, Span)>, LexError> {
    lex_reader(Lexer::new(src.as_bytes()))
}

fn kinds(src: &str) -> Vec<T> {
    lex(src).unwrap().into_iter().map(|(t, _)| t).collect()
}

fn id(s: &str) -> T {
    T::Ident(s.to_owned())
}

fn st(s: &str) -> T {
    T::Str(s.to_owned())
}

fn at(t: T, line: u32, col: u32) -> (T, Span) {
    (t, Span::new(line, col))
}

#[test]
fn keywords_and_simple_declarations() {
    assert_eq!(
        kinds("OPENQASM 2.0; include \"qelib1.inc\"; qreg q[5]; creg c[2];"),
        vec![
            id("OPENQASM"),
            T::Float(2.0),
            T::Semi,
            id("include"),
            st("qelib1.inc"),
            T::Semi,
            id("qreg"),
            id("q"),
            T::LBracket,
            T::Int(5),
            T::RBracket,
            T::Semi,
            id("creg"),
            id("c"),
            T::LBracket,
            T::Int(2),
            T::RBracket,
            T::Semi,
            T::Eof,
        ]
    );
}

#[test]
fn all_operators_and_punctuation() {
    assert_eq!(
        kinds("+ - * / ^ ; , ( ) [ ] { } -> =="),
        vec![
            T::Plus,
            T::Minus,
            T::Star,
            T::Slash,
            T::Caret,
            T::Semi,
            T::Comma,
            T::LParen,
            T::RParen,
            T::LBracket,
            T::RBracket,
            T::LBrace,
            T::RBrace,
            T::Arrow,
            T::EqEq,
            T::Eof,
        ]
    );
}

#[test]
fn gate_statements() {
    assert_eq!(
        kinds("h q[0]; cx q[0],q[1]; u3(0.1, -0.2, 0.3) q[0];"),
        vec![
            id("h"),
            id("q"),
            T::LBracket,
            T::Int(0),
            T::RBracket,
            T::Semi,
            id("cx"),
            id("q"),
            T::LBracket,
            T::Int(0),
            T::RBracket,
            T::Comma,
            id("q"),
            T::LBracket,
            T::Int(1),
            T::RBracket,
            T::Semi,
            id("u3"),
            T::LParen,
            T::Float(0.1),
            T::Comma,
            T::Minus,
            T::Float(0.2),
            T::Comma,
            T::Float(0.3),
            T::RParen,
            id("q"),
            T::LBracket,
            T::Int(0),
            T::RBracket,
            T::Semi,
            T::Eof,
        ]
    );
}

#[test]
fn numbers() {
    assert_eq!(
        kinds("0 42 18446744073709551615 2.0 .5 5. 1e5 1E+5 2.5e-3 0.0001 3e0"),
        vec![
            T::Int(0),
            T::Int(42),
            T::Int(u64::MAX),
            T::Float(2.0),
            T::Float(0.5),
            T::Float(5.0),
            T::Float(1e5),
            T::Float(1e5),
            T::Float(2.5e-3),
            T::Float(0.0001),
            T::Float(3.0),
            T::Eof,
        ]
    );
}

#[test]
fn numbers_adjacent_to_punctuation() {
    // No whitespace required around numbers.
    assert_eq!(
        kinds("q[0];u3(1,2,3)q[1];"),
        vec![
            id("q"),
            T::LBracket,
            T::Int(0),
            T::RBracket,
            T::Semi,
            id("u3"),
            T::LParen,
            T::Int(1),
            T::Comma,
            T::Int(2),
            T::Comma,
            T::Int(3),
            T::RParen,
            id("q"),
            T::LBracket,
            T::Int(1),
            T::RBracket,
            T::Semi,
            T::Eof,
        ]
    );
}

#[test]
fn identifiers() {
    assert_eq!(
        kinds("q q0 my_reg OPENQASM U3 _x a1_b2 qreg1"),
        vec![
            id("q"),
            id("q0"),
            id("my_reg"),
            id("OPENQASM"),
            id("U3"),
            id("_x"),
            id("a1_b2"),
            id("qreg1"),
            T::Eof,
        ]
    );
}

#[test]
fn identifiers_are_interned() {
    let mut lx = Lexer::new(&b"foo bar foo"[..]);
    let a = lx.next_token().unwrap();
    let b = lx.next_token().unwrap();
    let c = lx.next_token().unwrap();
    let (TokenKind::Ident(sa), TokenKind::Ident(sb), TokenKind::Ident(sc)) =
        (a.kind, b.kind, c.kind)
    else {
        panic!("expected three identifiers, got {a:?}, {b:?}, {c:?}");
    };
    assert_eq!(sa, sc, "repeated identifier must reuse the same symbol");
    assert_ne!(sa, sb);
    assert_eq!(lx.interner().resolve(sa), "foo");
    assert_eq!(lx.interner().resolve(sb), "bar");
    assert_eq!(lx.interner().len(), 2);
}

#[test]
fn string_literals() {
    assert_eq!(
        kinds("\"qelib1.inc\" \"a b\" \"\""),
        vec![st("qelib1.inc"), st("a b"), st(""), T::Eof]
    );
    // No whitespace needed after the string.
    assert_eq!(
        kinds("include\"qelib1.inc\";"),
        vec![id("include"), st("qelib1.inc"), T::Semi, T::Eof]
    );
}

#[test]
fn line_comments() {
    assert_eq!(
        kinds("// leading comment\nqreg q[1]; // trailing\n\t// indented\n"),
        vec![
            id("qreg"),
            id("q"),
            T::LBracket,
            T::Int(1),
            T::RBracket,
            T::Semi,
            T::Eof,
        ]
    );
    // A line comment at the very end of input with no trailing newline.
    assert_eq!(
        kinds("h q; // end"),
        vec![id("h"), id("q"), T::Semi, T::Eof]
    );
    // No whitespace needed before a comment.
    assert_eq!(
        kinds("h//comment\nq;"),
        vec![id("h"), id("q"), T::Semi, T::Eof]
    );
}

#[test]
fn block_comments() {
    assert_eq!(kinds("h/*x*/q;"), vec![id("h"), id("q"), T::Semi, T::Eof]);
    assert_eq!(
        kinds("qreg /* a\nb */ q[1];"),
        vec![
            id("qreg"),
            id("q"),
            T::LBracket,
            T::Int(1),
            T::RBracket,
            T::Semi,
            T::Eof,
        ]
    );
    // A block comment behaves like whitespace.
    assert_eq!(
        kinds("cx /* control, target */ q[0], q[1];"),
        vec![
            id("cx"),
            id("q"),
            T::LBracket,
            T::Int(0),
            T::RBracket,
            T::Comma,
            id("q"),
            T::LBracket,
            T::Int(1),
            T::RBracket,
            T::Semi,
            T::Eof,
        ]
    );
    // Stars inside a block comment do not close it early.
    assert_eq!(
        kinds("/* * ** / still */ h q;"),
        vec![id("h"), id("q"), T::Semi, T::Eof]
    );
}

#[test]
fn positions_are_one_based() {
    assert_eq!(
        lex("qreg q[5];").unwrap(),
        vec![
            at(id("qreg"), 1, 1),
            at(id("q"), 1, 6),
            at(T::LBracket, 1, 7),
            at(T::Int(5), 1, 8),
            at(T::RBracket, 1, 9),
            at(T::Semi, 1, 10),
            at(T::Eof, 1, 11),
        ]
    );
}

#[test]
fn positions_across_lines() {
    assert_eq!(
        lex("h q[0];\n  cx q[0], q[1];\n").unwrap(),
        vec![
            at(id("h"), 1, 1),
            at(id("q"), 1, 3),
            at(T::LBracket, 1, 4),
            at(T::Int(0), 1, 5),
            at(T::RBracket, 1, 6),
            at(T::Semi, 1, 7),
            at(id("cx"), 2, 3),
            at(id("q"), 2, 6),
            at(T::LBracket, 2, 7),
            at(T::Int(0), 2, 8),
            at(T::RBracket, 2, 9),
            at(T::Comma, 2, 10),
            at(id("q"), 2, 12),
            at(T::LBracket, 2, 13),
            at(T::Int(1), 2, 14),
            at(T::RBracket, 2, 15),
            at(T::Semi, 2, 16),
            at(T::Eof, 3, 1),
        ]
    );
}

#[test]
fn positions_through_comments() {
    assert_eq!(
        lex("qreg /* a\nb */ q[1];").unwrap(),
        vec![
            at(id("qreg"), 1, 1),
            at(id("q"), 2, 6),
            at(T::LBracket, 2, 7),
            at(T::Int(1), 2, 8),
            at(T::RBracket, 2, 9),
            at(T::Semi, 2, 10),
            at(T::Eof, 2, 11),
        ]
    );
    // Tabs count as one column.
    assert_eq!(
        lex("\th q;").unwrap(),
        vec![
            at(id("h"), 1, 2),
            at(id("q"), 1, 4),
            at(T::Semi, 1, 5),
            at(T::Eof, 1, 6),
        ]
    );
}

#[test]
fn eof_is_idempotent() {
    let mut lx = Lexer::new(&b""[..]);
    let a = lx.next_token().unwrap();
    let b = lx.next_token().unwrap();
    assert_eq!(a.kind, TokenKind::Eof);
    assert_eq!(a.span, Span::new(1, 1));
    assert_eq!(b, a);

    let mut lx = Lexer::new(&b"h"[..]);
    assert!(matches!(lx.next_token().unwrap().kind, TokenKind::Ident(_)));
    let e1 = lx.next_token().unwrap();
    let e2 = lx.next_token().unwrap();
    assert_eq!(e1.kind, TokenKind::Eof);
    assert_eq!(e1.span, Span::new(1, 2));
    assert_eq!(e2, e1);

    // Trailing whitespace advances the EOF position.
    let mut lx = Lexer::new(&b"  \n"[..]);
    let e = lx.next_token().unwrap();
    assert_eq!(e.kind, TokenKind::Eof);
    assert_eq!(e.span, Span::new(2, 1));
}

#[test]
fn errors_have_positions_and_messages() {
    let cases: &[(&str, u32, u32)] = &[
        // Unknown byte.
        ("@", 1, 1),
        ("qreg q[5]; @", 1, 12),
        // `=` only exists as part of `==`.
        ("a = b", 1, 3),
        // `^` exists, `~` does not.
        ("a ~ b", 1, 3),
        // Unterminated string at end of input and at a newline.
        ("include \"qelib1.inc", 1, 9),
        ("include \"qe\nlib\";", 1, 9),
        // Malformed exponents are reported at the start of the number.
        ("1e", 1, 1),
        ("1e+", 1, 1),
        ("1.5e-x", 1, 1),
        // Integer that does not fit in u64.
        ("18446744073709551616", 1, 1),
        // Unterminated block comment is reported at its opening `/`.
        ("h q; /* never closed", 1, 6),
        ("h q; /* never\nclosed\n", 1, 6),
    ];
    for &(src, line, col) in cases {
        let err = lex(src).unwrap_err();
        assert_eq!(err.span, Span::new(line, col), "source: {src:?}");
        assert!(!err.message.is_empty(), "source: {src:?}");
        assert!(
            err.to_string().contains(&format!("{line}:{col}")),
            "display for {src:?} was {err:?}"
        );
    }
}

#[test]
fn a_lone_dot_is_an_error() {
    assert_eq!(lex(".").unwrap_err().span, Span::new(1, 1));
    assert_eq!(lex("h q . ;").unwrap_err().span, Span::new(1, 5));
    assert_eq!(lex("q[.]").unwrap_err().span, Span::new(1, 3));
    // A dot followed by a digit is a leading-dot float, even after an ident.
    assert_eq!(kinds("q.0"), vec![id("q"), T::Float(0.0), T::Eof]);
}

#[test]
fn arrow_versus_minus() {
    assert_eq!(
        kinds("- -> a->b"),
        vec![T::Minus, T::Arrow, id("a"), T::Arrow, id("b"), T::Eof]
    );
    // `-` followed by whitespace then `>` is Minus and then an invalid byte.
    assert_eq!(lex("- >").unwrap_err().span, Span::new(1, 3));
    // `-->` is Minus followed by Arrow.
    assert_eq!(kinds("-->"), vec![T::Minus, T::Arrow, T::Eof]);
}

#[test]
fn equals_only_as_double_equals() {
    assert_eq!(
        kinds("if (c == 1) a==b"),
        vec![
            id("if"),
            T::LParen,
            id("c"),
            T::EqEq,
            T::Int(1),
            T::RParen,
            id("a"),
            T::EqEq,
            id("b"),
            T::Eof,
        ]
    );
    assert_eq!(lex("=").unwrap_err().span, Span::new(1, 1));
    assert_eq!(lex("a = = b").unwrap_err().span, Span::new(1, 3));
}

#[test]
fn a_realistic_program() {
    let src = "\
OPENQASM 2.0;
include \"qelib1.inc\";

qreg q[3];
creg c[3];

// Prepare a GHZ state.
h q[0];
cx q[0], q[1];
cx q[1], q[2];

measure q[0] -> c[0];
measure q[1] -> c[1];
measure q[2] -> c[2];
";
    let toks = kinds(src);
    assert_eq!(toks.len(), 80, "unexpected token count");
    assert_eq!(&toks[..2], &[id("OPENQASM"), T::Float(2.0)]);
    assert_eq!(toks[toks.len() - 2], T::Semi);
    assert_eq!(toks[toks.len() - 1], T::Eof);
    // Check the measurement line: measure q [ 0 ] -> c [ 0 ] ;
    let want = vec![
        id("measure"),
        id("q"),
        T::LBracket,
        T::Int(0),
        T::RBracket,
        T::Arrow,
        id("c"),
        T::LBracket,
        T::Int(0),
        T::RBracket,
        T::Semi,
    ];
    assert!(toks.windows(want.len()).any(|w| w == want.as_slice()));
}

/// A reader whose `fill_buf` never returns more than one byte. The lexer must
/// work regardless of how the underlying stream chunks its input.
struct Dribble<'a> {
    data: &'a [u8],
}

impl Read for Dribble<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.data.is_empty() || buf.is_empty() {
            return Ok(0);
        }
        buf[0] = self.data[0];
        self.data = &self.data[1..];
        Ok(1)
    }
}

impl BufRead for Dribble<'_> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        Ok(&self.data[..self.data.len().min(1)])
    }

    fn consume(&mut self, amt: usize) {
        let n = amt.min(self.data.len());
        self.data = &self.data[n..];
    }
}

#[test]
fn streaming_across_tiny_reads() {
    let src = "\
OPENQASM 2.0;
include \"qelib1.inc\"; // header
qreg q[2];
creg c[2];
/* multi
   line */ h q[0];
u3(1.25e-3, -2.5, .5) q[1];
cx q[0], q[1];
measure q[0] -> c[0];
if (c == 1) x q[1];
";
    let expected = lex(src).unwrap();
    let dribbled = lex_reader(Lexer::new(Dribble {
        data: src.as_bytes(),
    }))
    .unwrap();
    assert_eq!(dribbled, expected);
}
