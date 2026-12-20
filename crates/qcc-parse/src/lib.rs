//! `qcc-parse` — the QASM frontend for the qcc compiler.
//!
//! M1/M1.5 scope: a streaming lexer, a recursive-descent QASM 2 parser that
//! lowers statements directly into `qcc_core::Circuit`, and a printer.
//!
//! * [`lexer`] — streaming lexer, specified by `tests/lexer.rs`.
//! * [`qelib`] — built-in gate library and decompositions, tested by
//!   `tests/qelib.rs`.
//! * [`ast`] / [`parser`] — expression AST and recursive-descent parser that
//!   lowers statements straight into `qcc_core::Circuit`. Includes
//!   user-defined `gate` declarations (inlined, non-recursive), `opaque`
//!   declarations (calls rejected), and `if (creg == N) op;` classical control
//!   (`IF ... END_IF` markers plus a condition table in the IR).
//! * [`printer`] — QASM 2 printer with parse/print round-trip tests.

pub mod ast;
pub mod error;
pub mod lexer;
pub mod parser;
pub mod printer;
pub mod qelib;
pub mod token;

pub use error::{LexError, ParseError};
pub use lexer::Lexer;
pub use parser::{Parser, parse_file, parse_reader, parse_str};
pub use printer::{to_qasm, write_qasm};
pub use qelib::Builtin;
pub use token::{Interner, Span, Sym, Token, TokenKind};
