//! `qcc-parse` — the QASM frontend for the qcc compiler.
//!
//! M1 scope: a streaming lexer, a recursive-descent QASM 2 parser that lowers
//! statements directly into `qcc_core::Circuit`, and a printer.
//!
//! Current state:
//! * [`lexer`] — implemented and specified by `tests/lexer.rs`.
//! * [`qelib`] — built-in gate library and decompositions, tested by
//!   `tests/qelib.rs`.
//! * [`ast`] / [`parser`] — expression AST is in place; the expression parser
//!   is the next `todo!()`, specified by `tests/expr.rs`.

pub mod ast;
pub mod error;
pub mod lexer;
pub mod parser;
pub mod qelib;
pub mod token;

pub use error::{LexError, ParseError};
pub use lexer::Lexer;
pub use qelib::Builtin;
pub use token::{Interner, Span, Sym, Token, TokenKind};
