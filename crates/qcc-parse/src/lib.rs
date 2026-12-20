//! `qcc-parse` — the QASM frontend for the qcc compiler.
//!
//! M1 scope: a streaming lexer, a recursive-descent QASM 2 parser that lowers
//! statements directly into `qcc_core::Circuit`, and a printer.
//!
//! Current state: lexer only. See [`lexer`] for the specification and
//! `crates/qcc-parse/tests/lexer.rs` for the executable version of it.

pub mod error;
pub mod lexer;
pub mod token;

pub use error::LexError;
pub use lexer::Lexer;
pub use token::{Interner, Span, Sym, Token, TokenKind};
