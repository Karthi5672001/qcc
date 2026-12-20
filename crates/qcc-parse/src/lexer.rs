//! Streaming QASM lexer.
//!
//! # Specification
//!
//! The executable version of this specification is
//! `crates/qcc-parse/tests/lexer.rs`.
//!
//! ## Input and positions
//!
//! * Input is an arbitrary byte stream read through [`BufRead`]. The lexer must
//!   not require the whole input in memory, and must work when `fill_buf`
//!   returns only one byte at a time.
//! * [`Span`] marks the first byte of a token. The initial position is
//!   line 1, column 1. Only `\n` advances the line and resets the column to 1;
//!   every other consumed byte advances the column by 1 (a tab counts as one
//!   column).
//!
//! ## Whitespace and comments
//!
//! * Whitespace: space, `\t`, `\r`, `\n`.
//! * Line comment: `//` through the end of the line (the terminating `\n` is
//!   consumed as a line break).
//! * Block comment: `/* ... */`, may span lines, does not nest. An unterminated
//!   block comment is an error reported at the `/` that opens it.
//!
//! ## Tokens
//!
//! * **Identifiers**: `[A-Za-z_][A-Za-z0-9_]*`. The text is interned and the
//!   token is `Ident(sym)`. Keywords are not special to the lexer.
//! * **Numbers**:
//!   * An integer is `[0-9]+` with no decimal point and no exponent. It becomes
//!     `Int` if it fits in `u64`; otherwise it is an error reported at the
//!     first digit.
//!   * A float has a decimal point, an exponent, or both:
//!     `[0-9]+\.[0-9]*`, `\.[0-9]+`, each with an optional exponent
//!     `[eE][+-]?[0-9]+`, or `[0-9]+` immediately followed by an exponent.
//!     Examples: `2.0`, `.5`, `5.`, `1e5`, `1E+5`, `2.5e-3`.
//!   * If an exponent marker is present, at least one digit must follow it;
//!     otherwise the error is reported at the first byte of the number.
//!   * A `-` is always the `Minus` token; negative numbers are unary minus in
//!     the parser.
//! * **String literals**: `"..."` with no escape sequences. The body is
//!   interned and the token is `Str(sym)`. An empty string is allowed. A
//!   newline or end of input before the closing quote is an error reported at
//!   the opening quote.
//! * **Punctuation**: `; , ( ) [ ] { } + - * / ^`. In addition:
//!   * `-` immediately followed by `>` is `Arrow` (`->`), otherwise `Minus`.
//!   * `=` immediately followed by `=` is `EqEq`; a lone `=` is an error.
//! * Any other byte is an error reported at that byte.
//!
//! ## End of input
//!
//! `Eof` is returned at the current position once the input is exhausted.
//! Calling `next_token` again after `Eof` returns the same `Eof` token.

use crate::error::LexError;
use crate::token::{Interner, Span, Token, TokenKind};
use std::io::BufRead;

const CHUNK: usize = 8 * 1024;

/// Streaming lexer over a [`BufRead`] source.
pub struct Lexer<R: BufRead> {
    reader: R,
    /// Owned lookahead buffer; `buf[pos..]` holds read but unconsumed bytes.
    buf: Vec<u8>,
    /// Index of the next unread byte in `buf`.
    pos: usize,
    /// Set once the reader has reported end of input.
    exhausted: bool,
    line: u32,
    col: u32,
    /// Reusable storage for the text of the token being scanned.
    scratch: Vec<u8>,
    interner: Interner,
}

impl<R: BufRead> Lexer<R> {
    /// Create a lexer reading from `reader`.
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            buf: Vec::new(),
            pos: 0,
            exhausted: false,
            line: 1,
            col: 1,
            scratch: Vec::new(),
            interner: Interner::new(),
        }
    }

    /// The interner used for identifier and string tokens produced so far.
    pub fn interner(&self) -> &Interner {
        &self.interner
    }

    /// Produce the next token, or a diagnostic at the position of the error.
    pub fn next_token(&mut self) -> Result<Token, LexError> {
        self.skip_trivia()?;
        let start = self.span();
        let Some(b) = self.peek()? else {
            return Ok(Token {
                kind: TokenKind::Eof,
                span: start,
            });
        };

        let kind = match b {
            b';' => {
                self.bump()?;
                TokenKind::Semicolon
            }
            b',' => {
                self.bump()?;
                TokenKind::Comma
            }
            b'(' => {
                self.bump()?;
                TokenKind::LParen
            }
            b')' => {
                self.bump()?;
                TokenKind::RParen
            }
            b'[' => {
                self.bump()?;
                TokenKind::LBracket
            }
            b']' => {
                self.bump()?;
                TokenKind::RBracket
            }
            b'{' => {
                self.bump()?;
                TokenKind::LBrace
            }
            b'}' => {
                self.bump()?;
                TokenKind::RBrace
            }
            b'+' => {
                self.bump()?;
                TokenKind::Plus
            }
            b'*' => {
                self.bump()?;
                TokenKind::Star
            }
            b'/' => {
                // `//` and `/*` were already consumed by skip_trivia.
                self.bump()?;
                TokenKind::Slash
            }
            b'^' => {
                self.bump()?;
                TokenKind::Caret
            }
            b'-' => {
                if self.peek_at(1)? == Some(b'>') {
                    self.bump()?;
                    self.bump()?;
                    TokenKind::Arrow
                } else {
                    self.bump()?;
                    TokenKind::Minus
                }
            }
            b'=' => {
                if self.peek_at(1)? == Some(b'=') {
                    self.bump()?;
                    self.bump()?;
                    TokenKind::EqEq
                } else {
                    return Err(LexError::new(start, "unexpected `=` (expected `==`)"));
                }
            }
            b'"' => return self.scan_string(start),
            b'0'..=b'9' => return self.scan_number(start),
            b'.' => {
                if matches!(self.peek_at(1)?, Some(b'0'..=b'9')) {
                    return self.scan_number(start);
                }
                return Err(LexError::new(start, "unexpected `.`"));
            }
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => return self.scan_ident(start),
            other => {
                return Err(LexError::new(
                    start,
                    format!("unexpected byte {other:#04x}"),
                ));
            }
        };
        Ok(Token { kind, span: start })
    }

    // ---- byte layer -------------------------------------------------------

    /// Position of the next unread byte.
    fn span(&self) -> Span {
        Span::new(self.line, self.col)
    }

    /// Ensure at least `ahead + 1` bytes are available from `pos`, or that
    /// the input is exhausted. Returns whether that much lookahead exists.
    fn ensure(&mut self, ahead: usize) -> Result<bool, LexError> {
        while self.buf.len() - self.pos <= ahead {
            if self.exhausted {
                return Ok(false);
            }
            if self.pos > 0 {
                // Compact: drop consumed bytes so the start of the token (if
                // any) stays valid at the front of the buffer.
                self.buf.copy_within(self.pos.., 0);
                self.buf.truncate(self.buf.len() - self.pos);
                self.pos = 0;
            }
            let old_len = self.buf.len();
            self.buf.resize(old_len + CHUNK, 0);
            match self.reader.read(&mut self.buf[old_len..]) {
                Ok(0) => {
                    self.buf.truncate(old_len);
                    self.exhausted = true;
                    return Ok(false);
                }
                Ok(n) => self.buf.truncate(old_len + n),
                Err(e) => {
                    self.buf.truncate(old_len);
                    return Err(LexError::new(self.span(), format!("I/O error: {e}")));
                }
            }
        }
        Ok(true)
    }

    fn peek(&mut self) -> Result<Option<u8>, LexError> {
        self.peek_at(0)
    }

    fn peek_at(&mut self, k: usize) -> Result<Option<u8>, LexError> {
        if self.ensure(k)? {
            Ok(Some(self.buf[self.pos + k]))
        } else {
            Ok(None)
        }
    }

    /// Consume one byte, updating the line/column counters.
    fn bump(&mut self) -> Result<Option<u8>, LexError> {
        let Some(b) = self.peek()? else {
            return Ok(None);
        };
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Ok(Some(b))
    }

    // ---- trivia -----------------------------------------------------------

    fn skip_trivia(&mut self) -> Result<(), LexError> {
        loop {
            match self.peek()? {
                Some(b' ' | b'\t' | b'\r' | b'\n') => {
                    self.bump()?;
                }
                Some(b'/') => match self.peek_at(1)? {
                    Some(b'/') => {
                        self.bump()?;
                        self.bump()?;
                        while let Some(c) = self.peek()? {
                            if c == b'\n' {
                                break;
                            }
                            self.bump()?;
                        }
                    }
                    Some(b'*') => {
                        let start = self.span();
                        self.bump()?;
                        self.bump()?;
                        loop {
                            match self.peek()? {
                                None => {
                                    return Err(LexError::new(start, "unterminated block comment"));
                                }
                                Some(b'*') => {
                                    if self.peek_at(1)? == Some(b'/') {
                                        self.bump()?;
                                        self.bump()?;
                                        break;
                                    }
                                    self.bump()?;
                                }
                                Some(_) => {
                                    self.bump()?;
                                }
                            }
                        }
                    }
                    _ => return Ok(()),
                },
                _ => return Ok(()),
            }
        }
    }

    // ---- scanners ---------------------------------------------------------

    fn scan_ident(&mut self, start: Span) -> Result<Token, LexError> {
        self.scratch.clear();
        while let Some(b) = self.peek()? {
            if is_ident_continue(b) {
                self.scratch.push(b);
                self.bump()?;
            } else {
                break;
            }
        }
        let text = std::str::from_utf8(&self.scratch).expect("identifier bytes are ASCII");
        let sym = self.interner.intern(text);
        Ok(Token {
            kind: TokenKind::Ident(sym),
            span: start,
        })
    }

    fn scan_number(&mut self, start: Span) -> Result<Token, LexError> {
        self.scratch.clear();
        let mut is_float = false;

        if self.peek()? == Some(b'.') {
            is_float = true;
            self.scratch.push(b'.');
            self.bump()?;
        }
        self.push_digits()?;

        if !is_float && self.peek()? == Some(b'.') {
            is_float = true;
            self.scratch.push(b'.');
            self.bump()?;
            self.push_digits()?;
        }

        if matches!(self.peek()?, Some(b'e' | b'E')) {
            is_float = true;
            self.scratch.push(b'e');
            self.bump()?;
            if matches!(self.peek()?, Some(b'+' | b'-')) {
                let sign = self.peek()?.expect("peeked");
                self.scratch.push(sign);
                self.bump()?;
            }
            let digits = self.push_digits()?;
            if digits == 0 {
                return Err(LexError::new(start, "malformed floating-point exponent"));
            }
        }

        let text = std::str::from_utf8(&self.scratch).expect("number bytes are ASCII");
        if is_float {
            let value: f64 = text
                .parse()
                .map_err(|_| LexError::new(start, format!("invalid float `{text}`")))?;
            Ok(Token {
                kind: TokenKind::Float(value),
                span: start,
            })
        } else {
            let value: u64 = text.parse().map_err(|_| {
                LexError::new(
                    start,
                    format!("integer literal `{text}` does not fit in u64"),
                )
            })?;
            Ok(Token {
                kind: TokenKind::Int(value),
                span: start,
            })
        }
    }

    /// Consume ASCII digits into `scratch`; returns how many were consumed.
    fn push_digits(&mut self) -> Result<usize, LexError> {
        let mut count = 0;
        while let Some(b) = self.peek()? {
            if b.is_ascii_digit() {
                self.scratch.push(b);
                self.bump()?;
                count += 1;
            } else {
                break;
            }
        }
        Ok(count)
    }

    fn scan_string(&mut self, start: Span) -> Result<Token, LexError> {
        debug_assert_eq!(self.peek()?, Some(b'"'));
        self.bump()?; // opening quote
        self.scratch.clear();
        loop {
            match self.peek()? {
                None | Some(b'\n') => {
                    return Err(LexError::new(start, "unterminated string literal"));
                }
                Some(b'"') => {
                    self.bump()?;
                    break;
                }
                Some(b) => {
                    self.scratch.push(b);
                    self.bump()?;
                }
            }
        }
        let text = std::str::from_utf8(&self.scratch)
            .map_err(|_| LexError::new(start, "string literal is not valid UTF-8"))?;
        let sym = self.interner.intern(text);
        Ok(Token {
            kind: TokenKind::Str(sym),
            span: start,
        })
    }
}

#[inline]
fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}
