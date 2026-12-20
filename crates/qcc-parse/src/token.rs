//! Tokens, source spans, and symbol interning.

use std::collections::HashMap;
use std::fmt;

/// A position in a source file. Lines and columns are 1-based.
///
/// Columns count bytes (the frontend lexes ASCII source); a tab counts as one
/// column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Span {
    pub line: u32,
    pub col: u32,
}

impl Span {
    /// Construct a span.
    pub const fn new(line: u32, col: u32) -> Self {
        Self { line, col }
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

/// An interned identifier or string-literal body.
///
/// Resolve it through [`Interner::resolve`]. Interning keeps tokens `Copy`
/// and avoids one allocation per identifier at 10M-gate scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Sym(pub u32);

/// Maps identifier text to compact [`Sym`] values.
///
/// The lexer owns one interner; the parser uses it to compare identifiers
/// against keywords and built-in gate names without touching strings.
#[derive(Clone, Debug, Default)]
pub struct Interner {
    names: Vec<String>,
    map: HashMap<String, Sym>,
}

impl Interner {
    /// Create an empty interner.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the symbol for `name`, assigning a new one if needed.
    pub fn intern(&mut self, name: &str) -> Sym {
        if let Some(&sym) = self.map.get(name) {
            return sym;
        }
        let sym = Sym(self.names.len() as u32);
        let owned = name.to_owned();
        self.names.push(owned.clone());
        self.map.insert(owned, sym);
        sym
    }

    /// Resolve a symbol previously returned by [`Interner::intern`].
    ///
    /// # Panics
    /// Panics if `sym` did not come from this interner.
    pub fn resolve(&self, sym: Sym) -> &str {
        &self.names[sym.0 as usize]
    }

    /// Number of interned symbols.
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Whether no symbols have been interned yet.
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}

/// Kind of a lexical token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TokenKind {
    /// Identifier, e.g. `qreg`, `q`, `OPENQASM`, `u3`.
    Ident(Sym),
    /// String literal body without the quotes, e.g. `qelib1.inc`.
    Str(Sym),
    /// Non-negative integer literal that fits in `u64`.
    Int(u64),
    /// Floating-point literal (decimal point and/or exponent present).
    Float(f64),
    Semicolon,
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
    /// `->`
    Arrow,
    /// `==`
    EqEq,
    /// End of input. Repeated calls keep returning this token.
    Eof,
}

/// A token and the position of its first character.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}
