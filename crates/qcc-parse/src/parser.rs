//! QASM 2 recursive-descent parser.
//!
//! Statements are parsed one at a time and lowered straight into a
//! [`Circuit`]; no statement AST is materialised. Expressions are the only
//! construct with a tree (see [`crate::ast`]).
//!
//! Supported (M1 must-have):
//! * `OPENQASM 2.0;` header, `include "qelib1.inc";`
//! * `qreg name[n];`, `creg name[n];` (multiple registers, flattened in
//!   declaration order; declarations must precede operations)
//! * gate calls for everything in [`crate::qelib`], with parameter
//!   expressions and whole-register broadcasting
//! * `measure`, `reset` (single or whole-register), `barrier`
//! * `//` and `/* */` comments, empty `;` statements
//!
//! Deferred to M1.5 with explicit diagnostics: `gate` declarations,
//! `opaque`, and `if`.

use crate::ast::{BinOp, Expr, MathFn};
use crate::error::ParseError;
use crate::lexer::Lexer;
use crate::qelib::Builtin;
use crate::token::{Interner, Span, Sym, Token, TokenKind};
use qcc_core::{Circuit, MAX_BARRIER_QUBITS};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Parse a standalone QASM parameter expression from `src`.
///
/// The whole input must be exactly one expression; trailing tokens (including
/// a second expression) are an error. Whitespace and comments are already
/// handled by the [`crate::Lexer`].
///
/// # Grammar
///
/// ```text
/// expr   := term (('+' | '-') term)*          // left-associative
/// term   := unary (('*' | '/') unary)*        // left-associative
/// unary  := ('-' | '+') unary | power         // unary plus yields its operand
/// power  := atom ('^' unary)?                 // right-associative; allows 2^-1
/// atom   := NUMBER | 'pi' | '(' expr ')' | FUNC '(' expr ')'
/// FUNC   := 'sin' | 'cos' | 'tan' | 'exp' | 'ln' | 'sqrt'
/// ```
///
/// Notes:
/// * `-2 ^ 2` parses as `-(2 ^ 2)` (unary minus binds looser than `^`).
/// * `2 ^ 3 ^ 2` parses as `2 ^ (3 ^ 2)`.
/// * Identifiers other than `pi` and the function names are errors reported
///   at the identifier. Function names require `(` immediately after the name;
///   otherwise the error is reported at the token that follows the name.
/// * Integer number literals evaluate as `f64`; the lexer has already
///   rejected integers that do not fit in `u64`.
/// * Lexing errors are converted to [`ParseError`] with the same span.
pub fn parse_expression_str(src: &str) -> Result<Expr, ParseError> {
    let mut p = Parser::new(src.as_bytes());
    let expr = p.parse_expr()?;
    let tok = p.peek()?;
    if tok.kind != TokenKind::Eof {
        return Err(ParseError::new(
            tok.span,
            "unexpected token after expression",
        ));
    }
    Ok(expr)
}

/// Parse a QASM 2 program from a string.
pub fn parse_str(src: &str) -> Result<Circuit, ParseError> {
    parse_reader(src.as_bytes())
}

/// Parse a QASM 2 program from any buffered byte source.
pub fn parse_reader<R: BufRead>(reader: R) -> Result<Circuit, ParseError> {
    Parser::new(reader).parse_program()
}

/// Parse a QASM 2 file, streaming from disk.
pub fn parse_file(path: impl AsRef<Path>) -> Result<Circuit, ParseError> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| {
        ParseError::new(
            Span::new(1, 1),
            format!("cannot open {}: {e}", path.display()),
        )
    })?;
    parse_reader(BufReader::new(file))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegKind {
    Qubit,
    Clbit,
}

#[derive(Clone, Copy, Debug)]
struct Register {
    name: Sym,
    kind: RegKind,
    offset: u32,
    size: u32,
}

#[derive(Clone, Copy, Debug)]
enum ArgKind {
    Indexed { sym: Sym, index: u32 },
    Register { sym: Sym },
}

#[derive(Clone, Copy, Debug)]
struct Arg {
    kind: ArgKind,
    span: Span,
}

#[derive(Clone, Copy, Debug)]
enum Resolved {
    One(u32),
    All { offset: u32, size: u32 },
}

/// Streaming QASM 2 parser.
pub struct Parser<R: BufRead> {
    lexer: Lexer<R>,
    peeked: Option<Token>,
    regs: Vec<Register>,
    num_qubits: u32,
    num_clbits: u32,
    circuit: Option<Circuit>,
}

impl<R: BufRead> Parser<R> {
    /// Create a parser reading from `reader`.
    pub fn new(reader: R) -> Self {
        Self {
            lexer: Lexer::new(reader),
            peeked: None,
            regs: Vec::new(),
            num_qubits: 0,
            num_clbits: 0,
            circuit: None,
        }
    }

    /// The lexer's interner, for resolving identifiers after parsing.
    pub fn interner(&self) -> &Interner {
        self.lexer.interner()
    }

    /// Parse the whole program and return the lowered circuit.
    pub fn parse_program(mut self) -> Result<Circuit, ParseError> {
        self.parse_header()?;
        loop {
            let tok = self.peek()?;
            match tok.kind {
                TokenKind::Eof => break,
                TokenKind::Semicolon => {
                    self.next()?; // empty statement
                }
                TokenKind::Ident(sym) => self.parse_statement(sym, tok.span)?,
                _ => {
                    return Err(ParseError::new(tok.span, "expected a statement"));
                }
            }
        }
        let circuit = self
            .circuit
            .take()
            .unwrap_or_else(|| Circuit::new(self.num_qubits, self.num_clbits));
        debug_assert_eq!(circuit.validate(), Ok(()));
        Ok(circuit)
    }

    // ---- token helpers ----------------------------------------------------

    fn peek(&mut self) -> Result<Token, ParseError> {
        if self.peeked.is_none() {
            self.peeked = Some(self.lexer.next_token()?);
        }
        Ok(self.peeked.expect("peeked is set"))
    }

    fn next(&mut self) -> Result<Token, ParseError> {
        match self.peeked.take() {
            Some(tok) => Ok(tok),
            None => Ok(self.lexer.next_token()?),
        }
    }

    fn expect(&mut self, kind: TokenKind, what: &str) -> Result<Token, ParseError> {
        let tok = self.next()?;
        if tok.kind == kind {
            Ok(tok)
        } else {
            Err(ParseError::new(tok.span, format!("expected {what}")))
        }
    }

    fn expect_semicolon(&mut self) -> Result<(), ParseError> {
        self.expect(TokenKind::Semicolon, "`;`")?;
        Ok(())
    }

    fn expect_ident(&mut self, what: &str) -> Result<(Sym, Span), ParseError> {
        let tok = self.next()?;
        match tok.kind {
            TokenKind::Ident(sym) => Ok((sym, tok.span)),
            _ => Err(ParseError::new(tok.span, format!("expected {what}"))),
        }
    }

    fn expect_u32(&mut self, what: &str) -> Result<(u32, Span), ParseError> {
        let tok = self.next()?;
        match tok.kind {
            TokenKind::Int(v) => match u32::try_from(v) {
                Ok(n) => Ok((n, tok.span)),
                Err(_) => Err(ParseError::new(tok.span, format!("{what} is too large"))),
            },
            _ => Err(ParseError::new(tok.span, format!("expected {what}"))),
        }
    }

    fn resolve_name(&self, sym: Sym) -> &str {
        self.lexer.interner().resolve(sym)
    }

    fn owned_name(&self, sym: Sym) -> String {
        self.resolve_name(sym).to_owned()
    }

    // ---- header -----------------------------------------------------------

    fn parse_header(&mut self) -> Result<(), ParseError> {
        let tok = self.next()?;
        let is_openqasm = match tok.kind {
            TokenKind::Ident(sym) => self.resolve_name(sym) == "OPENQASM",
            _ => false,
        };
        if !is_openqasm {
            return Err(ParseError::new(tok.span, "expected `OPENQASM 2.0;` header"));
        }
        let version = self.next()?;
        match version.kind {
            TokenKind::Float(2.0) => {}
            _ => {
                return Err(ParseError::new(
                    version.span,
                    "unsupported OpenQASM version (expected 2.0)",
                ));
            }
        }
        self.expect_semicolon()
    }

    // ---- statements -------------------------------------------------------

    fn parse_statement(&mut self, sym: Sym, span: Span) -> Result<(), ParseError> {
        enum Stmt {
            Include,
            Qreg,
            Creg,
            Barrier,
            Measure,
            Reset,
            GateDecl,
            Opaque,
            If,
            Call(Builtin),
            Unknown,
        }

        let stmt = {
            let name = self.resolve_name(sym);
            match name {
                "include" => Stmt::Include,
                "qreg" => Stmt::Qreg,
                "creg" => Stmt::Creg,
                "barrier" => Stmt::Barrier,
                "measure" => Stmt::Measure,
                "reset" => Stmt::Reset,
                "gate" => Stmt::GateDecl,
                "opaque" => Stmt::Opaque,
                "if" => Stmt::If,
                other => match Builtin::lookup(other) {
                    Some(b) => Stmt::Call(b),
                    None => Stmt::Unknown,
                },
            }
        };

        match stmt {
            Stmt::Include => self.parse_include(),
            Stmt::Qreg => self.parse_register(RegKind::Qubit, span),
            Stmt::Creg => self.parse_register(RegKind::Clbit, span),
            Stmt::Barrier => self.parse_barrier(span),
            Stmt::Measure => self.parse_measure(span),
            Stmt::Reset => self.parse_reset(span),
            Stmt::GateDecl => Err(ParseError::new(
                span,
                "user-defined `gate` declarations are not supported yet",
            )),
            Stmt::Opaque => Err(ParseError::new(
                span,
                "`opaque` declarations are not supported yet",
            )),
            Stmt::If => Err(ParseError::new(
                span,
                "classical control (`if`) is not supported yet",
            )),
            Stmt::Call(b) => self.parse_gate_call(b, span),
            Stmt::Unknown => {
                let name = self.owned_name(sym);
                Err(ParseError::new(
                    span,
                    format!("unknown statement or gate `{name}`"),
                ))
            }
        }
    }

    fn parse_include(&mut self) -> Result<(), ParseError> {
        self.next()?; // `include`
        let tok = self.next()?;
        let ok = match tok.kind {
            TokenKind::Str(sym) => self.resolve_name(sym) == "qelib1.inc",
            _ => {
                return Err(ParseError::new(
                    tok.span,
                    "expected filename string after `include`",
                ));
            }
        };
        if !ok {
            let value = match tok.kind {
                TokenKind::Str(sym) => self.owned_name(sym),
                _ => String::new(),
            };
            return Err(ParseError::new(
                tok.span,
                format!("unsupported include `{value}` (only \"qelib1.inc\" is built in)"),
            ));
        }
        self.expect_semicolon()
    }

    fn parse_register(&mut self, kind: RegKind, keyword_span: Span) -> Result<(), ParseError> {
        if self.circuit.is_some() {
            return Err(ParseError::new(
                keyword_span,
                "register declarations must precede operations",
            ));
        }
        self.next()?; // keyword
        let (name, name_span) = self.expect_ident("register name")?;
        if self.regs.iter().any(|r| r.name == name) {
            let owned = self.owned_name(name);
            return Err(ParseError::new(
                name_span,
                format!("duplicate register name `{owned}`"),
            ));
        }
        self.expect(TokenKind::LBracket, "`[`")?;
        let (size, size_span) = self.expect_u32("register size")?;
        if size == 0 {
            return Err(ParseError::new(size_span, "register size must be positive"));
        }
        self.expect(TokenKind::RBracket, "`]`")?;
        self.expect_semicolon()?;

        let (total, regs) = match kind {
            RegKind::Qubit => (&mut self.num_qubits, "qubit"),
            RegKind::Clbit => (&mut self.num_clbits, "clbit"),
        };
        let Some(new_total) = total.checked_add(size) else {
            return Err(ParseError::new(
                size_span,
                format!("too many {regs}s (register sizes overflow u32)"),
            ));
        };
        let offset = *total;
        *total = new_total;
        self.regs.push(Register {
            name,
            kind,
            offset,
            size,
        });
        Ok(())
    }

    fn parse_arg(&mut self) -> Result<Arg, ParseError> {
        let (sym, span) = self.expect_ident("register name")?;
        if self.peek()?.kind == TokenKind::LBracket {
            self.next()?;
            let (index, _) = self.expect_u32("register index")?;
            self.expect(TokenKind::RBracket, "`]`")?;
            Ok(Arg {
                kind: ArgKind::Indexed { sym, index },
                span,
            })
        } else {
            Ok(Arg {
                kind: ArgKind::Register { sym },
                span,
            })
        }
    }

    /// Parse a comma-separated argument list (at least one argument).
    fn parse_args(&mut self) -> Result<Vec<Arg>, ParseError> {
        let mut args = vec![self.parse_arg()?];
        while self.peek()?.kind == TokenKind::Comma {
            self.next()?;
            args.push(self.parse_arg()?);
        }
        Ok(args)
    }

    fn resolve_arg(&self, arg: &Arg, expected: RegKind) -> Result<Resolved, ParseError> {
        let sym = match arg.kind {
            ArgKind::Indexed { sym, .. } | ArgKind::Register { sym } => sym,
        };
        let Some(reg) = self.regs.iter().find(|r| r.name == sym) else {
            return Err(ParseError::new(
                arg.span,
                format!("unknown register `{}`", self.resolve_name(sym)),
            ));
        };
        if reg.kind != expected {
            let what = match (expected, reg.kind) {
                (RegKind::Qubit, RegKind::Clbit) => "a classical register, not a qubit register",
                (RegKind::Clbit, RegKind::Qubit) => "a qubit register, not a classical register",
                _ => "the wrong kind of register",
            };
            return Err(ParseError::new(
                arg.span,
                format!("`{}` is {what}", self.resolve_name(sym)),
            ));
        }
        match arg.kind {
            ArgKind::Indexed { index, .. } => {
                if index >= reg.size {
                    return Err(ParseError::new(
                        arg.span,
                        format!(
                            "index {index} out of bounds for register `{}` of size {}",
                            self.resolve_name(sym),
                            reg.size
                        ),
                    ));
                }
                Ok(Resolved::One(reg.offset + index))
            }
            ArgKind::Register { .. } => Ok(Resolved::All {
                offset: reg.offset,
                size: reg.size,
            }),
        }
    }

    fn circuit_mut(&mut self) -> &mut Circuit {
        if self.circuit.is_none() {
            self.circuit = Some(Circuit::new(self.num_qubits, self.num_clbits));
        }
        self.circuit.as_mut().expect("circuit is initialised")
    }

    fn parse_gate_call(&mut self, builtin: Builtin, name_span: Span) -> Result<(), ParseError> {
        self.next()?; // gate name
        let mut params = Vec::new();
        if self.peek()?.kind == TokenKind::LParen {
            self.next()?;
            if self.peek()?.kind != TokenKind::RParen {
                loop {
                    params.push(self.parse_expr()?.eval());
                    if self.peek()?.kind == TokenKind::Comma {
                        self.next()?;
                    } else {
                        break;
                    }
                }
            }
            self.expect(TokenKind::RParen, "`)`")?;
        }
        if params.len() != builtin.num_params() as usize {
            return Err(ParseError::new(
                name_span,
                format!(
                    "gate `{}` expects {} parameter(s), got {}",
                    builtin.name(),
                    builtin.num_params(),
                    params.len()
                ),
            ));
        }

        let args = self.parse_args()?;
        if args.len() != builtin.arity() as usize {
            return Err(ParseError::new(
                name_span,
                format!(
                    "gate `{}` expects {} qubit operand(s), got {}",
                    builtin.name(),
                    builtin.arity(),
                    args.len()
                ),
            ));
        }
        self.expect_semicolon()?;

        let resolved = args
            .iter()
            .map(|a| self.resolve_arg(a, RegKind::Qubit))
            .collect::<Result<Vec<_>, _>>()?;

        // Either all arguments are single qubits, or all are whole registers of
        // the same size (broadcast).
        match resolved[0] {
            Resolved::One(_) => {
                let mut qubits = Vec::with_capacity(resolved.len());
                for (arg, r) in args.iter().zip(&resolved) {
                    match r {
                        Resolved::One(q) => qubits.push(*q),
                        Resolved::All { .. } => {
                            return Err(ParseError::new(
                                arg.span,
                                "cannot mix register and indexed arguments in a gate call",
                            ));
                        }
                    }
                }
                builtin.emit(&qubits, &params, self.circuit_mut());
            }
            Resolved::All { size, .. } => {
                let mut qubits = Vec::with_capacity(resolved.len());
                for (arg, r) in args.iter().zip(&resolved) {
                    match r {
                        Resolved::All {
                            offset,
                            size: this_size,
                        } => {
                            if *this_size != size {
                                return Err(ParseError::new(
                                    arg.span,
                                    "cannot broadcast over registers of different sizes",
                                ));
                            }
                            qubits.push(*offset);
                        }
                        Resolved::One(_) => {
                            return Err(ParseError::new(
                                arg.span,
                                "cannot mix register and indexed arguments in a gate call",
                            ));
                        }
                    }
                }
                for i in 0..size {
                    let iteration: Vec<u32> = qubits.iter().map(|base| base + i).collect();
                    builtin.emit(&iteration, &params, self.circuit_mut());
                }
            }
        }
        Ok(())
    }

    fn parse_measure(&mut self, keyword_span: Span) -> Result<(), ParseError> {
        self.next()?; // `measure`
        let from = self.parse_arg()?;
        self.expect(TokenKind::Arrow, "`->`")?;
        let to = self.parse_arg()?;
        self.expect_semicolon()?;

        let from_r = self.resolve_arg(&from, RegKind::Qubit)?;
        let to_r = self.resolve_arg(&to, RegKind::Clbit)?;
        match (from_r, to_r) {
            (Resolved::One(q), Resolved::One(c)) => {
                self.circuit_mut().add_measure(q, c);
            }
            (
                Resolved::All {
                    offset: qo,
                    size: qs,
                },
                Resolved::All {
                    offset: co,
                    size: cs,
                },
            ) => {
                if qs != cs {
                    return Err(ParseError::new(
                        keyword_span,
                        format!("measure registers must have the same size (got {qs} and {cs})"),
                    ));
                }
                let circuit = self.circuit_mut();
                for i in 0..qs {
                    circuit.add_measure(qo + i, co + i);
                }
            }
            _ => {
                return Err(ParseError::new(
                    to.span,
                    "measure arguments must both be registers of equal size or both indexed",
                ));
            }
        }
        Ok(())
    }

    fn parse_reset(&mut self, _keyword_span: Span) -> Result<(), ParseError> {
        self.next()?; // `reset`
        let arg = self.parse_arg()?;
        self.expect_semicolon()?;
        match self.resolve_arg(&arg, RegKind::Qubit)? {
            Resolved::One(q) => {
                self.circuit_mut().add_reset(q);
            }
            Resolved::All { offset, size } => {
                let circuit = self.circuit_mut();
                for i in 0..size {
                    circuit.add_reset(offset + i);
                }
            }
        }
        Ok(())
    }

    fn parse_barrier(&mut self, _keyword_span: Span) -> Result<(), ParseError> {
        self.next()?; // `barrier`
        let mut qubits = Vec::new();
        if self.peek()?.kind != TokenKind::Semicolon {
            let args = self.parse_args()?;
            for arg in &args {
                match self.resolve_arg(arg, RegKind::Qubit)? {
                    Resolved::One(q) => qubits.push(q),
                    Resolved::All { offset, size } => {
                        qubits.extend(offset..offset + size);
                    }
                }
            }
        }
        self.expect_semicolon()?;
        let circuit = self.circuit_mut();
        // Barriers wider than one node's arity limit are split into chunks;
        // on disjoint qubits the chunks are equivalent to one barrier.
        // An empty `barrier;` still gets a (zero-arity) node so that
        // parse -> print -> parse round-trips structurally.
        if qubits.is_empty() {
            circuit.add_barrier(&[]);
        } else {
            for chunk in qubits.chunks(MAX_BARRIER_QUBITS) {
                circuit.add_barrier(chunk);
            }
        }
        Ok(())
    }

    // ---- expressions ------------------------------------------------------

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_term()?;
        loop {
            let op = match self.peek()?.kind {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => return Ok(lhs),
            };
            self.next()?;
            let rhs = self.parse_term()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
    }

    fn parse_term(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek()?.kind {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                _ => return Ok(lhs),
            };
            self.next()?;
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
    }

    fn parse_unary(&mut self) -> Result<Expr, ParseError> {
        match self.peek()?.kind {
            TokenKind::Minus => {
                self.next()?;
                let operand = self.parse_unary()?;
                Ok(Expr::Neg(Box::new(operand)))
            }
            TokenKind::Plus => {
                self.next()?;
                self.parse_unary()
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<Expr, ParseError> {
        let base = self.parse_atom()?;
        if self.peek()?.kind == TokenKind::Caret {
            self.next()?;
            let exponent = self.parse_unary()?;
            Ok(Expr::Binary {
                op: BinOp::Pow,
                lhs: Box::new(base),
                rhs: Box::new(exponent),
            })
        } else {
            Ok(base)
        }
    }

    fn parse_atom(&mut self) -> Result<Expr, ParseError> {
        let tok = self.peek()?;
        match tok.kind {
            TokenKind::Int(v) => {
                self.next()?;
                Ok(Expr::Number(v as f64))
            }
            TokenKind::Float(v) => {
                self.next()?;
                Ok(Expr::Number(v))
            }
            TokenKind::LParen => {
                self.next()?;
                let inner = self.parse_expr()?;
                self.expect(TokenKind::RParen, "`)`")?;
                Ok(inner)
            }
            TokenKind::Ident(sym) => {
                enum IdentKind {
                    Pi,
                    Function(MathFn),
                    Unknown,
                }
                let kind = {
                    let name = self.resolve_name(sym);
                    if name == "pi" {
                        IdentKind::Pi
                    } else if let Some(f) = MathFn::lookup(name) {
                        IdentKind::Function(f)
                    } else {
                        IdentKind::Unknown
                    }
                };
                match kind {
                    IdentKind::Pi => {
                        self.next()?;
                        Ok(Expr::Pi)
                    }
                    IdentKind::Function(func) => {
                        let fname = self.resolve_name(sym).to_owned();
                        self.next()?;
                        let open = self.peek()?;
                        if open.kind != TokenKind::LParen {
                            return Err(ParseError::new(
                                open.span,
                                format!("expected `(` after function `{fname}`"),
                            ));
                        }
                        self.next()?;
                        let arg = self.parse_expr()?;
                        self.expect(TokenKind::RParen, "`)`")?;
                        Ok(Expr::Call {
                            func,
                            arg: Box::new(arg),
                        })
                    }
                    IdentKind::Unknown => {
                        let name = self.owned_name(sym);
                        Err(ParseError::new(
                            tok.span,
                            format!("unknown identifier `{name}` in expression"),
                        ))
                    }
                }
            }
            _ => Err(ParseError::new(tok.span, "expected expression")),
        }
    }
}
