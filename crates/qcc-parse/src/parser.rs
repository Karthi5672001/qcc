//! QASM 2 recursive-descent parser.
//!
//! Statements are parsed one at a time and lowered straight into a
//! [`Circuit`]; no statement AST is materialised. Expressions are the only
//! construct with a tree (see [`crate::ast`]).
//!
//! Supported:
//! * `OPENQASM 2.0;` header, `include "qelib1.inc";`
//! * `qreg name[n];`, `creg name[n];` (multiple registers, flattened in
//!   declaration order; declarations must precede operations)
//! * gate calls for everything in [`crate::qelib`], with parameter
//!   expressions and whole-register broadcasting
//! * user-defined `gate name(params) qargs { ... }` declarations, expanded
//!   (inlined) at call sites; a gate body may call built-ins and gates
//!   declared earlier, and may contain `barrier`. Recursion/self-reference is
//!   rejected as an unknown gate, and nesting depth is capped.
//! * `opaque name(params) qargs;` declarations: accepted, but calling an
//!   opaque gate is an error (it has no body to lower).
//! * `measure`, `reset` (single or whole-register), `barrier`
//! * `if (creg == N) op;` classical control. The guarded operation may be a
//!   gate call (including user gates and register broadcasts), `measure`, or
//!   `reset`; it lowers to `IF ... END_IF` markers around the emitted nodes.
//!   Register bits are little-endian (`c[0]` is the least significant bit).
//!   Classical conditions may not be nested (QASM 2 forbids it); the IR
//!   supports nesting.
//! * `//` and `/* */` comments, empty `;` statements
//!
//! Not supported (explicit errors): gates declared after their use, gate
//! names that clash with built-ins/keywords, `barrier` under `if`.

use crate::ast::{BinOp, Expr, MathFn};
use crate::error::ParseError;
use crate::lexer::Lexer;
use crate::qelib::Builtin;
use crate::token::{Interner, Span, Sym, Token, TokenKind};
use qcc_core::{Circuit, Condition, MAX_BARRIER_QUBITS};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Maximum nesting depth of user-gate calls (guards against stack overflow on
/// pathological declaration chains).
const MAX_GATE_DEPTH: usize = 32;

/// Maximum number of native nodes one call of a user-defined gate may expand
/// to (guards against accidental or malicious memory blow-up at 10M-gate scale).
const MAX_GATE_EXPANSION: usize = 1_000_000;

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
    let expr = p.parse_expr(&[])?;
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

/// A gate that can be called: a built-in or a user-defined gate (index into
/// the parser's gate table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Callee {
    Builtin(Builtin),
    User(usize),
}

/// One statement in a user-defined gate body. Parameter expressions may
/// reference the enclosing gate's formal parameters via [`Expr::Param`];
/// `args` are indices into the enclosing gate's formal qubit arguments.
#[derive(Clone, Debug)]
struct BodyOp {
    callee: BodyCallee,
    params: Vec<Expr>,
    args: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
enum BodyCallee {
    Builtin(Builtin),
    User(usize),
    Barrier,
}

/// A user-defined `gate` declaration.
#[derive(Clone, Debug)]
struct UserGate {
    name: Sym,
    params: Vec<Sym>,
    qargs: Vec<Sym>,
    body: Vec<BodyOp>,
    /// Longest chain of nested user-gate calls starting at this gate.
    depth: usize,
    /// Number of native nodes one call of this gate expands to.
    expanded_len: usize,
}

/// Inline-expand a user-defined gate call into native operations.
///
/// `gates[index]` may only call gates with smaller indices (enforced when the
/// declaration is parsed), so the recursion terminates.
fn expand_user_gate(
    gates: &[UserGate],
    index: usize,
    qubits: &[u32],
    params: &[f64],
    circuit: &mut Circuit,
) {
    let gate = &gates[index];
    debug_assert_eq!(qubits.len(), gate.qargs.len());
    debug_assert_eq!(params.len(), gate.params.len());
    for op in &gate.body {
        let actual_qubits: Vec<u32> = op.args.iter().map(|&i| qubits[i as usize]).collect();
        match op.callee {
            BodyCallee::Barrier => {
                if actual_qubits.is_empty() {
                    circuit.add_barrier(&[]);
                } else {
                    for chunk in actual_qubits.chunks(MAX_BARRIER_QUBITS) {
                        circuit.add_barrier(chunk);
                    }
                }
            }
            BodyCallee::Builtin(builtin) => {
                let actual_params: Vec<f64> =
                    op.params.iter().map(|e| e.eval_with(params)).collect();
                builtin.emit(&actual_qubits, &actual_params, circuit);
            }
            BodyCallee::User(inner) => {
                let actual_params: Vec<f64> =
                    op.params.iter().map(|e| e.eval_with(params)).collect();
                expand_user_gate(gates, inner, &actual_qubits, &actual_params, circuit);
            }
        }
    }
}

/// Streaming QASM 2 parser.
pub struct Parser<R: BufRead> {
    lexer: Lexer<R>,
    peeked: Option<Token>,
    regs: Vec<Register>,
    gates: Vec<UserGate>,
    opaque: Vec<Sym>,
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
            gates: Vec::new(),
            opaque: Vec::new(),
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

    // ---- circuit access ---------------------------------------------------

    fn take_circuit(&mut self) -> Circuit {
        self.circuit
            .take()
            .unwrap_or_else(|| Circuit::new(self.num_qubits, self.num_clbits))
    }

    fn with_circuit<T>(&mut self, f: impl FnOnce(&mut Circuit) -> T) -> T {
        let mut circuit = self.take_circuit();
        let result = f(&mut circuit);
        self.circuit = Some(circuit);
        result
    }

    fn circuit_mut(&mut self) -> &mut Circuit {
        if self.circuit.is_none() {
            self.circuit = Some(Circuit::new(self.num_qubits, self.num_clbits));
        }
        self.circuit.as_mut().expect("circuit is initialised")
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

    // ---- name classification ---------------------------------------------

    fn is_opaque(&self, sym: Sym) -> bool {
        self.opaque.contains(&sym)
    }

    fn callee_name(&self, callee: Callee) -> &str {
        match callee {
            Callee::Builtin(b) => b.name(),
            Callee::User(idx) => self.resolve_name(self.gates[idx].name),
        }
    }

    fn callee_arity(&self, callee: Callee) -> usize {
        match callee {
            Callee::Builtin(b) => b.arity() as usize,
            Callee::User(idx) => self.gates[idx].qargs.len(),
        }
    }

    fn callee_num_params(&self, callee: Callee) -> usize {
        match callee {
            Callee::Builtin(b) => b.num_params() as usize,
            Callee::User(idx) => self.gates[idx].params.len(),
        }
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
            OpaqueDecl,
            If,
            Call(Callee),
            OpaqueCall,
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
                "opaque" => Stmt::OpaqueDecl,
                "if" => Stmt::If,
                other => match Builtin::lookup(other) {
                    Some(b) => Stmt::Call(Callee::Builtin(b)),
                    None => {
                        if let Some(idx) = self.gates.iter().position(|g| g.name == sym) {
                            Stmt::Call(Callee::User(idx))
                        } else if self.is_opaque(sym) {
                            Stmt::OpaqueCall
                        } else {
                            Stmt::Unknown
                        }
                    }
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
            Stmt::GateDecl => self.parse_gate_decl(span),
            Stmt::OpaqueDecl => self.parse_opaque_decl(span),
            Stmt::If => self.parse_if(span),
            Stmt::Call(callee) => self.parse_gate_call(callee, span),
            Stmt::OpaqueCall => {
                let name = self.owned_name(sym);
                Err(ParseError::new(
                    span,
                    format!("gate `{name}` is opaque and cannot be lowered"),
                ))
            }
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

    // ---- user-defined and opaque gates ------------------------------------

    fn check_new_gate_name(&self, name: Sym, name_span: Span) -> Result<(), ParseError> {
        if self.gates.iter().any(|g| g.name == name) || self.opaque.contains(&name) {
            return Err(ParseError::new(
                name_span,
                format!("duplicate gate name `{}`", self.resolve_name(name)),
            ));
        }
        if is_reserved_gate_name(self.resolve_name(name)) {
            return Err(ParseError::new(
                name_span,
                format!(
                    "`{}` is a reserved name and cannot be redefined",
                    self.resolve_name(name)
                ),
            ));
        }
        Ok(())
    }

    /// Parse the formal parameter list `(p1, p2, ...)` if present.
    fn parse_formal_params(&mut self) -> Result<Vec<Sym>, ParseError> {
        let mut params = Vec::new();
        if self.peek()?.kind != TokenKind::LParen {
            return Ok(params);
        }
        self.next()?;
        if self.peek()?.kind != TokenKind::RParen {
            loop {
                let (psym, pspan) = self.expect_ident("parameter name")?;
                {
                    let pname = self.resolve_name(psym);
                    if is_reserved_param_name(pname) {
                        return Err(ParseError::new(
                            pspan,
                            format!("`{pname}` cannot be used as a parameter name"),
                        ));
                    }
                    if params.contains(&psym) {
                        return Err(ParseError::new(
                            pspan,
                            format!("duplicate parameter name `{pname}`"),
                        ));
                    }
                }
                if params.len() >= u16::MAX as usize {
                    return Err(ParseError::new(pspan, "too many formal parameters"));
                }
                params.push(psym);
                if self.peek()?.kind == TokenKind::Comma {
                    self.next()?;
                } else {
                    break;
                }
            }
        }
        self.expect(TokenKind::RParen, "`)`")?;
        Ok(params)
    }

    /// Parse the formal qubit argument list `q1, q2, ...` (at least one).
    fn parse_formal_qargs(&mut self, params: &[Sym]) -> Result<Vec<Sym>, ParseError> {
        let mut qargs: Vec<Sym> = Vec::new();
        if self.peek()?.kind == TokenKind::LBrace || self.peek()?.kind == TokenKind::Semicolon {
            let tok = self.peek()?;
            return Err(ParseError::new(
                tok.span,
                "expected at least one qubit argument name",
            ));
        }
        loop {
            let (qsym, qspan) = self.expect_ident("qubit argument name")?;
            {
                let qname = self.resolve_name(qsym);
                if qargs.contains(&qsym) {
                    return Err(ParseError::new(
                        qspan,
                        format!("duplicate qubit argument name `{qname}`"),
                    ));
                }
                if params.contains(&qsym) {
                    return Err(ParseError::new(
                        qspan,
                        format!("`{qname}` is already a parameter name"),
                    ));
                }
            }
            qargs.push(qsym);
            if self.peek()?.kind == TokenKind::Comma {
                self.next()?;
            } else {
                break;
            }
        }
        Ok(qargs)
    }

    fn parse_gate_decl(&mut self, _keyword_span: Span) -> Result<(), ParseError> {
        self.next()?; // `gate`
        let (name, name_span) = self.expect_ident("gate name")?;
        self.check_new_gate_name(name, name_span)?;
        let params = self.parse_formal_params()?;
        let qargs = self.parse_formal_qargs(&params)?;
        self.expect(TokenKind::LBrace, "`{`")?;

        let mut body: Vec<BodyOp> = Vec::new();
        loop {
            let tok = self.peek()?;
            match tok.kind {
                TokenKind::RBrace => {
                    self.next()?;
                    break;
                }
                TokenKind::Ident(sym) => {
                    self.parse_body_op(sym, tok.span, &params, &qargs, &mut body)?;
                }
                _ => {
                    return Err(ParseError::new(
                        tok.span,
                        "expected an operation or `}` in gate body",
                    ));
                }
            }
        }

        let mut depth = 1usize;
        let mut expanded_len = 0usize;
        for op in &body {
            let nodes = match op.callee {
                BodyCallee::Barrier => 1,
                BodyCallee::Builtin(b) => b.native_nodes(),
                BodyCallee::User(inner) => {
                    depth = depth.max(self.gates[inner].depth.saturating_add(1));
                    self.gates[inner].expanded_len
                }
            };
            expanded_len = expanded_len.saturating_add(nodes);
        }
        if depth > MAX_GATE_DEPTH {
            return Err(ParseError::new(
                name_span,
                format!(
                    "gate `{}` exceeds the maximum gate nesting depth ({MAX_GATE_DEPTH})",
                    self.resolve_name(name)
                ),
            ));
        }
        if expanded_len > MAX_GATE_EXPANSION {
            return Err(ParseError::new(
                name_span,
                format!(
                    "gate `{}` expands to more than {MAX_GATE_EXPANSION} operations per call",
                    self.resolve_name(name)
                ),
            ));
        }
        self.gates.push(UserGate {
            name,
            params,
            qargs,
            body,
            depth,
            expanded_len,
        });
        Ok(())
    }

    fn parse_opaque_decl(&mut self, _keyword_span: Span) -> Result<(), ParseError> {
        self.next()?; // `opaque`
        let (name, name_span) = self.expect_ident("gate name")?;
        self.check_new_gate_name(name, name_span)?;
        let params = self.parse_formal_params()?;
        let _qargs = self.parse_formal_qargs(&params)?;
        self.expect_semicolon()?;
        self.opaque.push(name);
        Ok(())
    }

    fn parse_body_op(
        &mut self,
        sym: Sym,
        span: Span,
        formal_params: &[Sym],
        qargs: &[Sym],
        body: &mut Vec<BodyOp>,
    ) -> Result<(), ParseError> {
        enum Kind {
            Barrier,
            Gate(Callee),
            Opaque,
            Disallowed,
            Unknown,
        }
        let kind = {
            let name = self.resolve_name(sym);
            match name {
                "barrier" => Kind::Barrier,
                "measure" | "reset" | "if" | "gate" | "opaque" | "qreg" | "creg" | "include"
                | "OPENQASM" => Kind::Disallowed,
                _ => match Builtin::lookup(name) {
                    Some(b) => Kind::Gate(Callee::Builtin(b)),
                    None => {
                        if let Some(idx) = self.gates.iter().position(|g| g.name == sym) {
                            Kind::Gate(Callee::User(idx))
                        } else if self.is_opaque(sym) {
                            Kind::Opaque
                        } else {
                            Kind::Unknown
                        }
                    }
                },
            }
        };

        match kind {
            Kind::Disallowed => Err(ParseError::new(
                span,
                format!(
                    "`{}` is not allowed inside a gate body",
                    self.resolve_name(sym)
                ),
            )),
            Kind::Unknown => Err(ParseError::new(
                span,
                format!("unknown gate `{}` in gate body", self.resolve_name(sym)),
            )),
            Kind::Opaque => Err(ParseError::new(
                span,
                format!(
                    "gate `{}` is opaque and cannot be lowered",
                    self.resolve_name(sym)
                ),
            )),
            Kind::Barrier => {
                self.next()?; // `barrier`
                let mut args = Vec::new();
                if self.peek()?.kind != TokenKind::Semicolon {
                    loop {
                        let (arg_sym, arg_span) = self.expect_ident("qubit argument")?;
                        let Some(idx) = qargs.iter().position(|&q| q == arg_sym) else {
                            return Err(ParseError::new(
                                arg_span,
                                format!(
                                    "unknown qubit argument `{}` in gate body",
                                    self.resolve_name(arg_sym)
                                ),
                            ));
                        };
                        args.push(idx as u32);
                        if self.peek()?.kind == TokenKind::Comma {
                            self.next()?;
                        } else {
                            break;
                        }
                    }
                }
                self.expect_semicolon()?;
                body.push(BodyOp {
                    callee: BodyCallee::Barrier,
                    params: Vec::new(),
                    args,
                });
                Ok(())
            }
            Kind::Gate(callee) => {
                let gname = self.callee_name(callee).to_owned();
                self.next()?; // gate name
                let mut params = Vec::new();
                if self.peek()?.kind == TokenKind::LParen {
                    self.next()?;
                    if self.peek()?.kind != TokenKind::RParen {
                        loop {
                            params.push(self.parse_expr(formal_params)?);
                            if self.peek()?.kind == TokenKind::Comma {
                                self.next()?;
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(TokenKind::RParen, "`)`")?;
                }
                let expected_params = self.callee_num_params(callee);
                if params.len() != expected_params {
                    return Err(ParseError::new(
                        span,
                        format!(
                            "gate `{gname}` expects {expected_params} parameter(s), got {}",
                            params.len()
                        ),
                    ));
                }

                let mut args = Vec::new();
                loop {
                    let (arg_sym, arg_span) = self.expect_ident("qubit argument")?;
                    let Some(idx) = qargs.iter().position(|&q| q == arg_sym) else {
                        return Err(ParseError::new(
                            arg_span,
                            format!(
                                "unknown qubit argument `{}` in gate body",
                                self.resolve_name(arg_sym)
                            ),
                        ));
                    };
                    args.push(idx as u32);
                    if self.peek()?.kind == TokenKind::Comma {
                        self.next()?;
                    } else {
                        break;
                    }
                }
                let expected_arity = self.callee_arity(callee);
                if args.len() != expected_arity {
                    return Err(ParseError::new(
                        span,
                        format!(
                            "gate `{gname}` expects {expected_arity} qubit operand(s), got {}",
                            args.len()
                        ),
                    ));
                }
                self.expect_semicolon()?;

                let body_callee = match callee {
                    Callee::Builtin(b) => BodyCallee::Builtin(b),
                    Callee::User(idx) => BodyCallee::User(idx),
                };
                body.push(BodyOp {
                    callee: body_callee,
                    params,
                    args,
                });
                Ok(())
            }
        }
    }

    // ---- arguments and calls ----------------------------------------------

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

    fn emit_callee(&mut self, callee: Callee, qubits: &[u32], params: &[f64]) {
        match callee {
            Callee::Builtin(builtin) => self.with_circuit(|c| builtin.emit(qubits, params, c)),
            Callee::User(idx) => {
                let mut circuit = self.take_circuit();
                expand_user_gate(&self.gates, idx, qubits, params, &mut circuit);
                self.circuit = Some(circuit);
            }
        }
    }

    fn parse_gate_call(&mut self, callee: Callee, name_span: Span) -> Result<(), ParseError> {
        self.next()?; // gate name
        let mut params = Vec::new();
        if self.peek()?.kind == TokenKind::LParen {
            self.next()?;
            if self.peek()?.kind != TokenKind::RParen {
                loop {
                    params.push(self.parse_expr(&[])?.eval());
                    if self.peek()?.kind == TokenKind::Comma {
                        self.next()?;
                    } else {
                        break;
                    }
                }
            }
            self.expect(TokenKind::RParen, "`)`")?;
        }
        let expected_params = self.callee_num_params(callee);
        if params.len() != expected_params {
            return Err(ParseError::new(
                name_span,
                format!(
                    "gate `{}` expects {expected_params} parameter(s), got {}",
                    self.callee_name(callee),
                    params.len()
                ),
            ));
        }

        let args = self.parse_args()?;
        let expected_arity = self.callee_arity(callee);
        if args.len() != expected_arity {
            return Err(ParseError::new(
                name_span,
                format!(
                    "gate `{}` expects {expected_arity} qubit operand(s), got {}",
                    self.callee_name(callee),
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
                self.emit_callee(callee, &qubits, &params);
            }
            Resolved::All { size, .. } => {
                let mut bases = Vec::with_capacity(resolved.len());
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
                            bases.push(*offset);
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
                    let iteration: Vec<u32> = bases.iter().map(|base| base + i).collect();
                    self.emit_callee(callee, &iteration, &params);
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

    // ---- classical control ------------------------------------------------

    fn parse_if(&mut self, _keyword_span: Span) -> Result<(), ParseError> {
        self.next()?; // `if`
        self.expect(TokenKind::LParen, "`(`")?;
        let (reg_sym, reg_span) = self.expect_ident("classical register name")?;
        let reg = self.regs.iter().find(|r| r.name == reg_sym).copied();
        let Some(reg) = reg else {
            return Err(ParseError::new(
                reg_span,
                format!("unknown register `{}`", self.resolve_name(reg_sym)),
            ));
        };
        if reg.kind != RegKind::Clbit {
            return Err(ParseError::new(
                reg_span,
                format!(
                    "`{}` is not a classical register",
                    self.resolve_name(reg_sym)
                ),
            ));
        }
        self.expect(TokenKind::EqEq, "`==`")?;
        let value_tok = self.next()?;
        let value = match value_tok.kind {
            TokenKind::Int(v) => v,
            _ => {
                return Err(ParseError::new(
                    value_tok.span,
                    "expected a non-negative integer condition value",
                ));
            }
        };
        if reg.size < 64 && value >= (1u64 << reg.size) {
            return Err(ParseError::new(
                value_tok.span,
                format!(
                    "condition value {value} does not fit in register `{}` of size {}",
                    self.resolve_name(reg_sym),
                    reg.size
                ),
            ));
        }
        self.expect(TokenKind::RParen, "`)`")?;

        let cond = Condition {
            offset: reg.offset,
            width: reg.size,
            value,
        };

        // The guarded operation must be a gate call, measure, or reset.
        let tok = self.peek()?;
        let TokenKind::Ident(sym) = tok.kind else {
            return Err(ParseError::new(
                tok.span,
                "expected a gate, measure, or reset after `if (...)`",
            ));
        };
        enum Guard {
            Gate(Callee),
            Measure,
            Reset,
            Barrier,
            Opaque,
            Invalid,
        }
        let guard = {
            let name = self.resolve_name(sym);
            match name {
                "measure" => Guard::Measure,
                "reset" => Guard::Reset,
                "barrier" => Guard::Barrier,
                "if" | "gate" | "opaque" | "qreg" | "creg" | "include" | "OPENQASM" => {
                    Guard::Invalid
                }
                _ => match Builtin::lookup(name) {
                    Some(b) => Guard::Gate(Callee::Builtin(b)),
                    None => {
                        if let Some(idx) = self.gates.iter().position(|g| g.name == sym) {
                            Guard::Gate(Callee::User(idx))
                        } else if self.is_opaque(sym) {
                            Guard::Opaque
                        } else {
                            Guard::Invalid
                        }
                    }
                },
            }
        };
        let span = tok.span;
        match guard {
            Guard::Barrier => Err(ParseError::new(
                span,
                "a barrier cannot be conditionally executed",
            )),
            Guard::Opaque => Err(ParseError::new(
                span,
                format!(
                    "gate `{}` is opaque and cannot be lowered",
                    self.resolve_name(sym)
                ),
            )),
            Guard::Invalid => Err(ParseError::new(
                span,
                "expected a gate, measure, or reset after `if (...)`",
            )),
            Guard::Gate(callee) => {
                self.with_circuit(|c| c.add_if(cond));
                self.parse_gate_call(callee, span)?;
                self.with_circuit(|c| c.add_end_if());
                Ok(())
            }
            Guard::Measure => {
                self.with_circuit(|c| c.add_if(cond));
                self.parse_measure(span)?;
                self.with_circuit(|c| c.add_end_if());
                Ok(())
            }
            Guard::Reset => {
                self.with_circuit(|c| c.add_if(cond));
                self.parse_reset(span)?;
                self.with_circuit(|c| c.add_end_if());
                Ok(())
            }
        }
    }

    // ---- expressions ------------------------------------------------------

    fn parse_expr(&mut self, scope: &[Sym]) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_term(scope)?;
        loop {
            let op = match self.peek()?.kind {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => return Ok(lhs),
            };
            self.next()?;
            let rhs = self.parse_term(scope)?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
    }

    fn parse_term(&mut self, scope: &[Sym]) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_unary(scope)?;
        loop {
            let op = match self.peek()?.kind {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                _ => return Ok(lhs),
            };
            self.next()?;
            let rhs = self.parse_unary(scope)?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
    }

    fn parse_unary(&mut self, scope: &[Sym]) -> Result<Expr, ParseError> {
        match self.peek()?.kind {
            TokenKind::Minus => {
                self.next()?;
                let operand = self.parse_unary(scope)?;
                Ok(Expr::Neg(Box::new(operand)))
            }
            TokenKind::Plus => {
                self.next()?;
                self.parse_unary(scope)
            }
            _ => self.parse_power(scope),
        }
    }

    fn parse_power(&mut self, scope: &[Sym]) -> Result<Expr, ParseError> {
        let base = self.parse_atom(scope)?;
        if self.peek()?.kind == TokenKind::Caret {
            self.next()?;
            let exponent = self.parse_unary(scope)?;
            Ok(Expr::Binary {
                op: BinOp::Pow,
                lhs: Box::new(base),
                rhs: Box::new(exponent),
            })
        } else {
            Ok(base)
        }
    }

    fn parse_atom(&mut self, scope: &[Sym]) -> Result<Expr, ParseError> {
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
                let inner = self.parse_expr(scope)?;
                self.expect(TokenKind::RParen, "`)`")?;
                Ok(inner)
            }
            TokenKind::Ident(sym) => {
                if let Some(index) = scope.iter().position(|&s| s == sym) {
                    self.next()?;
                    return Ok(Expr::Param(index as u16));
                }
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
                        let arg = self.parse_expr(scope)?;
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

fn is_keyword(name: &str) -> bool {
    matches!(
        name,
        "OPENQASM"
            | "include"
            | "qreg"
            | "creg"
            | "gate"
            | "opaque"
            | "barrier"
            | "measure"
            | "reset"
            | "if"
    )
}

fn is_reserved_param_name(name: &str) -> bool {
    matches!(name, "pi" | "sin" | "cos" | "tan" | "exp" | "ln" | "sqrt")
}

fn is_reserved_gate_name(name: &str) -> bool {
    is_keyword(name) || is_reserved_param_name(name) || Builtin::lookup(name).is_some()
}
