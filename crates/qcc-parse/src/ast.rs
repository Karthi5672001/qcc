//! Expression AST for QASM 2 gate parameters.
//!
//! Only expressions need a tree; statements are lowered straight into
//! `qcc_core::Circuit` as they are parsed.

use std::f64::consts::PI;

/// Binary operators, in the precedence order used by the parser:
/// `^` highest, then `* /`, then `+ -`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

/// The mathematical functions accepted in QASM 2 parameter expressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathFn {
    Sin,
    Cos,
    Tan,
    Exp,
    Ln,
    Sqrt,
}

impl MathFn {
    /// Look up a function by name.
    pub fn lookup(name: &str) -> Option<MathFn> {
        Some(match name {
            "sin" => MathFn::Sin,
            "cos" => MathFn::Cos,
            "tan" => MathFn::Tan,
            "exp" => MathFn::Exp,
            "ln" => MathFn::Ln,
            "sqrt" => MathFn::Sqrt,
            _ => return None,
        })
    }

    /// Apply the function.
    pub fn apply(self, x: f64) -> f64 {
        match self {
            MathFn::Sin => x.sin(),
            MathFn::Cos => x.cos(),
            MathFn::Tan => x.tan(),
            MathFn::Exp => x.exp(),
            MathFn::Ln => x.ln(),
            MathFn::Sqrt => x.sqrt(),
        }
    }
}

/// A parameter expression.
///
/// The parser builds `Neg` for unary minus without constant folding, so the
/// tree mirrors the source (`-2` is `Neg(Number(2.0))`).
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// Numeric literal (integer literals are converted to `f64`).
    Number(f64),
    /// The constant `pi`.
    Pi,
    /// Unary minus.
    Neg(Box<Expr>),
    /// Binary operation.
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    /// Mathematical function call `func(arg)`.
    Call { func: MathFn, arg: Box<Expr> },
}

impl Expr {
    /// Evaluate using IEEE-754 double arithmetic (QASM 2's `double`).
    pub fn eval(&self) -> f64 {
        match self {
            Expr::Number(v) => *v,
            Expr::Pi => PI,
            Expr::Neg(e) => -e.eval(),
            Expr::Binary { op, lhs, rhs } => {
                let a = lhs.eval();
                let b = rhs.eval();
                match op {
                    BinOp::Add => a + b,
                    BinOp::Sub => a - b,
                    BinOp::Mul => a * b,
                    BinOp::Div => a / b,
                    BinOp::Pow => a.powf(b),
                }
            }
            Expr::Call { func, arg } => func.apply(arg.eval()),
        }
    }
}
