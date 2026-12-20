//! QASM 2 recursive-descent parser.
//!
//! Current state: only the expression-parser seam exists, as a `todo!()`
//! specified by `tests/expr.rs`. Statement parsing and lowering come next.

use crate::ast::Expr;
use crate::error::ParseError;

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
///
/// # Example
///
/// ```ignore
/// let e = parse_expression_str("2 * pi + sin(pi / 2)").unwrap();
/// assert!((e.eval() - (2.0 * std::f64::consts::PI + 1.0)).abs() < 1e-12);
/// ```
pub fn parse_expression_str(src: &str) -> Result<Expr, ParseError> {
    let _ = src;
    todo!("implement expression parsing against tests/expr.rs")
}
