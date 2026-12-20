//! Executable specification for QASM 2 parameter-expression parsing.
//!
//! `parser::parse_expression_str` starts as a `todo!()`; these tests define
//! what "done" means for it.

use qcc_parse::Span;
use qcc_parse::ast::{BinOp, Expr, MathFn};
use qcc_parse::parser::parse_expression_str;
use std::f64::consts::PI;

fn parse(src: &str) -> Expr {
    parse_expression_str(src).unwrap_or_else(|e| panic!("{src:?}: {e}"))
}

fn eval(src: &str) -> f64 {
    parse(src).eval()
}

fn err_span(src: &str) -> Span {
    parse_expression_str(src)
        .expect_err(&format!("expected error for {src:?}"))
        .span
}

#[track_caller]
fn assert_close(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
        "got {got}, want {want}"
    );
}

#[test]
fn literals_and_pi() {
    assert_close(eval("0"), 0.0);
    assert_close(eval("7"), 7.0);
    assert_close(eval("0.5"), 0.5);
    assert_close(eval(".5"), 0.5);
    assert_close(eval("5."), 5.0);
    assert_close(eval("1e-3"), 0.001);
    assert_close(eval("2.5E+2"), 250.0);
    assert_close(eval("pi"), PI);
    assert_close(eval("2*pi"), 2.0 * PI);
}

#[test]
fn precedence_and_associativity() {
    assert_close(eval("1 + 2 * 3"), 7.0);
    assert_close(eval("(1 + 2) * 3"), 9.0);
    assert_close(eval("10 - 4 - 3"), 3.0);
    assert_close(eval("8 / 4 / 2"), 1.0);
    assert_close(eval("2 + 3 * 4 - 5 / 2"), 11.5);
    assert_close(eval("2 * 3 ^ 2"), 18.0);
    assert_close(eval("2 ^ 3 ^ 2"), 512.0); // right-associative
    assert_close(eval("-2 ^ 2"), -4.0); // unary minus is looser than ^
    assert_close(eval("(-2) ^ 2"), 4.0);
    assert_close(eval("2 ^ -1"), 0.5); // unary minus allowed in exponent
    assert_close(eval("-3 * -4"), 12.0);
}

#[test]
fn unary_operators() {
    assert_close(eval("+5"), 5.0);
    assert_close(eval("-5"), -5.0);
    assert_close(eval("--5"), 5.0);
    assert_close(eval("+-5"), -5.0);
    assert_close(eval("-(2 + 3)"), -5.0);
    assert_eq!(parse("-2"), Expr::Neg(Box::new(Expr::Number(2.0))));
    assert_eq!(parse("+2"), Expr::Number(2.0));
}

#[test]
fn functions() {
    assert_close(eval("sin(pi/2)"), 1.0);
    assert_close(eval("cos(0)"), 1.0);
    assert_close(eval("tan(0)"), 0.0);
    assert_close(eval("exp(0)"), 1.0);
    assert_close(eval("ln(exp(1))"), 1.0);
    assert_close(eval("sqrt(9)"), 3.0);
    assert_close(eval("sin(cos(0))"), 1.0_f64.sin());
    assert_close(eval("2 * sin(pi / 2) + 1"), 3.0);
    assert_close(eval("sin(pi/4)^2 + cos(pi/4)^2"), 1.0);
}

#[test]
fn whitespace_and_comments_are_allowed_anywhere() {
    assert_close(eval("1+2*3"), 7.0);
    assert_close(eval(" 1 + 2 "), 3.0);
    assert_close(eval("1 + /* inline */ 2 * pi"), 1.0 + 2.0 * PI);
    assert_close(eval("1 + // trailing\n 2"), 3.0);
    assert_close(eval("sin ( 0 )"), 0.0);
    assert_close(eval("2 ^ 3 ^ 2\n"), 512.0);
}

#[test]
fn ast_shape() {
    assert_eq!(
        parse("1 + 2 * pi"),
        Expr::Binary {
            op: BinOp::Add,
            lhs: Box::new(Expr::Number(1.0)),
            rhs: Box::new(Expr::Binary {
                op: BinOp::Mul,
                lhs: Box::new(Expr::Number(2.0)),
                rhs: Box::new(Expr::Pi),
            }),
        }
    );
    assert_eq!(
        parse("sin(0)"),
        Expr::Call {
            func: MathFn::Sin,
            arg: Box::new(Expr::Number(0.0)),
        }
    );
}

#[test]
fn errors_have_positions_and_messages() {
    let cases: &[(&str, u32, u32)] = &[
        // Missing expression at end of input or at a closing paren.
        ("", 1, 1),
        ("   ", 1, 4),
        ("()", 1, 2),
        // Missing operand after an operator.
        ("1 +", 1, 4),
        ("2 ^", 1, 4),
        ("1 + 2 *", 1, 8),
        ("2 * * 3", 1, 5),
        // Trailing tokens after a complete expression.
        ("1 2", 1, 3),
        ("pi(2)", 1, 3),
        ("2 pi", 1, 3),
        ("(1+2))", 1, 6),
        // Parentheses must balance.
        ("(1 + 2", 1, 7),
        ("1 + 2)", 1, 6),
        // Function calls require parentheses.
        ("sin", 1, 4),
        ("sin 0", 1, 5),
        ("sin + 1", 1, 5),
        ("sqrt", 1, 5),
        ("cos(sin)", 1, 8),
        // Unknown identifiers and unknown functions.
        ("foo", 1, 1),
        ("PI", 1, 1),
        ("log(1)", 1, 1),
        ("2 + foo", 1, 5),
        ("theta", 1, 1),
        // Lexing errors surface as parse errors with the same span.
        ("1 + @", 1, 5),
        ("2 . 3", 1, 3),
        ("1 = 2", 1, 3),
    ];

    for &(src, line, col) in cases {
        let err = parse_expression_str(src).expect_err(&format!("expected an error for {src:?}"));
        assert_eq!(err.span, Span::new(line, col), "source: {src:?}");
        assert!(!err.message.is_empty(), "source: {src:?}");
    }

    // Display includes the position.
    let err = parse_expression_str("1 +").unwrap_err();
    assert!(err.to_string().contains("1:4"), "display was {err:?}");
}

#[test]
fn comment_or_newline_cannot_separate_complete_expression_into_silence() {
    // A comment is whitespace, so the second expression is a trailing token.
    assert_eq!(err_span("1 /* c */ 2"), Span::new(1, 11));
    // Comment-only input reaches EOF at the right position.
    assert_eq!(err_span("// nothing here"), Span::new(1, 16));
}
