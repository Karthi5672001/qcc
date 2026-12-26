//! The gross code `[[144,12,12]]` from Bravyi et al., "High-threshold and
//! low-overhead fault-tolerant quantum memory", Nature 627, 778 (2024),
//! constructed as a bivariate bicycle CSS code and checked against the
//! public `StabilizerCode` API.
//!
//! Bivariate bicycle construction on a torus of dimensions L x M:
//!
//!     H_X = [ A | B ],    H_Z = [ B^T | A^T ]
//!
//! with the gross code's polynomials
//!
//!     A = 1 + x + x^{-1} y^3,    B = 1 + y + x^3 y^{-1}
//!
//! over Z_12 x Z_6, giving n = 2*L*M = 144 and k = 12.

use qcc_qec::StabilizerCode;

const L: usize = 12;
const M: usize = 6;

fn idx(i: isize, j: isize) -> usize {
    (i.rem_euclid(L as isize) as usize) * M + (j.rem_euclid(M as isize) as usize)
}

/// One row per (i, j) in Z_L x Z_M: the support of f(S) acting on that site,
/// shifted by `offset` into the second qubit block.
fn circulant_block(terms: &[(isize, isize)], offset: usize) -> Vec<Vec<usize>> {
    (0..L * M)
        .map(|p| {
            let i = (p / M) as isize;
            let j = (p % M) as isize;
            terms
                .iter()
                .map(|&(a, b)| offset + idx(i + a, j + b))
                .collect()
        })
        .collect()
}

fn transpose_terms(terms: &[(isize, isize)]) -> Vec<(isize, isize)> {
    terms.iter().map(|&(a, b)| (-a, -b)).collect()
}

fn gross_code() -> StabilizerCode {
    let a = [(0, 0), (1, 0), (-1, 3)];
    let b = [(0, 0), (0, 1), (3, -1)];
    let n = 2 * L * M;

    // H_X = [A | B]
    let mut hx = circulant_block(&a, 0);
    for (row, cols) in hx.iter_mut().zip(circulant_block(&b, L * M)) {
        row.extend(cols);
        row.sort_unstable();
    }

    // H_Z = [B^T | A^T]
    let mut hz = circulant_block(&transpose_terms(&b), 0);
    for (row, cols) in hz
        .iter_mut()
        .zip(circulant_block(&transpose_terms(&a), L * M))
    {
        row.extend(cols);
        row.sort_unstable();
    }

    StabilizerCode::from_css_matrices("gross[[144,12,12]]", n, &hx, &hz)
        .expect("the gross code checks must be orthogonal")
}

#[test]
fn gross_code_constructs_as_144_12_css() {
    let code = gross_code();

    assert_eq!(code.n(), 144, "gross code has 144 physical qubits");
    assert_eq!(code.k(), 12, "gross code encodes 12 logical qubits");
    assert!(code.is_css(), "bivariate bicycle codes are CSS");
    code.validate()
        .expect("stabilizers and logicals must validate");

    // Logicals are representatives of the quotient spaces, so their weights are
    // upper bounds on the true distance, not the distance itself.
    for (i, lz) in code.logical_z().iter().enumerate() {
        assert!(
            lz.weight() >= 12,
            "logical Z[{i}] has weight {}, below the published distance 12",
            lz.weight()
        );
    }
    for (i, lx) in code.logical_x().iter().enumerate() {
        assert!(
            lx.weight() >= 12,
            "logical X[{i}] has weight {}, below the published distance 12",
            lx.weight()
        );
    }
}
