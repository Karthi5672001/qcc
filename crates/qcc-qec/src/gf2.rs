//! GF(2) linear algebra over packed bit vectors.
//!
//! Vectors are `Vec<u64>` with bit `i` stored in word `i / 64` at position
//! `i % 64`. Rows are manipulated by XOR only, which keeps the code exact.

/// Number of 64-bit words needed for `bits` bits.
pub(crate) fn words_for(bits: usize) -> usize {
    bits.div_ceil(64)
}

/// Read bit `i`.
pub(crate) fn bit(v: &[u64], i: usize) -> bool {
    (v[i / 64] >> (i % 64)) & 1 == 1
}

/// Set bit `i`.
pub(crate) fn set_bit(v: &mut [u64], i: usize) {
    v[i / 64] |= 1 << (i % 64);
}

/// XOR `src` into `dst`.
pub(crate) fn xor_into(dst: &mut [u64], src: &[u64]) {
    for (a, b) in dst.iter_mut().zip(src.iter()) {
        *a ^= b;
    }
}

/// Whether every bit is zero.
pub(crate) fn is_zero(v: &[u64]) -> bool {
    v.iter().all(|&w| w == 0)
}

/// Reduced row echelon form. Returns the non-zero reduced rows and their
/// pivot columns in row order.
pub(crate) fn rref(mut rows: Vec<Vec<u64>>) -> (Vec<Vec<u64>>, Vec<usize>) {
    rows.retain(|r| !is_zero(r));
    let words = rows.first().map_or(0, Vec::len);
    let mut pivots = Vec::new();
    let mut next = 0usize;
    for col in 0..(words * 64) {
        let Some(found) = (next..rows.len()).find(|&r| bit(&rows[r], col)) else {
            continue;
        };
        rows.swap(next, found);
        let pivot = rows[next].clone();
        for (r, row) in rows.iter_mut().enumerate() {
            if r != next && bit(row, col) {
                xor_into(row, &pivot);
            }
        }
        pivots.push(col);
        next += 1;
        if next == rows.len() {
            break;
        }
    }
    rows.truncate(next);
    (rows, pivots)
}

/// Nullspace (kernel) of the linear map whose rows are given, over `cols`-bit
/// vectors.
pub(crate) fn nullspace(rows: &[Vec<u64>], cols: usize) -> Vec<Vec<u64>> {
    let words = words_for(cols);
    let (reduced, pivots) = rref(rows.to_vec());
    let mut basis = Vec::new();
    for free in 0..cols {
        if pivots.contains(&free) {
            continue;
        }
        let mut v = vec![0u64; words];
        set_bit(&mut v, free);
        for (row, &pivot) in reduced.iter().zip(pivots.iter()) {
            if bit(row, free) {
                set_bit(&mut v, pivot);
            }
        }
        basis.push(v);
    }
    basis
}

/// Whether `v` lies in the span of `basis`.
pub(crate) fn in_span(basis: &[Vec<u64>], v: &[u64]) -> bool {
    let (reduced, pivots) = rref(basis.to_vec());
    let mut v = v.to_vec();
    for (row, &pivot) in reduced.iter().zip(pivots.iter()) {
        if bit(&v, pivot) {
            xor_into(&mut v, row);
        }
    }
    is_zero(&v)
}

/// Express `v` as a combination of `basis` rows, returning coefficient bits
/// (bit `i` means `basis[i]`), or `None` if `v` is not in the span.
#[allow(dead_code)]
pub(crate) fn solve_in_span(basis: &[Vec<u64>], v: &[u64]) -> Option<Vec<u64>> {
    let k = basis.len();
    let words = basis.first().map_or(1, Vec::len);
    let coeff_words = words_for(k.max(1));
    // Augmented rows: (vector, coefficient vector).
    let mut rows: Vec<(Vec<u64>, Vec<u64>)> = basis
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut coeff = vec![0u64; coeff_words];
            set_bit(&mut coeff, i);
            (row.clone(), coeff)
        })
        .collect();
    let mut target = v.to_vec();
    let mut target_coeff = vec![0u64; coeff_words];
    let mut next = 0usize;
    for col in 0..(words * 64) {
        let Some(found) = (next..rows.len()).find(|&r| bit(&rows[r].0, col)) else {
            continue;
        };
        rows.swap(next, found);
        let (pivot_vec, pivot_coeff) = rows[next].clone();
        if bit(&target, col) {
            xor_into(&mut target, &pivot_vec);
            xor_into(&mut target_coeff, &pivot_coeff);
        }
        for (r, (row_vec, row_coeff)) in rows.iter_mut().enumerate() {
            if r != next && bit(row_vec, col) {
                xor_into(row_vec, &pivot_vec);
                xor_into(row_coeff, &pivot_coeff);
            }
        }
        next += 1;
        if next == rows.len() {
            break;
        }
    }
    if is_zero(&target) {
        Some(target_coeff)
    } else {
        None
    }
}

/// Invert a `k x k` GF(2) matrix given as packed rows, or `None` if singular.
pub(crate) fn inverse(matrix: &[Vec<u64>], k: usize) -> Option<Vec<Vec<u64>>> {
    let words = words_for(k.max(1));
    let mut aug: Vec<Vec<u64>> = matrix
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            r.resize(words, 0);
            let mut right = vec![0u64; words];
            set_bit(&mut right, i);
            r.extend_from_slice(&right);
            r
        })
        .collect();
    let total_words = aug[0].len();
    for (next, col) in (0..k).enumerate() {
        let found = (next..k).find(|&r| bit(&aug[r], col))?;
        aug.swap(next, found);
        let pivot = aug[next].clone();
        for (r, row) in aug.iter_mut().enumerate() {
            if r != next && bit(row, col) {
                xor_into(row, &pivot);
            }
        }
    }
    // Check the left half is the identity, then return the right half.
    for (i, row) in aug.iter().enumerate() {
        for col in 0..k {
            if bit(row, col) != (i == col) {
                return None;
            }
        }
    }
    Some(
        aug.iter()
            .map(|row| row[words..total_words].to_vec())
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_from_bitmask(mask: u64) -> Vec<u64> {
        vec![mask]
    }

    #[test]
    fn rref_rank_and_span() {
        let rows = vec![
            vec_from_bitmask(0b1011),
            vec_from_bitmask(0b0010),
            vec_from_bitmask(0b1001),
        ];
        let (reduced, pivots) = rref(rows.clone());
        assert_eq!(reduced.len(), 2);
        assert_eq!(pivots.len(), 2);
        assert!(in_span(&rows, &vec_from_bitmask(0b1001)));
        assert!(!in_span(&rows, &vec_from_bitmask(0b0100)));
    }

    #[test]
    fn nullspace_annihilates_rows() {
        let rows = vec![vec_from_bitmask(0b110), vec_from_bitmask(0b011)];
        let kernel = nullspace(&rows, 3);
        assert_eq!(kernel.len(), 1);
        assert_eq!(kernel[0][0], 0b111);
        for row in &rows {
            let parity = (row[0] & kernel[0][0]).count_ones() % 2;
            assert_eq!(parity, 0);
        }
    }

    #[test]
    fn solve_expresses_vectors() {
        let basis = vec![vec_from_bitmask(0b1100), vec_from_bitmask(0b1010)];
        let v = vec_from_bitmask(0b0110); // = basis[0] ^ basis[1]
        let coeff = solve_in_span(&basis, &v).unwrap();
        assert_eq!(coeff[0], 0b11);
        assert!(solve_in_span(&basis, &vec_from_bitmask(0b0001)).is_none());
    }

    #[test]
    fn inverse_over_gf2() {
        let m = vec![vec_from_bitmask(0b10), vec_from_bitmask(0b11)];
        let inv = inverse(&m, 2).unwrap();
        // Check m * inv = I over GF(2).
        for (i, m_row) in m.iter().enumerate() {
            for j in 0..2 {
                let mut acc = 0u32;
                for (k, inv_row) in inv.iter().enumerate() {
                    acc += ((m_row[0] >> k) & 1) as u32 * ((inv_row[0] >> j) & 1) as u32;
                }
                assert_eq!(acc % 2, (i == j) as u32);
            }
        }
        let singular = vec![vec_from_bitmask(0b10), vec_from_bitmask(0b10)];
        assert!(inverse(&singular, 2).is_none());
    }
}
