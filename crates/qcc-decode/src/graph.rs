//! Graph-based decoding for CSS codes.
//!
//! For one error type (X errors are detected by Z stabilizers and vice versa),
//! the decoder graph has one node per stabilizer of the detecting type, one
//! boundary node, and one edge per data qubit connecting the checks that
//! contain it (or the boundary when it is contained in exactly one check).
//!
//! [`GreedyMatchingDecoder`] repeatedly matches the lowest-index unmatched
//! defect with its nearest unmatched defect or with the boundary (Dijkstra
//! shortest path), toggling the qubits along each path into the correction.
//! The correction therefore has exactly the requested syndrome by
//! construction. It is not a maximum-likelihood decoder, but it is exact for
//! single faults and a useful sparse reference for qLDPC codes.
//!
//! Codes in which a data qubit touches more than two checks of one type
//! (for example the Steane code) are rejected: matching needs a graph, not a
//! hypergraph.

use crate::{DecodeError, Decoder, syndrome_of};
use qcc_qec::{PauliString, StabilizerCode};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Maximum number of defects for which `DecoderGraph::dual_lower_bound`
/// computes the exact minimum-weight correction cost by T-join DP. Above
/// this the cheap nearest-defect matching dual is used instead.
pub const EXACT_DUAL_DEFECT_LIMIT: usize = 16;

/// Which error type a graph decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorType {
    /// X errors, detected by Z-type stabilizers; the correction is X-type.
    X,
    /// Z errors, detected by X-type stabilizers; the correction is Z-type.
    Z,
}

fn pure(s: &PauliString, n: usize, x: bool) -> bool {
    if x {
        (0..n).any(|q| s.x(q)) && !(0..n).any(|q| s.z(q))
    } else {
        (0..n).any(|q| s.z(q)) && !(0..n).any(|q| s.x(q))
    }
}

/// Decoder graph for one error type of a CSS code.
#[derive(Clone, Debug)]
pub struct DecoderGraph {
    error_type: ErrorType,
    num_data: usize,
    num_checks: usize,
    /// Full-syndrome index of check node `i`.
    syndrome_index: Vec<usize>,
    /// Adjacency: node -> (neighbour, data qubit). The boundary node is
    /// `num_checks`.
    adjacency: Vec<Vec<(u32, u32)>>,
    /// Integer cost of each data qubit edge (1 for unweighted graphs).
    costs: Vec<u32>,
}

impl DecoderGraph {
    /// Build the graph for `error_type` with unit edge costs.
    pub fn from_css(code: &StabilizerCode, error_type: ErrorType) -> Result<Self, DecodeError> {
        Self::from_css_weighted(code, error_type, &vec![1; code.n()])
    }

    /// Build the graph for `error_type`, where `costs[q]` is the integer cost
    /// of a fault on data qubit `q` (for example a rescaled
    /// `-ln(p_q)`). Costs must be positive.
    pub fn from_css_weighted(
        code: &StabilizerCode,
        error_type: ErrorType,
        costs: &[u32],
    ) -> Result<Self, DecodeError> {
        if costs.len() != code.n() || costs.contains(&0) {
            return Err(DecodeError::InvalidCode(
                "edge costs must be positive and match the qubit count".to_string(),
            ));
        }
        if !code.is_css() {
            return Err(DecodeError::InvalidCode(
                "graph decoding requires a CSS code".to_string(),
            ));
        }
        let n = code.n();
        let mut syndrome_index = Vec::new();
        for (i, s) in code.stabilizers().iter().enumerate() {
            let relevant = match error_type {
                ErrorType::X => pure(s, n, false),
                ErrorType::Z => pure(s, n, true),
            };
            if relevant {
                syndrome_index.push(i);
            }
        }
        let num_checks = syndrome_index.len();
        let boundary = num_checks as u32;
        let mut adjacency: Vec<Vec<(u32, u32)>> = vec![Vec::new(); num_checks + 1];
        for qubit in 0..n {
            let mut endpoints: Vec<u32> = Vec::new();
            for (node, &sidx) in syndrome_index.iter().enumerate() {
                if code.stabilizers()[sidx].x(qubit) || code.stabilizers()[sidx].z(qubit) {
                    endpoints.push(node as u32);
                }
            }
            match endpoints.len() {
                0 => {}
                1 => {
                    adjacency[endpoints[0] as usize].push((boundary, qubit as u32));
                    adjacency[boundary as usize].push((endpoints[0], qubit as u32));
                }
                2 => {
                    let (a, b) = (endpoints[0] as usize, endpoints[1] as usize);
                    adjacency[a].push((b as u32, qubit as u32));
                    adjacency[b].push((a as u32, qubit as u32));
                }
                _ => {
                    return Err(DecodeError::InvalidCode(format!(
                        "qubit {qubit} touches {} checks of one type; matching needs a graph",
                        endpoints.len()
                    )));
                }
            }
        }
        Ok(Self {
            error_type,
            num_data: n,
            num_checks,
            syndrome_index,
            adjacency,
            costs: costs.to_vec(),
        })
    }

    /// The error type this graph decodes.
    pub fn error_type(&self) -> ErrorType {
        self.error_type
    }

    /// Number of check nodes (excluding the boundary).
    pub fn num_checks(&self) -> usize {
        self.num_checks
    }

    /// Number of edges (data qubits that touch at least one check).
    pub fn num_edges(&self) -> usize {
        self.adjacency.iter().map(Vec::len).sum::<usize>() / 2
    }

    /// Shortest path (as data qubits) from `start` to the nearest unmatched
    /// defect or to the boundary. Returns `(target, qubits)`; `target` is
    /// `None` for a boundary match.
    fn shortest_path(
        &self,
        start: usize,
        is_target: &dyn Fn(usize) -> bool,
    ) -> Option<(Option<usize>, Vec<u32>)> {
        let num_nodes = self.num_checks + 1;
        let boundary = self.num_checks;
        let mut dist = vec![u64::MAX; num_nodes];
        let mut prev: Vec<Option<(usize, u32)>> = vec![None; num_nodes];
        let mut heap = BinaryHeap::new();
        dist[start] = 0;
        heap.push(Reverse((0u64, start)));
        while let Some(Reverse((d, node))) = heap.pop() {
            if d > dist[node] {
                continue;
            }
            if node != start && is_target(node) {
                // Reconstruct.
                let mut qubits = Vec::new();
                let mut cur = node;
                while cur != start {
                    let (p, q) = prev[cur].expect("path node has a predecessor");
                    qubits.push(q);
                    cur = p;
                }
                qubits.reverse();
                return Some((if node == boundary { None } else { Some(node) }, qubits));
            }
            for &(next, qubit) in &self.adjacency[node] {
                let nd = d + self.costs[qubit as usize] as u64;
                if nd < dist[next as usize] {
                    dist[next as usize] = nd;
                    prev[next as usize] = Some((node, qubit));
                    heap.push(Reverse((nd, next as usize)));
                }
            }
        }
        None
    }

    /// Decode one error type from a full stabilizer syndrome.
    fn decode_type(&self, syndrome: &[bool]) -> Result<PauliString, DecodeError> {
        let boundary = self.num_checks;
        let mut defect = vec![false; self.num_checks];
        for (node, &sidx) in self.syndrome_index.iter().enumerate() {
            defect[node] = *syndrome.get(sidx).unwrap_or(&false);
        }
        let mut matched = vec![false; self.num_checks];
        let mut toggled = vec![false; self.num_data];
        for start in 0..self.num_checks {
            if !defect[start] || matched[start] {
                continue;
            }
            let is_target = |node: usize| -> bool {
                if node == boundary {
                    true
                } else {
                    defect[node] && !matched[node]
                }
            };
            let (target, qubits) = self.shortest_path(start, &is_target).ok_or_else(|| {
                DecodeError::InvalidCode(
                    "defect is not connected to another defect or the boundary".to_string(),
                )
            })?;
            for q in qubits {
                toggled[q as usize] ^= true;
            }
            matched[start] = true;
            if let Some(t) = target {
                matched[t] = true;
            }
        }
        let mut correction = PauliString::identity(self.num_data);
        for (q, &on) in toggled.iter().enumerate() {
            if on {
                correction
                    .set_label(
                        q,
                        match self.error_type {
                            ErrorType::X => 'X',
                            ErrorType::Z => 'Z',
                        },
                    )
                    .expect("qubit index is valid");
            }
        }
        Ok(correction)
    }

    /// Single-source shortest-path distances in cost units to every node
    /// (including the boundary at index `num_checks`).
    fn distances_from(&self, start: usize) -> Vec<u64> {
        let num_nodes = self.num_checks + 1;
        let mut dist = vec![u64::MAX; num_nodes];
        let mut heap = BinaryHeap::new();
        dist[start] = 0;
        heap.push(Reverse((0u64, start)));
        while let Some(Reverse((d, node))) = heap.pop() {
            if d > dist[node] {
                continue;
            }
            for &(next, qubit) in &self.adjacency[node] {
                let nd = d + u64::from(self.costs[qubit as usize]);
                if nd < dist[next as usize] {
                    dist[next as usize] = nd;
                    heap.push(Reverse((nd, next as usize)));
                }
            }
        }
        dist
    }

    /// Exact minimum-weight T-join cost for `defects` by subset DP over the
    /// shortest-path metric (each defect pairs with another defect or with
    /// the boundary). This is the exact minimum weight of any correction
    /// consistent with the defect set, hence the tightest valid lower bound.
    fn exact_min_weight(&self, defects: &[usize]) -> Result<u64, DecodeError> {
        let k = defects.len();
        let boundary = self.num_checks;
        let mut pair = vec![vec![u64::MAX; k]; k];
        let mut bnd = vec![u64::MAX; k];
        for (i, &source) in defects.iter().enumerate() {
            let dist = self.distances_from(source);
            bnd[i] = dist[boundary];
            for (j, &target) in defects.iter().enumerate() {
                pair[i][j] = dist[target];
            }
        }
        let states = 1usize << k;
        let mut dp = vec![u64::MAX; states];
        dp[0] = 0;
        for mask in 1..states {
            let i = mask.trailing_zeros() as usize;
            let rest = mask & !(1usize << i);
            let mut best = u64::MAX;
            if bnd[i] != u64::MAX && dp[rest] != u64::MAX {
                best = bnd[i].saturating_add(dp[rest]);
            }
            let mut m = rest;
            while m != 0 {
                let j = m.trailing_zeros() as usize;
                m &= m - 1;
                let rest2 = rest & !(1usize << j);
                if pair[i][j] != u64::MAX && dp[rest2] != u64::MAX {
                    best = best.min(pair[i][j].saturating_add(dp[rest2]));
                }
            }
            dp[mask] = best;
        }
        let best = dp[states - 1];
        if best == u64::MAX {
            return Err(DecodeError::InvalidCode(
                "a defect is not connected to the boundary or another defect".to_string(),
            ));
        }
        Ok(best)
    }

    /// Feasible nearest-defect dual for large defect sets: each defect `t`
    /// gets `y_t = min(0.5 * nearest_other_defect_distance,
    /// boundary_distance)`. Always a lower bound, cheap, and loose for more
    /// than two defects.
    fn nearest_defect_dual(&self, defects: &[usize]) -> Result<f64, DecodeError> {
        let boundary = self.num_checks;
        let path_cost = |qubits: &[u32]| -> f64 {
            qubits
                .iter()
                .map(|&q| f64::from(self.costs[q as usize]))
                .sum()
        };
        let mut lower = 0.0f64;
        for &t in defects {
            // A code with no boundary edges (e.g. a torus) leaves the
            // boundary unreachable: it imposes no dual constraint (infinite
            // boundary distance).
            let boundary_dist = self
                .shortest_path(t, &|node| node == boundary)
                .map(|(_, path)| path_cost(&path))
                .unwrap_or(f64::INFINITY);
            let nearest_other = if defects.len() > 1 {
                self.shortest_path(t, &|node| {
                    node != boundary && node != t && defects.contains(&node)
                })
                .map(|(_, path)| path_cost(&path))
                .unwrap_or(f64::INFINITY)
            } else {
                f64::INFINITY
            };
            let y = (0.5 * nearest_other).min(boundary_dist);
            if y.is_infinite() {
                return Err(DecodeError::InvalidCode(
                    "a defect is not connected to the boundary or another defect".to_string(),
                ));
            }
            lower += y;
        }
        Ok(lower)
    }

    /// A valid lower bound on the minimum correction weight for `syndrome`,
    /// in this graph's edge-cost units.
    ///
    /// The defect set is treated as the terminals of a minimum-weight
    /// perfect matching in the shortest-path metric, where any defect may
    /// instead match the boundary. For at most [`EXACT_DUAL_DEFECT_LIMIT`]
    /// defects the bound is the exact minimum-weight T-join cost, computed
    /// by subset DP over the defect set: it equals the minimum weight of any
    /// correction consistent with the syndrome (the tightest possible lower
    /// bound). Above that limit the feasible nearest-defect matching dual is
    /// used: `y_t = min(0.5 * nearest_other_defect_distance,
    /// boundary_distance)`, so `sum_t y_t` is a lower bound on the minimum
    /// correction cost (0 for a zero syndrome). Both are never larger than
    /// the true minimum.
    pub fn dual_lower_bound(&self, syndrome: &[bool]) -> Result<f64, DecodeError> {
        let mut defects: Vec<usize> = Vec::new();
        for (node, &sidx) in self.syndrome_index.iter().enumerate() {
            if *syndrome.get(sidx).unwrap_or(&false) {
                defects.push(node);
            }
        }
        if defects.is_empty() {
            return Ok(0.0);
        }
        if defects.len() <= EXACT_DUAL_DEFECT_LIMIT {
            return Ok(self.exact_min_weight(&defects)? as f64);
        }
        self.nearest_defect_dual(&defects)
    }
}

/// Greedy nearest-neighbour matching decoder over a CSS code's syndrome graph.
#[derive(Clone, Debug)]
pub struct GreedyMatchingDecoder {
    code: StabilizerCode,
    x_graph: DecoderGraph,
    z_graph: DecoderGraph,
}

impl GreedyMatchingDecoder {
    /// Build a decoder for `code` (must be CSS and graph-like for both types).
    pub fn new(code: &StabilizerCode) -> Result<Self, DecodeError> {
        code.validate()
            .map_err(|e| DecodeError::InvalidCode(e.to_string()))?;
        let x_graph = DecoderGraph::from_css(code, ErrorType::X)?;
        let z_graph = DecoderGraph::from_css(code, ErrorType::Z)?;
        Ok(Self {
            code: code.clone(),
            x_graph,
            z_graph,
        })
    }

    /// The X-error graph.
    pub fn x_graph(&self) -> &DecoderGraph {
        &self.x_graph
    }

    /// The Z-error graph.
    pub fn z_graph(&self) -> &DecoderGraph {
        &self.z_graph
    }
}

impl Decoder for GreedyMatchingDecoder {
    fn syndrome_len(&self) -> usize {
        self.code.stabilizers().len()
    }

    fn decode(&self, syndrome: &[bool]) -> Result<PauliString, DecodeError> {
        if syndrome.len() != self.syndrome_len() {
            return Err(DecodeError::SyndromeLength {
                expected: self.syndrome_len(),
                got: syndrome.len(),
            });
        }
        let cx = self.x_graph.decode_type(syndrome)?;
        let cz = self.z_graph.decode_type(syndrome)?;
        cx.mul(&cz)
            .map_err(|e| DecodeError::InvalidCode(e.to_string()))
    }
}

/// Convenience: syndrome of a Pauli error restricted to the checks of one type.
pub fn syndrome_for(
    code: &StabilizerCode,
    error: &PauliString,
    error_type: ErrorType,
) -> Vec<bool> {
    let full = syndrome_of(code, error);
    let n = code.n();
    code.stabilizers()
        .iter()
        .zip(full)
        .map(|(s, bit)| {
            let relevant = match error_type {
                ErrorType::X => pure(s, n, false),
                ErrorType::Z => pure(s, n, true),
            };
            relevant && bit
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcc_qec::StabilizerCode;

    #[test]
    fn repetition_code_graph_decodes_single_errors() {
        let code = StabilizerCode::repetition(3).unwrap();
        let decoder = GreedyMatchingDecoder::new(&code).unwrap();
        assert_eq!(decoder.syndrome_len(), 2);
        assert_eq!(decoder.x_graph().num_checks(), 2);
        assert_eq!(decoder.x_graph().num_edges(), 3);
        // X on qubit 1 flips both Z checks.
        let mut err = PauliString::identity(3);
        err.set_label(1, 'X').unwrap();
        let syn = syndrome_of(&code, &err);
        let corr = decoder.decode(&syn).unwrap();
        assert_eq!(syndrome_of(&code, &corr), syn);
        let residual = corr.mul(&err).unwrap();
        assert!(code.in_stabilizer_group(&residual));
        // X on qubit 0 flips only the first check; the graph routes it to the
        // boundary.
        let mut err = PauliString::identity(3);
        err.set_label(0, 'X').unwrap();
        let syn = syndrome_of(&code, &err);
        let corr = decoder.decode(&syn).unwrap();
        assert_eq!(syndrome_of(&code, &corr), syn);
        assert!(code.in_stabilizer_group(&corr.mul(&err).unwrap()));
    }

    #[test]
    fn all_single_errors_are_corrected_on_toric_code() {
        let cycle3 = vec![vec![0usize, 1], vec![1, 2], vec![2, 0]];
        let code = StabilizerCode::hypergraph_product("toric", &cycle3, 3, &cycle3, 3).unwrap();
        let decoder = GreedyMatchingDecoder::new(&code).unwrap();
        for q in 0..code.n() {
            for label in ['X', 'Z'] {
                let mut err = PauliString::identity(code.n());
                err.set_label(q, label).unwrap();
                let syn = syndrome_of(&code, &err);
                let corr = decoder.decode(&syn).unwrap();
                assert_eq!(syndrome_of(&code, &corr), syn, "q{q} {label}");
                let residual = corr.mul(&err).unwrap();
                assert!(
                    code.in_stabilizer_group(&residual),
                    "q{q} {label}: not corrected"
                );
            }
        }
    }

    #[test]
    fn rejects_hyperedges_and_non_css_codes() {
        let steane = StabilizerCode::steane().unwrap();
        assert!(matches!(
            GreedyMatchingDecoder::new(&steane),
            Err(DecodeError::InvalidCode(_))
        ));
        let five = StabilizerCode::new(
            "five",
            5,
            1,
            ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
                .iter()
                .map(|s| PauliString::parse(s).unwrap())
                .collect(),
            vec![PauliString::parse("XXXXX").unwrap()],
            vec![PauliString::parse("ZZZZZ").unwrap()],
        )
        .unwrap();
        assert!(matches!(
            GreedyMatchingDecoder::new(&five),
            Err(DecodeError::InvalidCode(_))
        ));
    }

    #[test]
    fn weighted_costs_change_the_chosen_path() {
        let code = StabilizerCode::repetition(3).unwrap();
        // X on qubit 0: defect at check 0. Unit costs take the direct boundary
        // edge (qubit 0). Making qubit 0 expensive routes through checks 1 and
        // 2 instead, which still has the same syndrome.
        let uniform = GreedyMatchingDecoder::new(&code).unwrap();
        let mut err = PauliString::identity(3);
        err.set_label(0, 'X').unwrap();
        let syn = syndrome_of(&code, &err);
        let plain = uniform.decode(&syn).unwrap();
        assert_eq!(plain.label(0), 'X');

        let weighted = DecoderGraph::from_css_weighted(&code, ErrorType::X, &[10, 1, 1]).unwrap();
        let corr = weighted.decode_type(&syn).unwrap();
        assert_eq!(syndrome_of(&code, &corr), syn);
        assert_eq!(corr.label(0), 'I');
        assert_eq!(corr.label(1), 'X');
        assert_eq!(corr.label(2), 'X');
        assert!(matches!(
            DecoderGraph::from_css_weighted(&code, ErrorType::X, &[0, 1, 1]),
            Err(DecodeError::InvalidCode(_))
        ));
        assert!(matches!(
            DecoderGraph::from_css_weighted(&code, ErrorType::X, &[1, 1]),
            Err(DecodeError::InvalidCode(_))
        ));
    }

    #[test]
    fn syndrome_length_is_checked() {
        let code = StabilizerCode::repetition(3).unwrap();
        let decoder = GreedyMatchingDecoder::new(&code).unwrap();
        assert!(matches!(
            decoder.decode(&[true]),
            Err(DecodeError::SyndromeLength { .. })
        ));
        let err = PauliString::parse("ZII").unwrap();
        assert_eq!(syndrome_for(&code, &err, ErrorType::Z), vec![false; 2]);
    }
}
