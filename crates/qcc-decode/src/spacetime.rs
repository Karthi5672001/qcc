//! Spacetime (repeated-round) decoding for graphlike CSS codes.
//!
//! Detector model: `rounds` noisy syndrome-extraction rounds followed by one
//! perfect final syndrome. The detector slices are
//!
//! ```text
//! d_0 = s_0,  d_r = s_r XOR s_{r-1} (1 <= r < rounds),  d_rounds = s_final XOR s_{rounds-1}
//! ```
//!
//! where `s_r` is the full stabilizer syndrome measured in noisy round `r`
//! (flattened by [`crate::detection_events`]). Each slice has one vertex per
//! check of the detecting type for every time slice `0..=rounds`, plus a
//! spatial boundary:
//!
//! * a data error of the decoded type at round `r` is a **spacelike** edge
//!   between the checks that qubit touches in slice `r` (or check-boundary);
//! * a measurement error on check `j` at round `r` is a **timelike** edge
//!   between `(r, j)` and `(r+1, j)`.
//!
//! [`SpacetimeDecoder`] finds a minimum-weight set of edges with the given
//! detector boundary (exact minimum-weight perfect matching with boundary
//! over the defect set, via dynamic programming for at most
//! [`EXACT_MATCH_LIMIT`] defects; a greedy matching fallback above that). It
//! returns the data correction and the inferred measurement flips. This is a
//! minimum-weight decoder on the detector graph, not a degenerate
//! maximum-likelihood class decoder.

use crate::DecodeError;
use crate::graph::ErrorType;
use qcc_qec::{PauliString, StabilizerCode};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Maximum number of defects for the exact matching DP; above this the
/// decoder falls back to greedy nearest-defect matching.
pub const EXACT_MATCH_LIMIT: usize = 16;

/// Edge traversed by a spacetime matching path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Edge {
    /// Data-qubit error of the decoded type on this qubit.
    Data(u32),
    /// Measurement error on `check` in noisy `round`.
    Meas { round: usize, check: usize },
}

/// Result of spacetime decoding.
#[derive(Clone, Debug, PartialEq)]
pub struct SpacetimeCorrection {
    /// Data-qubit correction (X for [`ErrorType::X`], Z for [`ErrorType::Z`]).
    pub data: PauliString,
    /// Inferred measurement flips, indexed `[round][check]` over the noisy rounds.
    pub measurement_flips: Vec<Vec<bool>>,
    /// Number of detector events that were matched.
    pub detectors: usize,
    /// Weight of the correction in the decoder's edge-cost units.
    pub weight: u64,
}

/// Minimum-weight (with greedy fallback) spacetime decoder for a graphlike
/// CSS code.
#[derive(Clone, Debug)]
pub struct SpacetimeDecoder {
    error_type: ErrorType,
    rounds: usize,
    num_data: usize,
    num_checks: usize,
    syndrome_len: usize,
    /// Full-syndrome index of each relevant check.
    syndrome_index: Vec<usize>,
    /// Vertex `(r, check)` is `r * num_checks + check`; the boundary is the
    /// last vertex `(rounds + 1) * num_checks`.
    boundary: usize,
    adjacency: Vec<Vec<(usize, Edge, u32)>>,
}

fn pure(s: &PauliString, n: usize, x_type: bool) -> bool {
    if x_type {
        (0..n).any(|q| s.x(q)) && (0..n).all(|q| !s.z(q))
    } else {
        (0..n).any(|q| s.z(q)) && (0..n).all(|q| !s.x(q))
    }
}

fn add_edge(adjacency: &mut [Vec<(usize, Edge, u32)>], a: usize, b: usize, edge: Edge, cost: u32) {
    adjacency[a].push((b, edge, cost));
    adjacency[b].push((a, edge, cost));
}

fn apply_edge(edge: Edge, data_toggle: &mut [bool], meas_flips: &mut [Vec<bool>]) {
    match edge {
        Edge::Data(q) => data_toggle[q as usize] ^= true,
        Edge::Meas { round, check } => {
            if let Some(row) = meas_flips.get_mut(round) {
                row[check] ^= true;
            }
        }
    }
}

impl SpacetimeDecoder {
    /// Unit-cost spacetime decoder for `code`, for `rounds` noisy rounds
    /// (detector slices are `0..=rounds`).
    pub fn new(
        code: &StabilizerCode,
        error_type: ErrorType,
        rounds: usize,
    ) -> Result<Self, DecodeError> {
        Self::with_costs(code, error_type, rounds, &vec![1; code.n()], 1)
    }

    /// Spacetime decoder with per-qubit data-error costs and a measurement
    /// error cost (integer units, all positive).
    pub fn with_costs(
        code: &StabilizerCode,
        error_type: ErrorType,
        rounds: usize,
        data_costs: &[u32],
        meas_cost: u32,
    ) -> Result<Self, DecodeError> {
        if rounds == 0 {
            return Err(DecodeError::InvalidCode(
                "spacetime decoding needs at least one noisy round".to_string(),
            ));
        }
        if data_costs.len() != code.n() || data_costs.contains(&0) || meas_cost == 0 {
            return Err(DecodeError::InvalidCode(
                "edge costs must be positive and match the qubit count".to_string(),
            ));
        }
        code.validate()
            .map_err(|e| DecodeError::InvalidCode(e.to_string()))?;
        if !code.is_css() {
            return Err(DecodeError::InvalidCode(
                "spacetime decoding requires a CSS code".to_string(),
            ));
        }
        let n = code.n();
        // X errors are detected by pure-Z checks and Z errors by pure-X checks.
        let want_x_check = matches!(error_type, ErrorType::Z);
        let syndrome_index: Vec<usize> = code
            .stabilizers()
            .iter()
            .enumerate()
            .filter(|(_, s)| pure(s, n, want_x_check))
            .map(|(i, _)| i)
            .collect();
        let num_checks = syndrome_index.len();
        if num_checks == 0 {
            return Err(DecodeError::InvalidCode(
                "code has no checks of the detecting type".to_string(),
            ));
        }
        let slices = rounds + 1;
        let boundary = slices * num_checks;
        let mut adjacency: Vec<Vec<(usize, Edge, u32)>> = vec![Vec::new(); boundary + 1];

        // Spacelike edges: data errors can occur in every slice, including the
        // final perfect readout slice.
        for q in 0..n {
            let mut endpoints: Vec<usize> = Vec::new();
            for (node, &sidx) in syndrome_index.iter().enumerate() {
                let s = &code.stabilizers()[sidx];
                if s.x(q) || s.z(q) {
                    endpoints.push(node);
                }
            }
            let cost = data_costs[q];
            match endpoints.len() {
                0 => {}
                1 => {
                    for r in 0..slices {
                        add_edge(
                            &mut adjacency,
                            r * num_checks + endpoints[0],
                            boundary,
                            Edge::Data(q as u32),
                            cost,
                        );
                    }
                }
                2 => {
                    for r in 0..slices {
                        add_edge(
                            &mut adjacency,
                            r * num_checks + endpoints[0],
                            r * num_checks + endpoints[1],
                            Edge::Data(q as u32),
                            cost,
                        );
                    }
                }
                k => {
                    return Err(DecodeError::InvalidCode(format!(
                        "qubit {q} touches {k} checks of one type; spacetime matching needs a graph"
                    )));
                }
            }
        }

        // Timelike edges: measurement errors between consecutive slices.
        for r in 0..rounds {
            for j in 0..num_checks {
                add_edge(
                    &mut adjacency,
                    r * num_checks + j,
                    (r + 1) * num_checks + j,
                    Edge::Meas { round: r, check: j },
                    meas_cost,
                );
            }
        }

        Ok(Self {
            error_type,
            rounds,
            num_data: n,
            num_checks,
            syndrome_len: code.stabilizers().len(),
            syndrome_index,
            boundary,
            adjacency,
        })
    }

    /// Number of noisy rounds this decoder expects.
    pub fn rounds(&self) -> usize {
        self.rounds
    }

    /// Number of detector slices (`rounds + 1`).
    pub fn detector_slices(&self) -> usize {
        self.rounds + 1
    }

    /// Full single-source Dijkstra: distances and predecessor edges.
    fn dijkstra(&self, source: usize) -> (Vec<u64>, Vec<Option<(usize, Edge)>>) {
        let n = self.boundary + 1;
        let mut dist = vec![u64::MAX; n];
        let mut prev: Vec<Option<(usize, Edge)>> = vec![None; n];
        let mut heap = BinaryHeap::new();
        dist[source] = 0;
        heap.push(Reverse((0u64, source)));
        while let Some(Reverse((d, node))) = heap.pop() {
            if d > dist[node] {
                continue;
            }
            for &(next, edge, cost) in &self.adjacency[node] {
                let nd = d + u64::from(cost);
                if nd < dist[next] {
                    dist[next] = nd;
                    prev[next] = Some((node, edge));
                    heap.push(Reverse((nd, next)));
                }
            }
        }
        (dist, prev)
    }

    fn edges_to(prev: &[Option<(usize, Edge)>], source: usize, target: usize) -> Vec<Edge> {
        let mut edges = Vec::new();
        let mut cur = target;
        while cur != source {
            let (p, edge) = prev[cur].expect("path node has a predecessor");
            edges.push(edge);
            cur = p;
        }
        edges
    }

    /// Decode detector slices `0..=rounds` (each a full stabilizer syndrome of
    /// length `code.stabilizers().len()`; only the detecting-type bits are
    /// read).
    pub fn decode_detectors(
        &self,
        detector_slices: &[Vec<bool>],
    ) -> Result<SpacetimeCorrection, DecodeError> {
        if detector_slices.len() != self.rounds + 1 {
            return Err(DecodeError::InvalidCode(format!(
                "expected {} detector slices, got {}",
                self.rounds + 1,
                detector_slices.len()
            )));
        }
        let mut defect = vec![false; self.boundary];
        for (r, slice) in detector_slices.iter().enumerate() {
            if slice.len() != self.syndrome_len {
                return Err(DecodeError::SyndromeLength {
                    expected: self.syndrome_len,
                    got: slice.len(),
                });
            }
            for (j, &sidx) in self.syndrome_index.iter().enumerate() {
                if slice[sidx] {
                    defect[r * self.num_checks + j] = true;
                }
            }
        }
        let defects: Vec<usize> = (0..self.boundary).filter(|&v| defect[v]).collect();
        let k = defects.len();

        let mut meas_flips = vec![vec![false; self.num_checks]; self.rounds];
        let mut data_toggle = vec![false; self.num_data];
        let mut weight = 0u64;

        if k == 0 {
            // nothing to match
        } else if k <= EXACT_MATCH_LIMIT {
            // Exact minimum-weight matching with boundary over the defect set.
            // dp[mask] = optimal cost to match the defects in `mask`.
            let mut pair = vec![vec![u64::MAX; k]; k];
            let mut bnd = vec![u64::MAX; k];
            let mut prevs: Vec<Vec<Option<(usize, Edge)>>> = Vec::with_capacity(k);
            for (i, &d) in defects.iter().enumerate() {
                let (dist, prev) = self.dijkstra(d);
                bnd[i] = dist[self.boundary];
                for (j, &dj) in defects.iter().enumerate() {
                    pair[i][j] = dist[dj];
                }
                prevs.push(prev);
            }
            let states = 1usize << k;
            let mut dp = vec![u64::MAX; states];
            // usize::MAX = match with boundary, otherwise partner defect index.
            let mut choice = vec![usize::MAX; states];
            dp[0] = 0;
            for mask in 1..states {
                let i = mask.trailing_zeros() as usize;
                let rest = mask & !(1usize << i);
                let mut best = bnd[i].saturating_add(dp[rest]);
                let mut ch = usize::MAX;
                let mut m = rest;
                while m != 0 {
                    let j = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let cand = pair[i][j].saturating_add(dp[rest & !(1usize << j)]);
                    if cand < best {
                        best = cand;
                        ch = j;
                    }
                }
                dp[mask] = best;
                choice[mask] = ch;
            }
            let mut mask = states - 1;
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                let rest = mask & !(1usize << i);
                let ch = choice[mask];
                let target = if ch == usize::MAX {
                    self.boundary
                } else {
                    defects[ch]
                };
                let edges = Self::edges_to(&prevs[i], defects[i], target);
                for edge in edges {
                    apply_edge(edge, &mut data_toggle, &mut meas_flips);
                }
                mask = if ch == usize::MAX {
                    rest
                } else {
                    rest & !(1usize << ch)
                };
            }
            weight = dp[states - 1];
        } else {
            // Greedy nearest-defect fallback for very large defect sets.
            let mut matched = vec![false; k];
            for i in 0..k {
                if matched[i] {
                    continue;
                }
                let (dist, prev) = self.dijkstra(defects[i]);
                let mut best = dist[self.boundary];
                let mut target = self.boundary;
                let mut partner = None;
                for j in 0..k {
                    if j != i && !matched[j] && dist[defects[j]] < best {
                        best = dist[defects[j]];
                        target = defects[j];
                        partner = Some(j);
                    }
                }
                let edges = Self::edges_to(&prev, defects[i], target);
                for edge in edges {
                    apply_edge(edge, &mut data_toggle, &mut meas_flips);
                }
                matched[i] = true;
                if let Some(j) = partner {
                    matched[j] = true;
                }
                weight = weight.saturating_add(best);
            }
        }

        let mut data = PauliString::identity(self.num_data);
        let label = match self.error_type {
            ErrorType::X => 'X',
            ErrorType::Z => 'Z',
        };
        for (q, &on) in data_toggle.iter().enumerate() {
            if on {
                data.set_label(q, label)
                    .map_err(|e| DecodeError::InvalidCode(e.to_string()))?;
            }
        }
        Ok(SpacetimeCorrection {
            data,
            measurement_flips: meas_flips,
            detectors: k,
            weight,
        })
    }
}
