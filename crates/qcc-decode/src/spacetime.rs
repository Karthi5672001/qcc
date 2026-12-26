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
//! [`SpacetimeDecoder::decode_detectors`] finds a minimum-weight set of edges
//! with the given detector boundary (exact DP for at most
//! [`EXACT_MATCH_LIMIT`] defects; greedy fallback above that). It returns the
//! data correction (per slice and total), the inferred measurement flips and
//! the weight.
//!
//! [`SpacetimeDecoder::decode_classified`] additionally tracks, for every
//! logical class, the minimum weight and the number of minimum-weight
//! matchings in that class (exact DP for at most
//! [`EXACT_CLASS_MATCH_LIMIT`] defects and at most
//! [`MAX_CLASS_LOGICAL_QUBITS`] logical qubits). Shortest paths between
//! defects are computed per class, so degenerate paths around non-contractible
//! loops are all represented. The chosen class minimizes weight, breaks ties
//! by matching multiplicity, and finally by class id. This is a **degenerate
//! minimum-weight class decoder**, not an exact partition-function
//! maximum-likelihood decoder: probabilities are approximated by the weight of
//! the lightest matching in each class times the number of such matchings.

use crate::DecodeError;
use crate::graph::ErrorType;
use qcc_qec::{PauliString, StabilizerCode};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Maximum number of defects for the exact matching DP; above this the
/// non-class-aware decoder falls back to greedy nearest-defect matching.
pub const EXACT_MATCH_LIMIT: usize = 16;

/// Maximum number of defects for class-aware DP (`2^k` defect masks times
/// `2^logical` classes).
pub const EXACT_CLASS_MATCH_LIMIT: usize = 12;

/// Maximum number of logical qubits for class-aware DP (`2^k` classes).
pub const MAX_CLASS_LOGICAL_QUBITS: usize = 6;

/// Edge traversed by a spacetime matching path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Edge {
    /// Data-qubit error of the decoded type on `qubit` in detector `slice`.
    Data { qubit: u32, slice: usize },
    /// Measurement error on `check` in noisy `round`.
    Meas { round: usize, check: usize },
}

/// Result of spacetime decoding.
#[derive(Clone, Debug, PartialEq)]
pub struct SpacetimeCorrection {
    /// Total data-qubit correction (parity over slices; X for
    /// [`ErrorType::X`], Z for [`ErrorType::Z`]).
    pub data: PauliString,
    /// Per-slice data-error pattern, indexed `[slice][qubit]`, over slices
    /// `0..=rounds`.
    pub data_by_slice: Vec<Vec<bool>>,
    /// Inferred measurement flips, indexed `[round][check]` over the noisy rounds.
    pub measurement_flips: Vec<Vec<bool>>,
    /// Number of detector events that were matched.
    pub detectors: usize,
    /// Weight of the correction in the decoder's edge-cost units.
    pub weight: u64,
}

/// One logical class found by class-aware spacetime decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassWeight {
    /// Compact logical-class id (bit `j` = anticommutation with the `j`-th
    /// logical operator of the detecting type).
    pub class: u32,
    /// Minimum weight of a matching in this class.
    pub weight: u64,
    /// Number of minimum-weight matchings in this class.
    pub count: u64,
}

/// Result of class-aware spacetime decoding.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassifiedSpacetimeCorrection {
    /// Correction for the chosen (best) class.
    pub correction: SpacetimeCorrection,
    /// Class chosen by (weight ascending, count descending, class id).
    pub best_class: u32,
    /// Runner-up class, if any other class is reachable.
    pub second_class: Option<u32>,
    /// Weight of the chosen class.
    pub best_weight: u64,
    /// Weight of the runner-up class.
    pub second_weight: Option<u64>,
    /// Minimum-weight matching multiplicity of the chosen class.
    pub best_count: u64,
    /// Minimum-weight matching multiplicity of the runner-up class.
    pub second_count: Option<u64>,
    /// Per-class summaries sorted by class id.
    pub classes: Vec<ClassWeight>,
}

impl ClassifiedSpacetimeCorrection {
    /// True when the runner-up class has the same minimum weight as the chosen
    /// class, so the choice was decided by matching multiplicity or class id
    /// rather than by a strict weight margin.
    pub fn is_weight_tied(&self) -> bool {
        self.second_weight == Some(self.best_weight)
    }
}

/// Minimum-weight (with greedy fallback) spacetime decoder for a graphlike
/// CSS code, with optional class-aware decoding.
#[derive(Clone, Debug)]
pub struct SpacetimeDecoder {
    error_type: ErrorType,
    rounds: usize,
    num_data: usize,
    num_checks: usize,
    logical_qubits: usize,
    syndrome_len: usize,
    /// Full-syndrome index of each relevant check.
    syndrome_index: Vec<usize>,
    /// Relevant check nodes touched by each data qubit.
    qubit_checks: Vec<Vec<usize>>,
    /// Logical class of a single data error on each qubit.
    data_class: Vec<u32>,
    /// Vertex `(r, check)` is `r * num_checks + check`; the boundary is the
    /// last vertex `(rounds + 1) * num_checks`.
    boundary: usize,
    adjacency: Vec<Vec<(usize, Edge, u32)>>,
}

/// Minimum-cost paths from one defect to every class of every vertex.
#[derive(Clone, Debug)]
struct SourcePaths {
    source: usize,
    dist: Vec<u64>,
    prev: Vec<Option<(usize, Edge)>>,
    /// Minimum-cost segments to the boundary, one per reachable class.
    boundary: Vec<Segment>,
    /// `pair[j]` holds the minimum-cost segments to defect `j`, one per
    /// reachable class.
    pair: Vec<Vec<Segment>>,
}

/// A minimum-cost path between two terminals within one logical class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Segment {
    class: u32,
    cost: u64,
    count: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Choice {
    Boundary { seg_class: u32 },
    Pair { j: usize, seg_class: u32 },
}

#[derive(Clone, Copy, Debug)]
struct ClassState {
    class: u32,
    cost: u64,
    count: u64,
    choice: Choice,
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

fn apply_edge(edge: Edge, data_by_slice: &mut [Vec<bool>], meas_flips: &mut [Vec<bool>]) {
    match edge {
        Edge::Data { qubit, slice } => data_by_slice[slice][qubit as usize] ^= true,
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

        // Relevant check nodes touched by each data qubit.
        let mut qubit_checks: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (q, checks) in qubit_checks.iter_mut().enumerate() {
            for (node, &sidx) in syndrome_index.iter().enumerate() {
                let s = &code.stabilizers()[sidx];
                if s.x(q) || s.z(q) {
                    checks.push(node);
                }
            }
        }

        let logical_qubits = code.k();
        let mut data_class = vec![0u32; n];
        if logical_qubits <= 31 {
            for (q, data_bits) in data_class.iter_mut().enumerate() {
                let mut class = 0u32;
                match error_type {
                    // An X error on q anticommutes with logical Z_j iff Z_j
                    // acts on q.
                    ErrorType::X => {
                        for (j, lz) in code.logical_z().iter().enumerate() {
                            if lz.z(q) {
                                class |= 1u32 << j;
                            }
                        }
                    }
                    // A Z error on q anticommutes with logical X_j iff X_j
                    // acts on q.
                    ErrorType::Z => {
                        for (j, lx) in code.logical_x().iter().enumerate() {
                            if lx.x(q) {
                                class |= 1u32 << j;
                            }
                        }
                    }
                }
                *data_bits = class;
            }
        }

        let slices = rounds + 1;
        let boundary = slices * num_checks;
        let mut adjacency: Vec<Vec<(usize, Edge, u32)>> = vec![Vec::new(); boundary + 1];

        // Spacelike edges: data errors can occur in every slice, including the
        // final perfect readout slice.
        for (q, &cost) in data_costs.iter().enumerate() {
            let endpoints = &qubit_checks[q];
            match endpoints.len() {
                0 => {}
                1 => {
                    for r in 0..slices {
                        add_edge(
                            &mut adjacency,
                            r * num_checks + endpoints[0],
                            boundary,
                            Edge::Data {
                                qubit: q as u32,
                                slice: r,
                            },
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
                            Edge::Data {
                                qubit: q as u32,
                                slice: r,
                            },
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
            logical_qubits,
            syndrome_len: code.stabilizers().len(),
            syndrome_index,
            qubit_checks,
            data_class,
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

    /// Number of logical qubits of the decoded code.
    pub fn logical_qubits(&self) -> usize {
        self.logical_qubits
    }

    fn edge_class(&self, edge: Edge) -> u32 {
        match edge {
            Edge::Data { qubit, .. } => self.data_class[qubit as usize],
            Edge::Meas { .. } => 0,
        }
    }

    /// Single-source Dijkstra over plain vertices: distances and predecessor
    /// edges.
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

    /// Single-source Dijkstra over `(vertex, path_class)` states. Returns, for
    /// every target defect and for the boundary, the minimum cost and number
    /// of minimum-cost paths in each logical class, plus the predecessor
    /// table for reconstructing a chosen segment.
    fn segment_dijkstra(
        &self,
        source: usize,
        defects: &[usize],
        num_classes: usize,
    ) -> SourcePaths {
        let vertices = self.boundary + 1;
        let states_count = vertices * num_classes;
        let mut dist = vec![u64::MAX; states_count];
        let mut count = vec![0u64; states_count];
        let mut prev: Vec<Option<(usize, Edge)>> = vec![None; states_count];
        let start = source * num_classes;
        dist[start] = 0;
        count[start] = 1;
        let mut heap = BinaryHeap::new();
        heap.push(Reverse((0u64, start)));

        while let Some(Reverse((d, state))) = heap.pop() {
            if d > dist[state] {
                continue;
            }
            let node = state / num_classes;
            let class = state % num_classes;
            for &(next_node, edge, cost) in &self.adjacency[node] {
                let next_class = class ^ self.edge_class(edge) as usize;
                let next_state = next_node * num_classes + next_class;
                let nd = d + u64::from(cost);
                if nd < dist[next_state] {
                    dist[next_state] = nd;
                    count[next_state] = count[state];
                    prev[next_state] = Some((state, edge));
                    heap.push(Reverse((nd, next_state)));
                } else if nd == dist[next_state] {
                    count[next_state] = count[next_state].saturating_add(count[state]);
                }
            }
        }

        let segments_for = |target: usize, dist: &[u64], count: &[u64]| -> Vec<Segment> {
            let mut out = Vec::new();
            for class in 0..num_classes {
                let state = target * num_classes + class;
                if dist[state] != u64::MAX {
                    out.push(Segment {
                        class: class as u32,
                        cost: dist[state],
                        count: count[state],
                    });
                }
            }
            out
        };

        let boundary = segments_for(self.boundary, &dist, &count);
        let pair: Vec<Vec<Segment>> = defects
            .iter()
            .map(|&target| {
                if target == source {
                    // The source itself is never paired with itself; cycles
                    // back to the source are not segments.
                    Vec::new()
                } else {
                    segments_for(target, &dist, &count)
                }
            })
            .collect();
        SourcePaths {
            source,
            dist,
            prev,
            boundary,
            pair,
        }
    }

    fn reconstruct_segment(
        &self,
        paths: &SourcePaths,
        target: usize,
        class: u32,
        num_classes: usize,
    ) -> Vec<Edge> {
        let start = paths.source * num_classes;
        let mut state = target * num_classes + class as usize;
        debug_assert!(paths.dist[state] != u64::MAX);
        let mut edges = Vec::new();
        while state != start {
            let (p, edge) = paths.prev[state].expect("segment state has a predecessor");
            edges.push(edge);
            state = p;
        }
        edges
    }

    /// Validate detector slices and return the defect vertex list.
    fn defect_list(&self, detector_slices: &[Vec<bool>]) -> Result<Vec<usize>, DecodeError> {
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
        Ok((0..self.boundary).filter(|&v| defect[v]).collect())
    }

    fn build_correction(
        &self,
        data_by_slice: Vec<Vec<bool>>,
        meas_flips: Vec<Vec<bool>>,
        detectors: usize,
        weight: u64,
    ) -> Result<SpacetimeCorrection, DecodeError> {
        let mut data = PauliString::identity(self.num_data);
        let label = match self.error_type {
            ErrorType::X => 'X',
            ErrorType::Z => 'Z',
        };
        for q in 0..self.num_data {
            let parity = data_by_slice.iter().fold(false, |acc, row| acc ^ row[q]);
            if parity {
                data.set_label(q, label)
                    .map_err(|e| DecodeError::InvalidCode(e.to_string()))?;
            }
        }
        Ok(SpacetimeCorrection {
            data,
            data_by_slice,
            measurement_flips: meas_flips,
            detectors,
            weight,
        })
    }

    /// Whether `correction` reproduces the detector slices: data errors in
    /// slice `r` toggle the checks they touch in slice `r`, and measurement
    /// flips toggle the same check in slices `r` and `r+1`.
    pub fn residuals_match(
        &self,
        correction: &SpacetimeCorrection,
        detector_slices: &[Vec<bool>],
    ) -> bool {
        if detector_slices.len() != self.rounds + 1
            || correction.data_by_slice.len() != self.rounds + 1
            || correction.measurement_flips.len() != self.rounds
        {
            return false;
        }
        let mut induced = vec![vec![false; self.num_checks]; self.rounds + 1];
        for (r, row) in correction.data_by_slice.iter().enumerate() {
            if row.len() != self.num_data {
                return false;
            }
            for (q, &on) in row.iter().enumerate() {
                if on {
                    for &node in &self.qubit_checks[q] {
                        induced[r][node] ^= true;
                    }
                }
            }
        }
        for (r, row) in correction.measurement_flips.iter().enumerate() {
            if row.len() != self.num_checks {
                return false;
            }
            for (j, &on) in row.iter().enumerate() {
                if on {
                    induced[r][j] ^= true;
                    induced[r + 1][j] ^= true;
                }
            }
        }
        for (r, slice) in detector_slices.iter().enumerate() {
            if slice.len() != self.syndrome_len {
                return false;
            }
            for (j, &sidx) in self.syndrome_index.iter().enumerate() {
                if slice[sidx] != induced[r][j] {
                    return false;
                }
            }
        }
        true
    }

    /// Decode detector slices `0..=rounds` (each a full stabilizer syndrome of
    /// length `code.stabilizers().len()`; only the detecting-type bits are
    /// read). Returns a minimum-weight correction.
    pub fn decode_detectors(
        &self,
        detector_slices: &[Vec<bool>],
    ) -> Result<SpacetimeCorrection, DecodeError> {
        let defects = self.defect_list(detector_slices)?;
        let k = defects.len();
        let mut meas_flips = vec![vec![false; self.num_checks]; self.rounds];
        let mut data_by_slice = vec![vec![false; self.num_data]; self.rounds + 1];
        let mut weight = 0u64;

        if k == 0 {
            // nothing to match
        } else if k <= EXACT_MATCH_LIMIT {
            let mut pair = vec![vec![u64::MAX; k]; k];
            let mut bnd = vec![u64::MAX; k];
            let mut paths = Vec::with_capacity(k);
            for (i, &d) in defects.iter().enumerate() {
                let (dist, prev) = self.dijkstra(d);
                bnd[i] = dist[self.boundary];
                for (j, &dj) in defects.iter().enumerate() {
                    pair[i][j] = dist[dj];
                }
                paths.push(prev);
            }
            let states = 1usize << k;
            let mut dp = vec![u64::MAX; states];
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
                let edges = Self::edges_to(&paths[i], defects[i], target);
                for edge in edges {
                    apply_edge(edge, &mut data_by_slice, &mut meas_flips);
                }
                mask = if ch == usize::MAX {
                    rest
                } else {
                    rest & !(1usize << ch)
                };
            }
            weight = dp[states - 1];
        } else {
            // Greedy nearest-defect fallback for large defect sets.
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
                    apply_edge(edge, &mut data_by_slice, &mut meas_flips);
                }
                matched[i] = true;
                if let Some(j) = partner {
                    matched[j] = true;
                }
                weight = weight.saturating_add(best);
            }
        }
        self.build_correction(data_by_slice, meas_flips, k, weight)
    }

    /// Class-aware spacetime decoding: minimum-weight matching per logical
    /// class, with matching multiplicities for degeneracy tie-breaking.
    ///
    /// Supported for graphlike codes with at most
    /// [`MAX_CLASS_LOGICAL_QUBITS`] logical qubits and at most
    /// [`EXACT_CLASS_MATCH_LIMIT`] defects.
    pub fn decode_classified(
        &self,
        detector_slices: &[Vec<bool>],
    ) -> Result<ClassifiedSpacetimeCorrection, DecodeError> {
        if self.logical_qubits > MAX_CLASS_LOGICAL_QUBITS {
            return Err(DecodeError::InvalidCode(format!(
                "class-aware spacetime decoding supports at most {MAX_CLASS_LOGICAL_QUBITS} logical qubits, got {}",
                self.logical_qubits
            )));
        }
        let defects = self.defect_list(detector_slices)?;
        let k = defects.len();
        if k > EXACT_CLASS_MATCH_LIMIT {
            return Err(DecodeError::InvalidCode(format!(
                "class-aware spacetime decoding supports at most {EXACT_CLASS_MATCH_LIMIT} defects, got {k}"
            )));
        }
        let num_classes = 1usize << self.logical_qubits;
        let paths: Vec<SourcePaths> = defects
            .iter()
            .map(|&d| self.segment_dijkstra(d, &defects, num_classes))
            .collect();

        let states_count = 1usize << k;
        let mut dp: Vec<Vec<ClassState>> = vec![Vec::new(); states_count];
        dp[0] = vec![ClassState {
            class: 0,
            cost: 0,
            count: 1,
            choice: Choice::Boundary { seg_class: 0 },
        }];
        for mask in 1..states_count {
            let i = mask.trailing_zeros() as usize;
            let rest = mask & !(1usize << i);
            let mut candidates: Vec<ClassState> = Vec::new();
            for st in &dp[rest] {
                for seg in &paths[i].boundary {
                    candidates.push(ClassState {
                        class: st.class ^ seg.class,
                        cost: st.cost.saturating_add(seg.cost),
                        count: st.count.saturating_mul(seg.count),
                        choice: Choice::Boundary {
                            seg_class: seg.class,
                        },
                    });
                }
            }
            let mut m = rest;
            while m != 0 {
                let j = m.trailing_zeros() as usize;
                m &= m - 1;
                let rest2 = rest & !(1usize << j);
                for st in &dp[rest2] {
                    for seg in &paths[i].pair[j] {
                        candidates.push(ClassState {
                            class: st.class ^ seg.class,
                            cost: st.cost.saturating_add(seg.cost),
                            count: st.count.saturating_mul(seg.count),
                            choice: Choice::Pair {
                                j,
                                seg_class: seg.class,
                            },
                        });
                    }
                }
            }
            // Merge by class: keep the minimum cost and sum counts on ties.
            candidates.sort_by_key(|a| (a.class, a.cost));
            let mut merged: Vec<ClassState> = Vec::new();
            for st in candidates {
                if let Some(last) = merged.last_mut() {
                    if last.class == st.class {
                        if st.cost < last.cost {
                            *last = st;
                        } else if st.cost == last.cost {
                            last.count = last.count.saturating_add(st.count);
                        }
                        continue;
                    }
                }
                merged.push(st);
            }
            dp[mask] = merged;
        }

        let all = states_count - 1;
        let mut final_states = dp[all].clone();
        if final_states.is_empty() {
            return Err(DecodeError::InvalidCode(
                "no valid defect matching exists".to_string(),
            ));
        }
        // Best by (weight ascending, multiplicity descending, class id).
        final_states.sort_by(|a, b| {
            (a.cost, Reverse(a.count), a.class).cmp(&(b.cost, Reverse(b.count), b.class))
        });
        let best = final_states[0];
        let second = final_states.get(1).copied();

        // Reconstruct the chosen class's matching.
        let mut data_by_slice = vec![vec![false; self.num_data]; self.rounds + 1];
        let mut meas_flips = vec![vec![false; self.num_checks]; self.rounds];
        let mut mask = all;
        let mut class = best.class;
        let mut weight = 0u64;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            let rest = mask & !(1usize << i);
            let state = *dp[mask]
                .iter()
                .find(|s| s.class == class)
                .expect("state on reconstruction path exists");
            match state.choice {
                Choice::Boundary { seg_class } => {
                    let state_index = self.boundary * num_classes + seg_class as usize;
                    weight = weight.saturating_add(paths[i].dist[state_index]);
                    let edges =
                        self.reconstruct_segment(&paths[i], self.boundary, seg_class, num_classes);
                    for edge in edges {
                        apply_edge(edge, &mut data_by_slice, &mut meas_flips);
                    }
                    class ^= seg_class;
                    mask = rest;
                }
                Choice::Pair { j, seg_class } => {
                    let target = defects[j];
                    let state_index = target * num_classes + seg_class as usize;
                    weight = weight.saturating_add(paths[i].dist[state_index]);
                    let edges = self.reconstruct_segment(&paths[i], target, seg_class, num_classes);
                    for edge in edges {
                        apply_edge(edge, &mut data_by_slice, &mut meas_flips);
                    }
                    class ^= seg_class;
                    mask = rest & !(1usize << j);
                }
            }
        }
        if weight != best.cost {
            return Err(DecodeError::InvalidCode(format!(
                "class-aware reconstruction weight mismatch: {} vs {}",
                weight, best.cost
            )));
        }
        let correction = self.build_correction(data_by_slice, meas_flips, k, weight)?;
        if !self.residuals_match(&correction, detector_slices) {
            return Err(DecodeError::InvalidCode(
                "class-aware reconstruction does not reproduce the detectors".to_string(),
            ));
        }
        let mut classes: Vec<ClassWeight> = final_states
            .iter()
            .map(|s| ClassWeight {
                class: s.class,
                weight: s.cost,
                count: s.count,
            })
            .collect();
        classes.sort_by_key(|c| c.class);
        Ok(ClassifiedSpacetimeCorrection {
            correction,
            best_class: best.class,
            second_class: second.map(|s| s.class),
            best_weight: best.cost,
            second_weight: second.map(|s| s.cost),
            best_count: best.count,
            second_count: second.map(|s| s.count),
            classes,
        })
    }
}
