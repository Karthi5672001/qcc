//! Generic hardware coupling graphs.
//!
//! A [`CouplingMap`] is an undirected graph whose vertices are physical
//! qubits. Two-qubit gates are executable directly only on graph edges.
//! Besides custom [`CouplingMap::from_edges`] graphs, common architectures
//! (line, ring, grid, star, complete) have presets.

use std::collections::VecDeque;
use std::fmt;

/// Errors from constructing a coupling graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CouplingError {
    /// An edge endpoint is not a valid physical qubit.
    QubitOutOfRange { qubit: u32, num_qubits: u32 },
    /// Self-loops are not meaningful couplers.
    SelfLoop { qubit: u32 },
}

impl fmt::Display for CouplingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CouplingError::QubitOutOfRange { qubit, num_qubits } => {
                write!(f, "qubit {qubit} out of range (num_qubits = {num_qubits})")
            }
            CouplingError::SelfLoop { qubit } => {
                write!(f, "coupling edge ({qubit}, {qubit}) is a self-loop")
            }
        }
    }
}

impl std::error::Error for CouplingError {}

/// An undirected coupling graph over physical qubits `0..num_qubits`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CouplingMap {
    num_qubits: u32,
    adj: Vec<Vec<u32>>,
}

impl CouplingMap {
    /// An edgeless coupling graph with `num_qubits` physical qubits.
    pub fn new(num_qubits: u32) -> Self {
        Self {
            num_qubits,
            adj: vec![Vec::new(); num_qubits as usize],
        }
    }

    /// Build an undirected coupling graph from `(a, b)` edges.
    ///
    /// Duplicate edges and reversed duplicates are accepted and normalised;
    /// each adjacency list is sorted in ascending qubit order.
    pub fn from_edges(num_qubits: u32, edges: &[(u32, u32)]) -> Result<Self, CouplingError> {
        let mut map = Self::new(num_qubits);
        for &(a, b) in edges {
            if a >= num_qubits {
                return Err(CouplingError::QubitOutOfRange {
                    qubit: a,
                    num_qubits,
                });
            }
            if b >= num_qubits {
                return Err(CouplingError::QubitOutOfRange {
                    qubit: b,
                    num_qubits,
                });
            }
            if a == b {
                return Err(CouplingError::SelfLoop { qubit: a });
            }
            map.adj[a as usize].push(b);
            map.adj[b as usize].push(a);
        }
        for neighbors in &mut map.adj {
            neighbors.sort_unstable();
            neighbors.dedup();
        }
        Ok(map)
    }

    /// A linear nearest-neighbour chain `0--1--...--(n-1)`.
    pub fn line(n: u32) -> Self {
        let edges: Vec<(u32, u32)> = (0..n.saturating_sub(1)).map(|i| (i, i + 1)).collect();
        Self::from_edges(n, &edges).expect("line edges are in range")
    }

    /// A ring `0--1--...--(n-1)--0`. For `n <= 2` this is the same as a line.
    pub fn ring(n: u32) -> Self {
        let mut edges: Vec<(u32, u32)> = (0..n.saturating_sub(1)).map(|i| (i, i + 1)).collect();
        if n > 2 {
            edges.push((n - 1, 0));
        }
        Self::from_edges(n, &edges).expect("ring edges are in range")
    }

    /// A `rows x cols` rectangular grid with row-major vertex numbering
    /// `q = row * cols + col`.
    pub fn grid(rows: u32, cols: u32) -> Self {
        assert!(rows > 0 && cols > 0, "grid dimensions must be positive");
        let n = rows.checked_mul(cols).expect("grid size overflows u32");
        let mut edges = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let q = r * cols + c;
                if c + 1 < cols {
                    edges.push((q, q + 1));
                }
                if r + 1 < rows {
                    edges.push((q, q + cols));
                }
            }
        }
        Self::from_edges(n, &edges).expect("grid edges are in range")
    }

    /// A star with center qubit 0 connected to every other qubit.
    pub fn star(n: u32) -> Self {
        let edges: Vec<(u32, u32)> = (1..n).map(|i| (0, i)).collect();
        Self::from_edges(n, &edges).expect("star edges are in range")
    }

    /// A complete graph where every pair of distinct physical qubits is coupled.
    pub fn complete(n: u32) -> Self {
        let mut edges = Vec::new();
        for a in 0..n {
            for b in (a + 1)..n {
                edges.push((a, b));
            }
        }
        Self::from_edges(n, &edges).expect("complete edges are in range")
    }

    /// Number of physical qubits.
    pub fn num_qubits(&self) -> u32 {
        self.num_qubits
    }

    /// Sorted neighbours of physical qubit `q` (empty if out of range).
    pub fn neighbors(&self, q: u32) -> &[u32] {
        self.adj.get(q as usize).map_or(&[], Vec::as_slice)
    }

    /// Degree of physical qubit `q` (0 if out of range).
    pub fn degree(&self, q: u32) -> usize {
        self.neighbors(q).len()
    }

    /// Whether `a` and `b` are directly connected by a coupler.
    pub fn is_adjacent(&self, a: u32, b: u32) -> bool {
        if a == b {
            return false;
        }
        self.neighbors(a).binary_search(&b).is_ok()
    }

    /// A deterministic shortest path from `from` to `to`, including both
    /// endpoints, or `None` if they are in different connected components (or
    /// out of range).
    pub fn shortest_path(&self, from: u32, to: u32) -> Option<Vec<u32>> {
        if from >= self.num_qubits || to >= self.num_qubits {
            return None;
        }
        if from == to {
            return Some(vec![from]);
        }
        let n = self.num_qubits as usize;
        let mut prev = vec![None; n];
        let mut seen = vec![false; n];
        let mut queue = VecDeque::new();
        seen[from as usize] = true;
        queue.push_back(from);
        while let Some(v) = queue.pop_front() {
            if v == to {
                break;
            }
            for &w in self.neighbors(v) {
                if !seen[w as usize] {
                    seen[w as usize] = true;
                    prev[w as usize] = Some(v);
                    queue.push_back(w);
                }
            }
        }
        if !seen[to as usize] {
            return None;
        }
        let mut path = vec![to];
        let mut cur = to;
        while cur != from {
            cur = prev[cur as usize]?;
            path.push(cur);
        }
        path.reverse();
        Some(path)
    }

    /// Shortest-path distance between two physical qubits.
    pub fn distance(&self, from: u32, to: u32) -> Option<usize> {
        self.shortest_path(from, to).map(|p| p.len() - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_have_expected_sizes_and_edges() {
        let line = CouplingMap::line(5);
        assert_eq!(line.num_qubits(), 5);
        assert_eq!(line.degree(0), 1);
        assert_eq!(line.degree(2), 2);
        assert_eq!(line.shortest_path(0, 4), Some(vec![0, 1, 2, 3, 4]));

        let ring = CouplingMap::ring(5);
        assert!(ring.is_adjacent(4, 0));
        assert_eq!(ring.shortest_path(0, 4), Some(vec![0, 4]));
        assert_eq!(CouplingMap::ring(2), CouplingMap::line(2));

        let grid = CouplingMap::grid(2, 3);
        assert_eq!(grid.num_qubits(), 6);
        assert!(grid.is_adjacent(0, 1));
        assert!(grid.is_adjacent(0, 3));
        assert!(!grid.is_adjacent(0, 4));
        assert_eq!(grid.shortest_path(0, 5), Some(vec![0, 1, 2, 5]));

        let star = CouplingMap::star(4);
        assert_eq!(star.degree(0), 3);
        assert_eq!(star.degree(2), 1);
        assert_eq!(star.shortest_path(1, 3), Some(vec![1, 0, 3]));

        let complete = CouplingMap::complete(4);
        for a in 0..4 {
            assert_eq!(complete.degree(a), 3);
        }
    }

    #[test]
    fn from_edges_normalises_and_validates() {
        let c = CouplingMap::from_edges(4, &[(2, 1), (1, 2), (3, 1)]).unwrap();
        assert_eq!(c.neighbors(1), &[2, 3]);
        assert!(c.is_adjacent(1, 2));
        assert!(!c.is_adjacent(2, 2));
        assert_eq!(
            CouplingMap::from_edges(3, &[(0, 3)]),
            Err(CouplingError::QubitOutOfRange {
                qubit: 3,
                num_qubits: 3
            })
        );
        assert_eq!(
            CouplingMap::from_edges(3, &[(2, 2)]),
            Err(CouplingError::SelfLoop { qubit: 2 })
        );
    }

    #[test]
    fn disconnected_and_tie_breaking() {
        let c = CouplingMap::from_edges(6, &[(0, 1), (2, 3), (1, 4)]).unwrap();
        assert_eq!(c.shortest_path(0, 5), None);
        assert_eq!(c.shortest_path(0, 3), None);
        assert_eq!(c.distance(1, 0), Some(1));
        assert!(c.shortest_path(9, 0).is_none());
    }
}
