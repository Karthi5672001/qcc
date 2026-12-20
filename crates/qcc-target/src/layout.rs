//! Logical-to-physical layouts and initial-layout selection.

use crate::MapError;
use crate::topology::CouplingMap;
use qcc_core::Circuit;

/// An injective mapping from logical qubits onto physical qubits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    logical_to_physical: Vec<u32>,
    physical_to_logical: Vec<Option<u32>>,
}

impl Layout {
    /// Build a layout from logical-to-physical qubit indices.
    ///
    /// The mapping must be injective and every physical index must be smaller
    /// than `num_physical`.
    pub fn from_logical_to_physical(
        logical_to_physical: Vec<u32>,
        num_physical: u32,
    ) -> Result<Self, MapError> {
        let num_logical = logical_to_physical.len();
        if num_logical > num_physical as usize {
            return Err(MapError::TooManyQubits {
                logical: num_logical as u32,
                physical: num_physical,
            });
        }
        let mut physical_to_logical = vec![None; num_physical as usize];
        for (logical, &physical) in logical_to_physical.iter().enumerate() {
            if physical >= num_physical {
                return Err(MapError::PhysicalOutOfRange {
                    qubit: physical,
                    num_physical,
                });
            }
            if physical_to_logical[physical as usize].is_some() {
                return Err(MapError::DuplicatePhysicalQubit { qubit: physical });
            }
            physical_to_logical[physical as usize] = Some(logical as u32);
        }
        Ok(Self {
            logical_to_physical,
            physical_to_logical,
        })
    }

    /// The identity layout `q -> q` for `num_logical` qubits on a device of
    /// `num_physical >= num_logical` qubits.
    pub fn trivial(num_logical: u32, num_physical: u32) -> Result<Self, MapError> {
        if num_logical > num_physical {
            return Err(MapError::TooManyQubits {
                logical: num_logical,
                physical: num_physical,
            });
        }
        Self::from_logical_to_physical((0..num_logical).collect(), num_physical)
    }

    /// Number of mapped logical qubits.
    pub fn num_logical(&self) -> usize {
        self.logical_to_physical.len()
    }

    /// Number of physical qubits in the device.
    pub fn num_physical(&self) -> usize {
        self.physical_to_logical.len()
    }

    /// Logical-to-physical map, indexed by logical qubit.
    pub fn logical_to_physical(&self) -> &[u32] {
        &self.logical_to_physical
    }

    /// Physical location of logical qubit `logical`.
    ///
    /// # Panics
    /// Panics if `logical` is out of range.
    pub fn physical_of(&self, logical: u32) -> u32 {
        self.logical_to_physical[logical as usize]
    }

    /// Logical qubit currently occupying physical qubit `physical`, if any.
    pub fn logical_of(&self, physical: u32) -> Option<u32> {
        self.physical_to_logical
            .get(physical as usize)
            .copied()
            .flatten()
    }

    /// Swap the contents of two physical qubits.
    ///
    /// # Panics
    /// Panics if either physical index is out of range.
    pub(crate) fn swap_physical(&mut self, a: u32, b: u32) {
        if a == b {
            return;
        }
        let la = self.physical_to_logical[a as usize];
        let lb = self.physical_to_logical[b as usize];
        self.physical_to_logical[a as usize] = lb;
        self.physical_to_logical[b as usize] = la;
        if let Some(la) = la {
            self.logical_to_physical[la as usize] = b;
        }
        if let Some(lb) = lb {
            self.logical_to_physical[lb as usize] = a;
        }
    }
}

/// How [`crate::transpile`] chooses the initial logical-to-physical layout.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum LayoutStrategy {
    /// Map logical qubit `q` to physical qubit `q`.
    Trivial,
    /// Deterministic greedy placement using two-qubit interaction counts and
    /// coupling-graph distances.
    #[default]
    Greedy,
    /// Use an explicit logical-to-physical map.
    Fixed(Vec<u32>),
}

/// Choose an initial layout according to `strategy`.
pub fn choose_layout(
    circuit: &Circuit,
    coupling: &CouplingMap,
    strategy: &LayoutStrategy,
) -> Result<Layout, MapError> {
    let logical = circuit.num_qubits();
    let physical = coupling.num_qubits();
    if logical > physical {
        return Err(MapError::TooManyQubits { logical, physical });
    }
    match strategy {
        LayoutStrategy::Trivial => Layout::trivial(logical, physical),
        LayoutStrategy::Fixed(map) => {
            if map.len() != logical as usize {
                return Err(MapError::LayoutLength {
                    expected: logical as usize,
                    got: map.len(),
                });
            }
            Layout::from_logical_to_physical(map.clone(), physical)
        }
        LayoutStrategy::Greedy => greedy_layout(circuit, coupling),
    }
}

fn greedy_layout(circuit: &Circuit, coupling: &CouplingMap) -> Result<Layout, MapError> {
    let logical = circuit.num_qubits() as usize;
    let physical = coupling.num_qubits() as usize;
    if logical > physical {
        return Err(MapError::TooManyQubits {
            logical: logical as u32,
            physical: physical as u32,
        });
    }
    if logical == 0 {
        return Layout::from_logical_to_physical(Vec::new(), coupling.num_qubits());
    }
    let mut weights = vec![0u64; logical * logical];
    let mut degree = vec![0u64; logical];
    for node in circuit.iter() {
        if let Some(kind) = node.op.as_gate() {
            if kind.arity() == 2 {
                let a = node.qubits[0] as usize;
                let b = node.qubits[1] as usize;
                weights[a * logical + b] += 1;
                weights[b * logical + a] += 1;
                degree[a] += 1;
                degree[b] += 1;
            }
        }
    }
    if degree.iter().all(|&d| d == 0) {
        return Layout::trivial(circuit.num_qubits(), coupling.num_qubits());
    }

    let mut order: Vec<usize> = (0..logical).collect();
    order.sort_by(|&a, &b| degree[b].cmp(&degree[a]).then_with(|| a.cmp(&b)));

    let mut l2p = vec![u32::MAX; logical];
    let mut used = vec![false; physical];
    for (rank, &ql) in order.iter().enumerate() {
        let mut best_p: Option<usize> = None;
        let mut best_cost = u64::MAX;
        let mut best_degree = 0usize;
        for (p, &is_used) in used.iter().enumerate() {
            if is_used {
                continue;
            }
            let cost = if rank == 0 {
                0
            } else {
                let mut cost = 0u64;
                let mut has_weight = false;
                for &qr in &order[..rank] {
                    let w = weights[ql * logical + qr];
                    if w == 0 {
                        continue;
                    }
                    has_weight = true;
                    let pr = l2p[qr] as usize;
                    match coupling.distance(p as u32, pr as u32) {
                        Some(d) => cost = cost.saturating_add(w.saturating_mul(d as u64)),
                        None => cost = cost.saturating_add(1_000_000_000u64.saturating_mul(w)),
                    }
                }
                if !has_weight {
                    // Start a new interaction-graph component at a fresh
                    // high-connectivity physical location.
                    0
                } else {
                    cost
                }
            };
            let deg = coupling.degree(p as u32);
            let better = match best_p {
                None => true,
                Some(_) => {
                    cost < best_cost
                        || (cost == best_cost
                            && (deg > best_degree || (deg == best_degree && p < best_p.unwrap())))
                }
            };
            if better {
                best_p = Some(p);
                best_cost = cost;
                best_degree = deg;
            }
        }
        let p = best_p.expect("logical <= physical guarantees a free physical qubit");
        l2p[ql] = p as u32;
        used[p] = true;
    }
    Layout::from_logical_to_physical(l2p, coupling.num_qubits())
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcc_core::GateKind;

    #[test]
    fn layout_validation_and_swaps() {
        let mut l = Layout::trivial(3, 4).unwrap();
        assert_eq!(l.logical_to_physical(), &[0, 1, 2]);
        assert_eq!(l.logical_of(2), Some(2));
        assert_eq!(l.logical_of(3), None);
        l.swap_physical(0, 2);
        assert_eq!(l.logical_to_physical(), &[2, 1, 0]);
        assert_eq!(l.logical_of(0), Some(2));
        l.swap_physical(1, 3);
        assert_eq!(l.logical_to_physical(), &[2, 3, 0]);
        assert_eq!(l.logical_of(1), None);
        l.swap_physical(0, 1);
        assert_eq!(l.logical_to_physical(), &[2, 3, 1]);
        assert_eq!(l.logical_of(0), None);

        assert_eq!(
            Layout::trivial(5, 4),
            Err(MapError::TooManyQubits {
                logical: 5,
                physical: 4
            })
        );
        assert!(matches!(
            Layout::from_logical_to_physical(vec![0, 0], 2),
            Err(MapError::DuplicatePhysicalQubit { qubit: 0 })
        ));
        assert!(matches!(
            Layout::from_logical_to_physical(vec![0, 4], 4),
            Err(MapError::PhysicalOutOfRange { qubit: 4, .. })
        ));
    }

    #[test]
    fn greedy_places_strongly_interacting_pairs_adjacent() {
        let coupling = CouplingMap::line(4);
        let mut c = Circuit::new(3, 0);
        // Logical 0 and 2 interact repeatedly; logical 1 barely interacts.
        for _ in 0..5 {
            c.add_gate(GateKind::Cx, &[0, 2], &[]);
        }
        c.add_gate(GateKind::Cx, &[1, 0], &[]);
        let l = choose_layout(&c, &coupling, &LayoutStrategy::Greedy).unwrap();
        assert_eq!(l.num_logical(), 3);
        assert_eq!(l.num_physical(), 4);
        let p0 = l.physical_of(0);
        let p2 = l.physical_of(2);
        assert!(coupling.is_adjacent(p0, p2));
        // All mapped physical qubits are distinct.
        let mut ps: Vec<u32> = l.logical_to_physical().to_vec();
        ps.sort_unstable();
        ps.dedup();
        assert_eq!(ps.len(), 3);
    }

    #[test]
    fn trivial_and_fixed_layouts() {
        let coupling = CouplingMap::line(4);
        let mut c = Circuit::new(2, 0);
        c.add_gate(GateKind::Cx, &[0, 1], &[]);
        let t = choose_layout(&c, &coupling, &LayoutStrategy::Trivial).unwrap();
        assert_eq!(t.logical_to_physical(), &[0, 1]);
        let f = choose_layout(&c, &coupling, &LayoutStrategy::Fixed(vec![3, 1])).unwrap();
        assert_eq!(f.logical_to_physical(), &[3, 1]);
        assert!(matches!(
            choose_layout(&c, &coupling, &LayoutStrategy::Fixed(vec![0])),
            Err(MapError::LayoutLength { .. })
        ));
    }
}
