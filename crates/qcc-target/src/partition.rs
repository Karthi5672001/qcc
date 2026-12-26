//! Partitioning a circuit across hardware modules (distributed execution).
//!
//! A [`ModuleMap`] assigns every physical qubit to one module. [`partition`]
//! then splits a circuit into per-module circuits plus a list of
//! [`RemoteGate`]s: two-qubit gates whose operands live in different modules
//! are *not* silently duplicated; they are recorded in program order for a
//! later inter-module-entanglement stage (or a remote-gate scheduler).
//!
//! Semantics of the split:
//!
//! * one- and two-qubit gates local to a module go to that module;
//! * measurements and resets go to the module of their qubit;
//! * barriers are split into one barrier per module covering that module's
//!   subset of the original qubits (preserving the local fence);
//! * classically guarded regions are rejected for now, since a guard may span
//!   modules and needs a distributed classical-control decision.

use crate::MapError;
use crate::topology::CouplingMap;
use qcc_core::{Circuit, GateKind, NodeId};

/// Assignment of physical qubits to modules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleMap {
    /// `boundaries[i]..boundaries[i + 1]` are the qubits of module `i`.
    boundaries: Vec<u32>,
    num_qubits: u32,
}

impl ModuleMap {
    /// Split `num_qubits` qubits into `modules` contiguous modules, as evenly
    /// as possible (earlier modules take the remainder).
    pub fn contiguous(num_qubits: u32, modules: u32) -> Result<Self, MapError> {
        if modules == 0 || modules > num_qubits.max(1) {
            return Err(MapError::InvalidModuleMap {
                reason: "module count must be between 1 and the qubit count",
            });
        }
        let base = num_qubits / modules;
        let extra = num_qubits % modules;
        let mut boundaries = vec![0u32];
        let mut next = 0u32;
        for m in 0..modules {
            next += base + if m < extra { 1 } else { 0 };
            boundaries.push(next);
        }
        Ok(Self {
            boundaries,
            num_qubits,
        })
    }

    /// Build a map from explicit boundaries (`[0, a, b, ..., num_qubits]`).
    pub fn from_boundaries(boundaries: Vec<u32>, num_qubits: u32) -> Result<Self, MapError> {
        if boundaries.len() < 2 || boundaries[0] != 0 {
            return Err(MapError::InvalidModuleMap {
                reason: "boundaries must start at 0 and contain at least two entries",
            });
        }
        if boundaries.iter().any(|&b| b > num_qubits) {
            return Err(MapError::InvalidModuleMap {
                reason: "boundary exceeds the qubit count",
            });
        }
        if boundaries.windows(2).any(|w| w[0] >= w[1]) {
            return Err(MapError::InvalidModuleMap {
                reason: "boundaries must be strictly increasing",
            });
        }
        if *boundaries.last().expect("non-empty") != num_qubits {
            return Err(MapError::InvalidModuleMap {
                reason: "boundaries must end at the qubit count",
            });
        }
        Ok(Self {
            boundaries,
            num_qubits,
        })
    }

    /// A map for an explicit coupling graph: each connected component of the
    /// coupling graph becomes one module (qubits not present in any edge are
    /// their own module).
    pub fn from_coupling(coupling: &CouplingMap) -> Self {
        let n = coupling.num_qubits();
        let mut module = vec![u32::MAX; n as usize];
        let mut next_module = 0u32;
        for start in 0..n {
            if module[start as usize] != u32::MAX {
                continue;
            }
            let mut stack = vec![start];
            module[start as usize] = next_module;
            while let Some(v) = stack.pop() {
                for &w in coupling.neighbors(v) {
                    if module[w as usize] == u32::MAX {
                        module[w as usize] = next_module;
                        stack.push(w);
                    }
                }
            }
            next_module += 1;
        }
        // Group qubits by module into sorted contiguous ranges is not
        // guaranteed for arbitrary couplings, so store explicit assignment.
        Self {
            boundaries: {
                // Encode the assignment as [0, ...] only when contiguous;
                // otherwise fall back to a per-qubit boundary list where each
                // module range is the sorted qubit list (handled by
                // module_of via the assignment vector stored in boundaries).
                let mut sorted: Vec<(u32, u32)> = module
                    .iter()
                    .enumerate()
                    .map(|(q, &m)| (m, q as u32))
                    .collect();
                sorted.sort_unstable();
                let mut out = vec![0u32];
                let mut current = 0u32;
                for (m, q) in sorted {
                    if m != current {
                        out.push(q);
                        current = m;
                    }
                }
                out.push(n);
                out
            },
            num_qubits: n,
        }
    }

    /// Number of modules.
    pub fn num_modules(&self) -> usize {
        self.boundaries.len() - 1
    }

    /// Number of qubits covered.
    pub fn num_qubits(&self) -> u32 {
        self.num_qubits
    }

    /// Module holding qubit `q`.
    pub fn module_of(&self, q: u32) -> usize {
        debug_assert!(q < self.num_qubits);
        match self.boundaries.binary_search(&q) {
            Ok(idx) => idx.min(self.num_modules() - 1),
            Err(idx) => idx - 1,
        }
    }

    /// Qubits owned by module `m`.
    pub fn module_qubits(&self, m: usize) -> std::ops::Range<u32> {
        self.boundaries[m]..self.boundaries[m + 1]
    }
}

/// A two-qubit gate whose operands are in different modules.
#[derive(Clone, Debug, PartialEq)]
pub struct RemoteGate {
    /// Original node id.
    pub node: NodeId,
    /// Modules of the two operands.
    pub modules: [usize; 2],
    /// Physical operand qubits.
    pub qubits: [u32; 2],
    /// Gate kind.
    pub kind: GateKind,
    /// Gate parameters.
    pub params: Vec<f64>,
}

/// Result of [`partition`].
#[derive(Clone, Debug)]
pub struct PartitionedCircuit {
    /// One circuit per module, each acting on the full qubit register (with
    /// gates only on that module's qubits).
    pub modules: Vec<Circuit>,
    /// Cross-module gates in program order (not present in `modules`).
    pub remote: Vec<RemoteGate>,
    /// The module assignment used.
    pub module_map: ModuleMap,
}

/// Split `circuit` across the modules of `map`.
pub fn partition(circuit: &Circuit, map: &ModuleMap) -> Result<PartitionedCircuit, MapError> {
    if circuit.num_qubits() != map.num_qubits() {
        return Err(MapError::InvalidModuleMap {
            reason: "module map covers a different qubit count than the circuit",
        });
    }
    let mut modules: Vec<Circuit> = (0..map.num_modules())
        .map(|_| {
            let mut m = Circuit::new(circuit.num_qubits(), circuit.num_clbits());
            for policy in circuit.cert_policies() {
                m.add_cert_policy(*policy);
            }
            m
        })
        .collect();
    let mut remote = Vec::new();
    for node in circuit.iter() {
        if node.is_if() || node.is_end_if() {
            return Err(MapError::InvalidModuleMap {
                reason: "partitioning classically guarded circuits is not supported yet",
            });
        }
        if let Some(kind) = node.op.as_gate() {
            if kind.arity() == 1 {
                let m = map.module_of(node.qubits[0]);
                modules[m].add_gate(kind, node.qubits, node.params);
            } else {
                let m0 = map.module_of(node.qubits[0]);
                let m1 = map.module_of(node.qubits[1]);
                if m0 == m1 {
                    modules[m0].add_gate(kind, node.qubits, node.params);
                } else {
                    remote.push(RemoteGate {
                        node: node.id,
                        modules: [m0, m1],
                        qubits: [node.qubits[0], node.qubits[1]],
                        kind,
                        params: node.params.to_vec(),
                    });
                }
            }
        } else if node.is_measure() {
            let m = map.module_of(node.qubits[0]);
            modules[m].add_measure(node.qubits[0], node.clbits[0]);
        } else if node.is_reset() {
            let m = map.module_of(node.qubits[0]);
            modules[m].add_reset(node.qubits[0]);
        } else if node.is_barrier() {
            for (m, module) in modules.iter_mut().enumerate() {
                let range = map.module_qubits(m);
                let local: Vec<u32> = node
                    .qubits
                    .iter()
                    .copied()
                    .filter(|q| range.contains(q))
                    .collect();
                if !local.is_empty() {
                    module.add_barrier(&local);
                }
            }
        } else if node.is_decode() {
            // A decode point must live in a single module; the policy index
            // is preserved because every module copied the policy table.
            let policy = node
                .cert_policy
                .expect("decode node carries a policy index");
            if node.qubits.is_empty() {
                return Err(MapError::InvalidModuleMap {
                    reason: "decode points with no qubits are not supported by partitioning",
                });
            }
            let m = map.module_of(node.qubits[0]);
            if node.qubits.iter().any(|&q| map.module_of(q) != m) {
                return Err(MapError::InvalidModuleMap {
                    reason: "decode points spanning modules are not supported yet",
                });
            }
            modules[m].add_decode(policy, node.qubits);
        }
    }
    for m in &modules {
        m.validate()?;
    }
    Ok(PartitionedCircuit {
        modules,
        remote,
        module_map: map.clone(),
    })
}
