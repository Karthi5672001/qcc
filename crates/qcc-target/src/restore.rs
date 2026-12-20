//! Restore a routed circuit's logical qubits to a desired layout by appending
//! SWAP gates on coupling edges.
//!
//! This is used when a standalone compiled circuit must present logical
//! qubits in their initial physical locations instead of relying on external
//! final-layout metadata.

use crate::layout::Layout;
use crate::topology::CouplingMap;
use crate::{MapError, RouteResult};
use qcc_core::{Circuit, GateKind};
use std::collections::VecDeque;

/// Result of [`restore_layout`].
#[derive(Clone, Debug)]
pub struct RestoreResult {
    /// Circuit with restoration SWAP gates appended.
    pub circuit: Circuit,
    /// Layout after restoration (equal to the requested target layout).
    pub layout: Layout,
    /// Number of physical SWAPs appended.
    pub swaps_inserted: usize,
}

/// A routed circuit plus its total SWAP count after layout restoration.
pub fn restore_routed(
    routed: RouteResult,
    coupling: &CouplingMap,
) -> Result<(RestoreResult, usize), MapError> {
    let restore = restore_layout(
        &routed.circuit,
        coupling,
        &routed.final_layout,
        &routed.initial_layout,
    )?;
    let total_swaps = routed.swaps_inserted + restore.swaps_inserted;
    Ok((restore, total_swaps))
}

fn tree_path(a: u32, b: u32, parent: &[Option<u32>]) -> Option<Vec<u32>> {
    let mut pa = Vec::new();
    let mut cur = Some(a);
    while let Some(v) = cur {
        pa.push(v);
        cur = parent[v as usize];
    }
    let mut pb = Vec::new();
    let mut cur = Some(b);
    while let Some(v) = cur {
        pb.push(v);
        cur = parent[v as usize];
    }
    let pos_a = pa.iter().position(|v| pb.contains(v))?;
    let lca = pa[pos_a];
    let pos_b = pb.iter().position(|&v| v == lca)?;
    let mut path = pa[..=pos_a].to_vec();
    for &v in pb[..pos_b].iter().rev() {
        path.push(v);
    }
    Some(path)
}

/// Append SWAP gates so the token arrangement moves from `current_layout` to
/// `target_layout`.
///
/// `circuit` must act on all `coupling.num_qubits()` physical qubits and its
/// current token arrangement must be `current_layout`. Logical tokens are
/// restored to their `target_layout` physical locations; unused physical
/// qubits are paired arbitrarily within their connected component. Every
/// appended SWAP acts on an edge of `coupling` and the appended sequence is
/// deterministic.
pub fn restore_layout(
    circuit: &Circuit,
    coupling: &CouplingMap,
    current_layout: &Layout,
    target_layout: &Layout,
) -> Result<RestoreResult, MapError> {
    restore_layout_owned(circuit.clone(), coupling, current_layout, target_layout)
}

/// Like [`restore_layout`], but consumes `circuit` instead of cloning it.
pub fn restore_layout_owned(
    mut circuit: Circuit,
    coupling: &CouplingMap,
    current_layout: &Layout,
    target_layout: &Layout,
) -> Result<RestoreResult, MapError> {
    if circuit.num_qubits() != coupling.num_qubits() {
        return Err(MapError::PhysicalCountMismatch {
            layout: circuit.num_qubits(),
            coupling: coupling.num_qubits(),
        });
    }
    if current_layout.num_logical() != target_layout.num_logical() {
        return Err(MapError::LayoutLength {
            expected: current_layout.num_logical(),
            got: target_layout.num_logical(),
        });
    }
    if current_layout.num_physical() != coupling.num_qubits() as usize
        || target_layout.num_physical() != coupling.num_qubits() as usize
    {
        return Err(MapError::PhysicalCountMismatch {
            layout: current_layout.num_physical() as u32,
            coupling: coupling.num_qubits(),
        });
    }
    if current_layout == target_layout {
        return Ok(RestoreResult {
            circuit,
            layout: target_layout.clone(),
            swaps_inserted: 0,
        });
    }

    let p_count = coupling.num_qubits() as usize;
    let l_count = current_layout.num_logical();
    // Token IDs 0..l_count are logical qubits; blanks use ID l_count + p.
    let token_count = l_count + p_count;
    let mut current_tokens = vec![0u32; p_count];
    let mut locate = vec![u32::MAX; token_count];
    for (p, slot) in current_tokens.iter_mut().enumerate() {
        let token = match current_layout.logical_of(p as u32) {
            Some(l) => l as usize,
            None => l_count + p,
        };
        *slot = token as u32;
        locate[token] = p as u32;
    }

    // Connected components and a BFS spanning forest of the coupling graph.
    let mut parent = vec![None; p_count];
    let mut visited = vec![false; p_count];
    let mut order = Vec::with_capacity(p_count);
    let mut component = vec![0usize; p_count];
    let mut component_count = 0usize;
    for start in 0..p_count {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        component[start] = component_count;
        let mut queue = VecDeque::new();
        queue.push_back(start as u32);
        while let Some(v) = queue.pop_front() {
            order.push(v);
            for &w in coupling.neighbors(v) {
                if !visited[w as usize] {
                    visited[w as usize] = true;
                    parent[w as usize] = Some(v);
                    component[w as usize] = component_count;
                    queue.push_back(w);
                }
            }
        }
        component_count += 1;
    }

    // Target token at every physical position. Logical tokens are fixed by the
    // target layout; blank tokens are paired per connected component.
    let mut target_tokens = vec![u32::MAX; p_count];
    for l in 0..l_count {
        let p = target_layout.physical_of(l as u32) as usize;
        if target_tokens[p] != u32::MAX {
            return Err(MapError::DuplicatePhysicalQubit { qubit: p as u32 });
        }
        target_tokens[p] = l as u32;
    }
    let mut blanks_by_component: Vec<Vec<u32>> = vec![Vec::new(); component_count];
    for (p, &token) in current_tokens.iter().enumerate() {
        if (token as usize) >= l_count {
            blanks_by_component[component[p]].push(token);
        }
    }
    for (comp, blanks) in blanks_by_component.iter_mut().enumerate() {
        blanks.sort_unstable();
        let mut idx = 0usize;
        for p in 0..p_count {
            if component[p] == comp && target_tokens[p] == u32::MAX {
                if idx >= blanks.len() {
                    return Err(MapError::NoRoute {
                        from: p as u32,
                        to: p as u32,
                    });
                }
                target_tokens[p] = blanks[idx];
                idx += 1;
            }
        }
        if idx != blanks.len() {
            return Err(MapError::NoRoute {
                from: comp as u32,
                to: comp as u32,
            });
        }
    }

    let mut swaps = 0usize;
    // Fix vertices from leaves toward each tree root.
    for &v in order.iter().rev() {
        if parent[v as usize].is_none() {
            continue;
        }
        let desired = target_tokens[v as usize];
        let cur_pos = locate[desired as usize];
        if cur_pos == v {
            continue;
        }
        let path = tree_path(cur_pos, v, &parent).ok_or(MapError::NoRoute {
            from: cur_pos,
            to: v,
        })?;
        for pair in path.windows(2) {
            let a = pair[0] as usize;
            let b = pair[1] as usize;
            let ta = current_tokens[a];
            let tb = current_tokens[b];
            current_tokens[a] = tb;
            current_tokens[b] = ta;
            locate[tb as usize] = a as u32;
            locate[ta as usize] = b as u32;
            circuit.add_gate(GateKind::Swap, &[a as u32, b as u32], &[]);
            swaps += 1;
        }
        debug_assert_eq!(current_tokens[v as usize], desired);
    }
    debug_assert_eq!(current_tokens, target_tokens);
    debug_assert_eq!(circuit.validate(), Ok(()));
    Ok(RestoreResult {
        circuit,
        layout: target_layout.clone(),
        swaps_inserted: swaps,
    })
}
