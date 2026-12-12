// SPDX-License-Identifier: MIT

//! Per-expert `MoE` residency driven by a routing heatmap.
//!
//! [`MoePlacementPolicy`](super::moe_placement::MoePlacementPolicy) picks whole
//! layers to keep resident; this module goes one level deeper. Within a layer
//! it selects the hottest experts under a fast-device budget and splits a
//! routing assignment into hot/cold halves whose outputs are merged by their
//! original `(token, slot)` positions.
//!
//! This is the decision/partition layer a dual-path dispatcher consumes: the
//! hot path and the cold path can run on different devices (the existing
//! `SparseMoeBlock::dispatch_packed` / CPU-offload paths), then their partial
//! outputs are recombined here. No expert math or existing dispatch path is
//! changed. The merge is the critical piece — scattering a partial result to
//! the wrong slot silently corrupts the output — so synthetic equivalence
//! tests cover the full partition → dispatch → merge round trip.

use anyhow::{Result, ensure};
use candle_core::{Device, Tensor};

use super::expert_heatmap::ExpertHeatmap;

/// Number of experts per layer kept resident on the fast device. Read once at
/// load time; `0` means all-experts-cold and values `>= num_experts` mean
/// all-hot (both degrade gracefully to a single dispatch path).
pub const HOT_EXPERTS_ENV: &str = "CRANE_MOE_HOT_EXPERTS";

/// Pure parser for the hot-expert budget (`None` for empty/non-numeric
/// values), kept separate from the env read so it can be unit-tested without
/// mutating process-wide environment.
#[must_use]
pub fn parse_hot_budget(value: &str) -> Option<usize> {
    value.trim().parse::<usize>().ok()
}

/// Read the load-time `CRANE_MOE_HOT_EXPERTS` override. `None` means no
/// override was supplied (a loader then falls back to its own default).
#[must_use]
pub fn hot_experts_from_env() -> Option<usize> {
    std::env::var(HOT_EXPERTS_ENV)
        .ok()
        .and_then(|value| parse_hot_budget(&value))
}

/// Per-expert residency for one `MoE` layer.
///
/// `is_hot[e] == true` marks an expert that stays on the fast device; the rest
/// are candidates for CPU/offload residency. The vector is indexed by expert
/// id, so it is safe to query with an id validated against the routing width.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertResidency {
    is_hot: Vec<bool>,
}

impl ExpertResidency {
    /// All experts resident (single fast-device path, no split).
    #[must_use]
    pub fn all_hot(n_experts: usize) -> Self {
        Self {
            is_hot: vec![true; n_experts],
        }
    }

    /// No expert resident (single offload/CPU path, no split).
    #[must_use]
    pub fn all_cold(n_experts: usize) -> Self {
        Self {
            is_hot: vec![false; n_experts],
        }
    }

    /// Build residency from an explicit per-expert flag vector.
    #[must_use]
    pub fn from_hot_flags(is_hot: Vec<bool>) -> Self {
        Self { is_hot }
    }

    /// Rank the layer's experts by recorded router weight (ties: more hits,
    /// then lower expert id) and keep the top `hot_budget` resident. Experts
    /// with no recorded traffic score `0.0`, so when the heatmap is absent or
    /// shorter than `n_experts` the unused slots fall back to lower ids. The
    /// resident set is always exactly `min(hot_budget, n_experts)` wide.
    #[must_use]
    pub fn from_heatmap(
        heatmap: &ExpertHeatmap,
        layer: usize,
        n_experts: usize,
        hot_budget: usize,
    ) -> Self {
        let mut is_hot = vec![false; n_experts];
        let hot = hot_budget.min(n_experts);
        if hot == 0 {
            return Self { is_hot };
        }
        let counts = heatmap.layers.get(layer);
        let stat = |e: usize| {
            counts
                .and_then(|layer| layer.experts.get(e))
                .copied()
                .unwrap_or_default()
        };
        let mut order: Vec<usize> = (0..n_experts).collect();
        order.sort_by(|&a, &b| {
            let (sa, sb) = (stat(a), stat(b));
            sb.weight_sum
                .total_cmp(&sa.weight_sum)
                .then_with(|| sb.hits.cmp(&sa.hits))
                .then_with(|| a.cmp(&b))
        });
        for &expert in order.iter().take(hot) {
            is_hot[expert] = true;
        }
        Self { is_hot }
    }

    /// Whether expert `expert` is resident on the fast device. Out-of-range
    /// ids are reported as cold rather than panicking.
    #[must_use]
    pub fn is_hot(&self, expert: usize) -> bool {
        self.is_hot.get(expert).copied().unwrap_or(false)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.is_hot.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.is_hot.is_empty()
    }

    #[must_use]
    pub fn hot_experts(&self) -> Vec<usize> {
        (0..self.is_hot.len()).filter(|&e| self.is_hot[e]).collect()
    }

    #[must_use]
    pub fn cold_experts(&self) -> Vec<usize> {
        (0..self.is_hot.len())
            .filter(|&e| !self.is_hot[e])
            .collect()
    }
}

/// A `[tokens, topk]` routing assignment split by residency.
///
/// `hot_positions`/`cold_positions` hold the original `(token, slot)` pairs in
/// token-major traversal order; `hot_ids`/`hot_weights` and
/// `cold_ids`/`cold_weights` are parallel to those position vectors. Keeping
/// the positions is what lets [`merge_residency_outputs`] scatter each half's
/// partial output back to the exact slot it came from.
#[derive(Debug, Clone, PartialEq)]
pub struct RoutingPartition {
    pub tokens: usize,
    pub topk: usize,
    pub hot_ids: Vec<u32>,
    pub hot_weights: Vec<f32>,
    pub hot_positions: Vec<(usize, usize)>,
    pub cold_ids: Vec<u32>,
    pub cold_weights: Vec<f32>,
    pub cold_positions: Vec<(usize, usize)>,
}

impl RoutingPartition {
    #[must_use]
    pub fn hot_pairs(&self) -> usize {
        self.hot_ids.len()
    }

    #[must_use]
    pub fn cold_pairs(&self) -> usize {
        self.cold_ids.len()
    }

    /// Every `(token, slot)` pair appears exactly once across the two halves.
    /// This is the invariant the merge relies on: no slot is filled twice and
    /// none is left unhandled.
    #[must_use]
    pub fn covers_all_positions(&self) -> bool {
        let mut seen = vec![false; self.tokens * self.topk];
        for &(t, s) in self.hot_positions.iter().chain(&self.cold_positions) {
            if t >= self.tokens || s >= self.topk {
                return false;
            }
            let index = t * self.topk + s;
            if seen[index] {
                return false;
            }
            seen[index] = true;
        }
        seen.iter().all(|&flag| flag)
    }
}

/// Split a flat, token-major routing assignment into hot and cold halves.
///
/// `topk_ids` and `topk_weights` are the flattenings of `[tokens, topk]`
/// tensors (as produced by `Tensor::flatten_all().to_vec1()`). The halves
/// preserve the original ids and weights at their recorded positions so the
/// two dispatch paths stay mathematically identical to a single unified path.
///
/// # Errors
///
/// Returns an error on length mismatches, a zero/overflowing shape, or an
/// expert id outside the residency vector.
pub fn partition_routing(
    topk_ids: &[u32],
    topk_weights: &[f32],
    tokens: usize,
    topk: usize,
    residency: &ExpertResidency,
) -> Result<RoutingPartition> {
    let expected = tokens
        .checked_mul(topk)
        .ok_or_else(|| anyhow::anyhow!("tokens*topk overflows usize"))?;
    ensure!(topk > 0, "topk must be positive");
    ensure!(
        topk_ids.len() == expected,
        "topk_ids length {} != tokens*topk {expected}",
        topk_ids.len()
    );
    ensure!(
        topk_weights.len() == expected,
        "topk_weights length {} != tokens*topk {expected}",
        topk_weights.len()
    );

    let mut partition = RoutingPartition {
        tokens,
        topk,
        hot_ids: Vec::new(),
        hot_weights: Vec::new(),
        hot_positions: Vec::new(),
        cold_ids: Vec::new(),
        cold_weights: Vec::new(),
        cold_positions: Vec::new(),
    };
    for t in 0..tokens {
        for s in 0..topk {
            let index = t * topk + s;
            let expert = topk_ids[index] as usize;
            ensure!(
                expert < residency.len(),
                "expert {expert} at ({t}, {s}) is outside residency of {} experts",
                residency.len()
            );
            if residency.is_hot(expert) {
                partition.hot_ids.push(topk_ids[index]);
                partition.hot_weights.push(topk_weights[index]);
                partition.hot_positions.push((t, s));
            } else {
                partition.cold_ids.push(topk_ids[index]);
                partition.cold_weights.push(topk_weights[index]);
                partition.cold_positions.push((t, s));
            }
        }
    }
    Ok(partition)
}

/// Merge the partial outputs of the resident and offload dispatch paths.
///
/// Each input has shape `[tokens, topk, hidden]` and is zero in every slot that
/// its path did not handle. Because the residency partition is disjoint, the
/// element-wise sum restores exactly the full per-slot tensor that the
/// existing `combine_expert_outputs` consumes (weighted sum over `topk`).
///
/// # Errors
///
/// Returns an error if the two tensors have different shapes.
pub fn merge_residency_outputs(hot: &Tensor, cold: &Tensor) -> Result<Tensor> {
    ensure!(
        hot.dims() == cold.dims(),
        "residency output shapes differ: {:?} vs {:?}",
        hot.dims(),
        cold.dims()
    );
    Ok(hot.add(cold)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heatmap_with(layers: usize, experts: usize) -> ExpertHeatmap {
        ExpertHeatmap::new(layers, experts)
    }

    fn tensor(data: Vec<f32>, dims: (usize, usize, usize)) -> Tensor {
        Tensor::from_vec(data, dims, &Device::Cpu).expect("tensor")
    }

    fn from_cold_ids(cold: &[usize], n_experts: usize) -> ExpertResidency {
        let is_hot = (0..n_experts).map(|e| !cold.contains(&e)).collect();
        ExpertResidency::from_hot_flags(is_hot)
    }

    #[test]
    fn parses_hot_budget_override() {
        assert_eq!(parse_hot_budget(" 16 "), Some(16));
        assert_eq!(parse_hot_budget("0"), Some(0));
        assert_eq!(parse_hot_budget(""), None);
        assert_eq!(parse_hot_budget("abc"), None);
        assert_eq!(parse_hot_budget("-1"), None);
    }

    #[test]
    fn residency_edges_all_hot_and_all_cold() {
        assert_eq!(ExpertResidency::all_hot(4).hot_experts(), vec![0, 1, 2, 3]);
        assert_eq!(
            ExpertResidency::all_cold(4).hot_experts(),
            Vec::<usize>::new()
        );
        assert_eq!(
            ExpertResidency::all_cold(4).cold_experts(),
            vec![0, 1, 2, 3]
        );
        assert_eq!(ExpertResidency::all_hot(4).len(), 4);
        assert!(ExpertResidency::all_hot(0).is_empty());
        assert!(!ExpertResidency::all_hot(4).is_hot(9));
    }

    #[test]
    fn residency_from_heatmap_picks_hottest_with_stable_ties() {
        let mut h = heatmap_with(2, 5);
        // Layer 0 weights: e0=0.1, e1=0.9, e2=0.5, e3=0.5, e4=0.0
        h.record_topk(0, &[0, 1, 2, 3, 4], &[0.1, 0.9, 0.5, 0.5, 0.0], 1)
            .unwrap();
        let residency = ExpertResidency::from_heatmap(&h, 0, 5, 3);
        assert_eq!(residency.hot_experts(), vec![1, 2, 3]);
        assert_eq!(residency.cold_experts(), vec![0, 4]);
        // ties e2/e3 broken by hits (both 1) then by lower id.
        assert!(residency.is_hot(2) && residency.is_hot(3));
    }

    #[test]
    fn residency_budget_clamps_and_missing_layer_is_cold() {
        let h = heatmap_with(1, 4);
        assert_eq!(
            ExpertResidency::from_heatmap(&h, 0, 4, 0).hot_experts(),
            Vec::<usize>::new()
        );
        assert_eq!(
            ExpertResidency::from_heatmap(&h, 0, 4, 10).hot_experts(),
            vec![0, 1, 2, 3]
        );
        // Layer 1 does not exist in the heatmap: every expert scores 0.0, so
        // the lowest ids become resident and no out-of-range access occurs.
        assert_eq!(
            ExpertResidency::from_heatmap(&h, 1, 4, 2).hot_experts(),
            vec![0, 1]
        );
    }

    #[test]
    fn partition_splits_by_residency_and_preserves_positions() {
        let ids = [2, 0, 3, 2, 1, 2]; // tokens=2, topk=3
        let weights = [0.5, 0.4, 0.1, 0.7, 0.2, 0.1];
        let residency = from_cold_ids(&[0, 3], 4);
        let part = partition_routing(&ids, &weights, 2, 3, &residency).unwrap();
        // hot experts are 1 and 2; cold experts are 0 and 3.
        assert_eq!(part.hot_positions, vec![(0, 0), (1, 0), (1, 1), (1, 2)]);
        assert_eq!(part.hot_ids, vec![2, 2, 1, 2]);
        assert_eq!(part.cold_positions, vec![(0, 1), (0, 2)]);
        assert_eq!(part.cold_ids, vec![0, 3]);
        // Weights stay attached to their original positions.
        assert_eq!(part.hot_weights, vec![0.5, 0.7, 0.2, 0.1]);
        assert_eq!(part.cold_weights, vec![0.4, 0.1]);
        assert!(part.covers_all_positions());
        assert_eq!(part.hot_pairs(), 4);
        assert_eq!(part.cold_pairs(), 2);
    }

    #[test]
    fn partition_rejects_bad_inputs_without_panicking() {
        let residency = ExpertResidency::all_hot(4);
        assert!(partition_routing(&[0, 1], &[1.0], 1, 2, &residency).is_err());
        assert!(partition_routing(&[0, 1], &[1.0, 1.0], 1, 0, &residency).is_err());
        assert!(partition_routing(&[9], &[1.0], 1, 1, &residency).is_err());
        assert!(partition_routing(&[usize::MAX as u32], &[1.0], 1, 1, &residency).is_err());
    }

    #[test]
    fn partition_and_merge_recover_the_full_output() {
        // Deterministic fake expert: out(e, t, s, h) = e*100 + t*10 + s + h.
        let hidden = 3;
        let tokens = 2;
        let topk = 2;
        let ids = [1, 3, 2, 3]; // token0 -> [1,3], token1 -> [2,3]
        let weights = [0.25, 0.75, 0.5, 0.5];
        let out = |e: u32, t: usize, s: usize, h: usize| -> f32 {
            (e as f32) * 100.0 + (t as f32) * 10.0 + s as f32 + h as f32
        };

        let mut full = vec![0.0f32; tokens * topk * hidden];
        for t in 0..tokens {
            for s in 0..topk {
                let index = t * topk + s;
                for h in 0..hidden {
                    full[(t * topk + s) * hidden + h] = out(ids[index], t, s, h);
                }
            }
        }

        let residency = from_cold_ids(&[3], 4);
        let part = partition_routing(&ids, &weights, tokens, topk, &residency).unwrap();
        assert!(part.covers_all_positions());

        let mut hot = vec![0.0f32; tokens * topk * hidden];
        for (&(t, s), &e) in part.hot_positions.iter().zip(&part.hot_ids) {
            for h in 0..hidden {
                hot[(t * topk + s) * hidden + h] = out(e, t, s, h);
            }
        }
        let mut cold = vec![0.0f32; tokens * topk * hidden];
        for (&(t, s), &e) in part.cold_positions.iter().zip(&part.cold_ids) {
            for h in 0..hidden {
                cold[(t * topk + s) * hidden + h] = out(e, t, s, h);
            }
        }

        let merged = merge_residency_outputs(
            &tensor(hot, (tokens, topk, hidden)),
            &tensor(cold, (tokens, topk, hidden)),
        )
        .unwrap();
        assert_eq!(
            merged.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            full
        );
    }

    #[test]
    fn merge_requires_matching_shapes() {
        let a = tensor(vec![1.0; 6], (1, 2, 3));
        let b = tensor(vec![2.0; 4], (1, 2, 2));
        assert!(merge_residency_outputs(&a, &b).is_err());
        let b2 = tensor(vec![2.0; 6], (1, 2, 3));
        let merged = merge_residency_outputs(&a, &b2).unwrap();
        assert_eq!(
            merged.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![3.0; 6]
        );
    }

    #[test]
    fn empty_partition_of_all_cold_is_fully_covered() {
        let residency = ExpertResidency::all_cold(4);
        let ids = [0, 1, 2, 3];
        let weights = [0.25; 4];
        let part = partition_routing(&ids, &weights, 2, 2, &residency).unwrap();
        assert_eq!(part.hot_pairs(), 0);
        assert_eq!(part.cold_pairs(), 4);
        assert!(part.covers_all_positions());
    }
}
