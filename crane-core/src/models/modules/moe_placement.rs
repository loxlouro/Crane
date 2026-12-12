// SPDX-License-Identifier: MIT

//! Per-layer `MoE` placement policy driven by a routing heatmap.
//!
//! The budget-only heuristic ([`greedy_fit_layers`](crate::device::greedy_fit_layers))
//! keeps the earliest layers resident when VRAM is tight. A recorded heatmap
//! lets the same byte budget go to the layers that actually receive the most
//! routed weight, without changing expert math or the offload paths.

use anyhow::Result;
use ribo::utils::log;

use super::expert_heatmap::ExpertHeatmap;
use crate::device::greedy_fit_layers;

/// Config/CLI value selecting the placement policy. Mirrors `--moe-placement`.
pub const PLACEMENT_ENV: &str = "CRANE_MOE_PLACEMENT";
/// Config/CLI value pointing at an exported heatmap JSON. Mirrors
/// `--moe-heatmap-path`.
pub const HEATMAP_PATH_ENV: &str = "CRANE_MOE_HEATMAP_PATH";

/// How to choose the `MoE` layers whose experts stay on the fast device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoePlacementPolicy {
    /// First-fit in layer-index order (the existing load-time behaviour).
    #[default]
    Budget,
    /// Highest-heat layers first, under the same byte budget.
    Heatmap,
}

impl MoePlacementPolicy {
    /// Parse a config/CLI value; unknown values return `None` so callers can
    /// fall back to [`Self::Budget`] with a warning.
    #[must_use]
    pub fn from_value(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "budget" => Some(Self::Budget),
            "heatmap" => Some(Self::Heatmap),
            _ => None,
        }
    }
}

/// Resolved placement config: policy plus the optional heatmap source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoePlacementConfig {
    pub policy: MoePlacementPolicy,
    pub heatmap_path: Option<String>,
}

impl MoePlacementConfig {
    /// Resolve from `CRANE_MOE_PLACEMENT` / `CRANE_MOE_HEATMAP_PATH`.
    #[must_use]
    pub fn from_env() -> Self {
        let policy = std::env::var(PLACEMENT_ENV).ok();
        let heatmap_path = std::env::var(HEATMAP_PATH_ENV).ok();
        Self::resolve(policy.as_deref(), heatmap_path)
    }

    /// Pure resolution used by [`Self::from_env`] and unit tests: unknown or
    /// absent policy values fall back to [`MoePlacementPolicy::Budget`].
    #[must_use]
    pub fn resolve(policy: Option<&str>, heatmap_path: Option<String>) -> Self {
        let policy = policy
            .and_then(MoePlacementPolicy::from_value)
            .unwrap_or_else(|| {
                if let Some(value) = policy {
                    log::warn!("Unknown MoE placement policy {value:?}, falling back to budget");
                }
                MoePlacementPolicy::Budget
            });
        let heatmap_path = heatmap_path
            .map(|path| path.trim().to_string())
            .filter(|path| !path.is_empty());
        Self {
            policy,
            heatmap_path,
        }
    }
}

/// Aggregated hotness of each weight-layer: the sum of router probabilities
/// recorded for that layer. Layers without recorded traffic score `0.0`.
#[must_use]
pub fn layer_hotness(heatmap: &ExpertHeatmap) -> Vec<f64> {
    heatmap
        .layers
        .iter()
        .map(|layer| layer.experts.iter().map(|expert| expert.weight_sum).sum())
        .collect()
}

fn layer_hits(heatmap: &ExpertHeatmap, layer: usize) -> u64 {
    heatmap
        .layers
        .get(layer)
        .map_or(0, |counts| counts.experts.iter().map(|e| e.hits).sum())
}

/// Choose the layers whose experts stay resident under `budget`.
///
/// `layer_costs` is indexed by model layer (non-`MoE` entries are zero). With
/// [`MoePlacementPolicy::Heatmap`], layers are ranked by aggregated router
/// weight (ties: more hits first, then lower index) and taken greedily while
/// they fit, so an unaffordable hot layer is skipped without blocking smaller
/// cold ones. Returned indices are sorted in ascending layer order, matching
/// [`greedy_fit_layers`]. A missing or shorter heatmap falls back to
/// budget-only ordering for the uncovered layers.
#[must_use]
pub fn select_resident_layers(
    policy: MoePlacementPolicy,
    layer_costs: &[u64],
    budget: u64,
    heatmap: Option<&ExpertHeatmap>,
) -> Vec<usize> {
    if policy != MoePlacementPolicy::Heatmap {
        return greedy_fit_layers(layer_costs, budget);
    }
    let Some(heatmap) = heatmap else {
        return greedy_fit_layers(layer_costs, budget);
    };

    let scores = layer_hotness(heatmap);
    let mut order: Vec<usize> = (0..layer_costs.len()).collect();
    order.sort_by(|&a, &b| {
        let score_a = scores.get(a).copied().unwrap_or(0.0);
        let score_b = scores.get(b).copied().unwrap_or(0.0);
        score_b
            .total_cmp(&score_a)
            .then_with(|| layer_hits(heatmap, b).cmp(&layer_hits(heatmap, a)))
            .then_with(|| a.cmp(&b))
    });

    let mut remaining = budget;
    let mut selected = Vec::new();
    for idx in order {
        let cost = layer_costs[idx];
        if cost <= remaining {
            remaining -= cost;
            selected.push(idx);
        }
    }
    selected.sort_unstable();
    selected
}

/// Load an exported heatmap from `path`. A missing/empty path means no
/// placement heatmap was supplied; a supplied path must hold a valid heatmap.
pub fn load_heatmap(path: Option<&str>) -> Result<Option<ExpertHeatmap>> {
    let Some(path) = path.map(str::trim).filter(|path| !path.is_empty()) else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(path)?;
    Ok(Some(ExpertHeatmap::from_json(&text)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::modules::expert_heatmap::SCHEMA_VERSION;

    fn heatmap(layers: usize) -> ExpertHeatmap {
        ExpertHeatmap::new(layers, 4)
    }

    #[test]
    fn policy_parses_known_values() {
        assert_eq!(
            MoePlacementPolicy::from_value("budget"),
            Some(MoePlacementPolicy::Budget)
        );
        assert_eq!(
            MoePlacementPolicy::from_value(" HEATMAP "),
            Some(MoePlacementPolicy::Heatmap)
        );
        assert_eq!(MoePlacementPolicy::from_value("lru"), None);
        assert_eq!(MoePlacementPolicy::default(), MoePlacementPolicy::Budget);
    }

    #[test]
    fn layer_hotness_sums_router_weight_per_layer() {
        let mut h = heatmap(3);
        h.record_topk(0, &[0, 1], &[0.25, 0.75], 2).unwrap();
        h.record_topk(2, &[2, 3], &[0.5, 0.5], 2).unwrap();
        let scores = layer_hotness(&h);
        assert_eq!(scores.len(), 3);
        assert!((scores[0] - 1.0).abs() < 1e-9);
        assert_eq!(scores[1], 0.0);
        assert!((scores[2] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn budget_policy_keeps_index_order() {
        let mut h = heatmap(3);
        h.record_topk(2, &[0, 1], &[1.0, 1.0], 2).unwrap();
        assert_eq!(
            select_resident_layers(MoePlacementPolicy::Budget, &[10, 10, 10], 20, Some(&h)),
            vec![0, 1]
        );
    }

    #[test]
    fn heatmap_policy_prefers_the_hot_layer() {
        let mut h = heatmap(3);
        h.record_topk(2, &[0, 1], &[0.5, 0.5], 2).unwrap();
        assert_eq!(
            select_resident_layers(MoePlacementPolicy::Heatmap, &[10, 10, 10], 10, Some(&h)),
            vec![2]
        );
    }

    #[test]
    fn heatmap_policy_skips_an_unaffordable_hot_layer() {
        let mut h = heatmap(3);
        h.record_topk(0, &[0, 1], &[2.0, 2.0], 2).unwrap();
        h.record_topk(1, &[0, 1], &[0.5, 0.5], 2).unwrap();
        h.record_topk(2, &[0, 1], &[0.25, 0.25], 2).unwrap();
        let selected =
            select_resident_layers(MoePlacementPolicy::Heatmap, &[30, 10, 10], 25, Some(&h));
        assert_eq!(selected, vec![1, 2]);
    }

    #[test]
    fn heatmap_policy_breaks_ties_by_hits_then_index() {
        let mut h = heatmap(3);
        h.record_topk(0, &[0], &[1.0], 1).unwrap();
        h.record_topk(1, &[0, 1], &[0.5, 0.5], 2).unwrap();
        assert_eq!(
            select_resident_layers(MoePlacementPolicy::Heatmap, &[10, 10, 10], 10, Some(&h)),
            vec![1]
        );
        assert_eq!(
            select_resident_layers(
                MoePlacementPolicy::Heatmap,
                &[10, 10, 10],
                10,
                Some(&heatmap(3))
            ),
            vec![0]
        );
    }

    #[test]
    fn missing_or_short_heatmap_falls_back_to_index_order() {
        let costs = [30, 10, 10];
        let budget = 30;
        let expected = greedy_fit_layers(&costs, budget);
        assert_eq!(
            select_resident_layers(MoePlacementPolicy::Heatmap, &costs, budget, None),
            expected
        );
        assert_eq!(
            select_resident_layers(
                MoePlacementPolicy::Heatmap,
                &costs,
                budget,
                Some(&heatmap(0))
            ),
            expected
        );
        let mut short = heatmap(1);
        short.record_topk(0, &[0], &[1.0], 1).unwrap();
        assert_eq!(
            select_resident_layers(MoePlacementPolicy::Heatmap, &costs, budget, Some(&short)),
            expected
        );
    }

    #[test]
    fn load_heatmap_reads_json_and_ignores_empty_path() {
        assert!(load_heatmap(None).unwrap().is_none());
        assert!(load_heatmap(Some("  ")).unwrap().is_none());

        let mut h = heatmap(2);
        h.record_topk(1, &[1, 2], &[0.25, 0.75], 2).unwrap();
        let path = std::env::temp_dir().join(format!(
            "crane_moe_placement_{}_{}.json",
            std::process::id(),
            SCHEMA_VERSION
        ));
        let path = path.to_str().expect("temp path");
        std::fs::write(path, h.dump_json().unwrap()).unwrap();
        let loaded = load_heatmap(Some(path)).unwrap().expect("loaded heatmap");
        std::fs::remove_file(path).ok();
        assert_eq!(loaded, h);
        assert!(load_heatmap(Some("/definitely/missing/heatmap.json")).is_err());
    }

    #[test]
    fn config_resolves_policy_and_heatmap_path() {
        assert_eq!(
            MoePlacementConfig::resolve(None, None),
            MoePlacementConfig {
                policy: MoePlacementPolicy::Budget,
                heatmap_path: None,
            }
        );
        assert_eq!(
            MoePlacementConfig::resolve(Some(" HEATMAP "), Some("  h.json  ".into())),
            MoePlacementConfig {
                policy: MoePlacementPolicy::Heatmap,
                heatmap_path: Some("h.json".into()),
            }
        );
        assert_eq!(
            MoePlacementConfig::resolve(Some("lru"), Some("  ".into())).policy,
            MoePlacementPolicy::Budget
        );
    }

    #[test]
    fn resolved_config_loads_the_heatmap_and_promotes_hot_layers() {
        let mut h = heatmap(2);
        h.record_topk(1, &[0, 1], &[0.75, 0.25], 2).unwrap();
        let path = std::env::temp_dir().join(format!(
            "crane_moe_config_{}_{}.json",
            std::process::id(),
            SCHEMA_VERSION
        ));
        let path = path.to_str().expect("temp path");
        std::fs::write(path, h.dump_json().unwrap()).unwrap();
        let config = MoePlacementConfig::resolve(Some("heatmap"), Some(path.into()));
        let loaded = load_heatmap(config.heatmap_path.as_deref())
            .unwrap()
            .expect("loaded heatmap");
        assert_eq!(
            select_resident_layers(config.policy, &[10, 10], 10, Some(&loaded)),
            vec![1]
        );
        std::fs::remove_file(path).ok();
    }
}
