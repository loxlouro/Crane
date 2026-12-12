// SPDX-License-Identifier: MIT

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

pub const SCHEMA_VERSION: u32 = 1;

/// Enables routing instrumentation when set to a truthy value.
pub const HEATMAP_ENV: &str = "CRANE_MOE_HEATMAP";
/// Optional path the heatmap is dumped to on shutdown.
pub const HEATMAP_OUT_ENV: &str = "CRANE_MOE_HEATMAP_OUT";

/// One recorder shared by every MoE block of a model, so per-layer counters
/// accumulate into a single heatmap.
pub type SharedExpertHeatmap = Arc<Mutex<ExpertHeatmap>>;

/// Pure flag parsing, kept separate from [`enabled_from_env`] so it can be
/// unit-tested without mutating process-wide environment.
#[must_use]
pub fn is_enabled_value(value: &str) -> bool {
    let value = value.trim();
    value == "1"
        || value.eq_ignore_ascii_case("true")
        || value.eq_ignore_ascii_case("on")
        || value.eq_ignore_ascii_case("yes")
}

#[must_use]
pub fn enabled_from_env() -> bool {
    std::env::var(HEATMAP_ENV)
        .map(|value| is_enabled_value(&value))
        .unwrap_or(false)
}

#[must_use]
pub fn output_path_from_env() -> Option<String> {
    std::env::var(HEATMAP_OUT_ENV)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ExpertHotness {
    #[serde(default)]
    pub hits: u64,
    #[serde(default)]
    pub weight_sum: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LayerHeatmap {
    #[serde(default)]
    pub experts: Vec<ExpertHotness>,
    #[serde(default)]
    pub routed_tokens: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HotExpert {
    pub layer: usize,
    pub expert: usize,
    pub hits: u64,
    pub weight_sum: f64,
    pub hit_rate: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertHeatmap {
    pub schema_version: u32,
    pub experts: usize,
    pub total_tokens: u64,
    pub layers: Vec<LayerHeatmap>,
    #[serde(default)]
    pub model_hash: Option<String>,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub timestamp: Option<String>,
}

impl ExpertHeatmap {
    #[must_use]
    pub fn new(layers: usize, experts: usize) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            experts,
            total_tokens: 0,
            layers: (0..layers)
                .map(|_| LayerHeatmap {
                    experts: vec![ExpertHotness::default(); experts],
                    routed_tokens: 0,
                })
                .collect(),
            model_hash: None,
            dtype: None,
            timestamp: None,
        }
    }

    /// Build a shared recorder when `CRANE_MOE_HEATMAP` is enabled, `None`
    /// otherwise. Loaders can build it once per model and hand clones to
    /// every MoE block; recording stays a no-op without the flag.
    #[must_use]
    pub fn from_env(layers: usize, experts: usize) -> Option<SharedExpertHeatmap> {
        if enabled_from_env() {
            Some(Arc::new(Mutex::new(Self::new(layers, experts))))
        } else {
            None
        }
    }

    #[must_use]
    pub fn with_metadata(
        mut self,
        model_hash: Option<String>,
        dtype: Option<String>,
        timestamp: Option<String>,
    ) -> Self {
        self.model_hash = model_hash;
        self.dtype = dtype;
        self.timestamp = timestamp;
        self
    }

    pub fn record_topk(
        &mut self,
        layer: usize,
        topk_ids: &[u32],
        topk_weights: &[f32],
        top_k: usize,
    ) -> Result<()> {
        ensure!(top_k > 0, "top_k must be positive");
        ensure!(
            topk_ids.len() == topk_weights.len(),
            "topk_ids/topk_weights length mismatch: {} vs {}",
            topk_ids.len(),
            topk_weights.len()
        );
        ensure!(
            topk_ids.len() % top_k == 0,
            "topk length {} is not divisible by top_k {top_k}",
            topk_ids.len()
        );
        let n_layers = self.layers.len();
        let counts = self
            .layers
            .get_mut(layer)
            .ok_or_else(|| anyhow::anyhow!("layer {layer} out of range ({n_layers} layers)"))?;
        let n_experts = counts.experts.len();
        for (&id, &weight) in topk_ids.iter().zip(topk_weights.iter()) {
            let index = id as usize;
            ensure!(
                index < n_experts,
                "expert {id} out of range for layer {layer} ({n_experts} experts)"
            );
            ensure!(
                weight.is_finite(),
                "non-finite router weight for expert {id}"
            );
            let expert = &mut counts.experts[index];
            expert.hits += 1;
            expert.weight_sum += f64::from(weight);
        }
        let tokens = (topk_ids.len() / top_k) as u64;
        counts.routed_tokens += tokens;
        self.total_tokens += tokens;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.total_tokens = 0;
        for counts in &mut self.layers {
            counts.routed_tokens = 0;
            for expert in &mut counts.experts {
                *expert = ExpertHotness::default();
            }
        }
    }

    #[must_use]
    pub fn summary(&self, top_n: usize) -> Vec<HotExpert> {
        let mut rows = Vec::new();
        for (layer, counts) in self.layers.iter().enumerate() {
            if counts.routed_tokens == 0 {
                continue;
            }
            for (expert, stats) in counts.experts.iter().enumerate() {
                if stats.hits == 0 {
                    continue;
                }
                rows.push(HotExpert {
                    layer,
                    expert,
                    hits: stats.hits,
                    weight_sum: stats.weight_sum,
                    hit_rate: stats.hits as f64 / counts.routed_tokens as f64,
                });
            }
        }
        rows.sort_by(|a, b| {
            b.hits
                .cmp(&a.hits)
                .then(b.weight_sum.total_cmp(&a.weight_sum))
                .then(a.layer.cmp(&b.layer))
                .then(a.expert.cmp(&b.expert))
        });
        rows.truncate(top_n);
        rows
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.schema_version == SCHEMA_VERSION,
            "unsupported heatmap schema version {}",
            self.schema_version
        );
        for (layer, counts) in self.layers.iter().enumerate() {
            ensure!(
                counts.experts.len() == self.experts,
                "layer {layer} has {} experts, expected {}",
                counts.experts.len(),
                self.experts
            );
        }
        Ok(())
    }

    pub fn dump_json(&self) -> Result<String> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn from_json(input: &str) -> Result<Self> {
        let heatmap: Self = serde_json::from_str(input)?;
        heatmap.validate()?;
        Ok(heatmap)
    }

    /// Write the exported JSON to `path`; a convenience for the
    /// `CRANE_MOE_HEATMAP_OUT` shutdown hook.
    pub fn dump_to_path(&self, path: &str) -> Result<()> {
        std::fs::write(path, self.dump_json()?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heatmap() -> ExpertHeatmap {
        ExpertHeatmap::new(2, 4)
    }

    #[test]
    fn enabled_flag_parses_truthy_values() {
        for value in ["1", " true ", "TRUE", "on", "Yes"] {
            assert!(is_enabled_value(value), "{value} should enable heatmap");
        }
        for value in ["0", "false", "off", "", "2"] {
            assert!(
                !is_enabled_value(value),
                "{value} should not enable heatmap"
            );
        }
    }

    #[test]
    fn records_topk_hits_and_weights() {
        let mut h = heatmap();
        h.record_topk(0, &[0, 1, 1, 2, 3, 3], &[0.6, 0.4, 0.7, 0.3, 0.5, 0.5], 2)
            .unwrap();
        assert_eq!(h.layers[0].routed_tokens, 3);
        assert_eq!(h.total_tokens, 3);
        assert_eq!(h.layers[0].experts[0].hits, 1);
        assert_eq!(h.layers[0].experts[1].hits, 2);
        assert!((h.layers[0].experts[1].weight_sum - 1.1).abs() < 1e-6);
        assert_eq!(h.layers[0].experts[3].hits, 2);
        assert_eq!(h.layers[1].routed_tokens, 0);
        assert_eq!(h.layers[1].experts.iter().map(|e| e.hits).sum::<u64>(), 0);
    }

    #[test]
    fn rejects_invalid_inputs_without_mutating() {
        let mut h = heatmap();
        assert!(h.record_topk(0, &[0], &[], 1).is_err());
        assert!(h.record_topk(0, &[0, 1, 2], &[0.5, 0.5, 0.0], 2).is_err());
        assert!(h.record_topk(2, &[0], &[1.0], 1).is_err());
        assert!(h.record_topk(0, &[4], &[1.0], 1).is_err());
        assert!(h.record_topk(0, &[0], &[f32::NAN], 1).is_err());
        assert!(h.record_topk(0, &[0], &[1.0], 0).is_err());
        assert_eq!(h.total_tokens, 0);
        assert_eq!(h.layers[0].experts[0].hits, 0);
    }

    #[test]
    fn reset_keeps_shape_and_metadata() {
        let mut h = heatmap().with_metadata(
            Some("hash".into()),
            Some("Q4_K_M".into()),
            Some("ts".into()),
        );
        h.record_topk(1, &[0, 1], &[0.5, 0.5], 2).unwrap();
        h.reset();
        assert_eq!(h.total_tokens, 0);
        assert!(
            h.layers.iter().all(|l| l.routed_tokens == 0
                && l.experts.iter().all(|e| *e == ExpertHotness::default()))
        );
        assert_eq!(h.layers.len(), 2);
        assert_eq!(h.experts, 4);
        assert_eq!(h.model_hash.as_deref(), Some("hash"));
        assert_eq!(h.dtype.as_deref(), Some("Q4_K_M"));
        assert_eq!(h.timestamp.as_deref(), Some("ts"));
    }

    #[test]
    fn summary_orders_hot_experts_and_computes_hit_rate() {
        let mut h = heatmap();
        h.record_topk(0, &[0, 1, 0, 1], &[0.9, 0.1, 0.8, 0.2], 2)
            .unwrap();
        let top = h.summary(2);
        assert_eq!(top.len(), 2);
        assert_eq!((top[0].layer, top[0].expert), (0, 0));
        assert_eq!(top[0].hits, 2);
        assert!((top[0].hit_rate - 1.0).abs() < 1e-9);
        assert!((top[0].weight_sum - 1.7).abs() < 1e-6);
        assert_eq!(h.summary(0).len(), 0);
    }

    #[test]
    fn json_round_trip_and_validation() {
        let mut h = heatmap().with_metadata(Some("hash".into()), None, None);
        h.record_topk(0, &[2, 3], &[0.25, 0.75], 2).unwrap();
        let json = h.dump_json().unwrap();
        assert_eq!(ExpertHeatmap::from_json(&json).unwrap(), h);

        let mut malformed: ExpertHeatmap = serde_json::from_str(&json).unwrap();
        malformed.layers[0].experts.pop();
        let bad_json = serde_json::to_string(&malformed).unwrap();
        assert!(ExpertHeatmap::from_json(&bad_json).is_err());
        assert!(ExpertHeatmap::from_json("{").is_err());

        malformed = serde_json::from_str(&json).unwrap();
        malformed.schema_version = SCHEMA_VERSION + 1;
        assert!(ExpertHeatmap::from_json(&serde_json::to_string(&malformed).unwrap()).is_err());
    }

    #[test]
    fn dump_to_path_writes_loadable_json() {
        let mut h = heatmap().with_metadata(Some("hash".into()), None, None);
        h.record_topk(0, &[1, 2], &[0.25, 0.75], 2).unwrap();
        let path = std::env::temp_dir().join(format!(
            "crane_expert_heatmap_{}_{}.json",
            std::process::id(),
            SCHEMA_VERSION
        ));
        let path = path.to_str().expect("temp path");
        h.dump_to_path(path).unwrap();
        let text = std::fs::read_to_string(path).unwrap();
        std::fs::remove_file(path).ok();
        assert_eq!(ExpertHeatmap::from_json(&text).unwrap(), h);
    }
}
