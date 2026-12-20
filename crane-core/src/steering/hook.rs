//! Activation-capture hook interface (A1 groundwork).
//!
//! A full activation-capture pipeline is out of scope for this slice; the
//! contract below is what a later session implements *inside* a model's
//! forward pass: after a transformer block produces its output hidden state
//! for one position, it calls
//! `hook.on_activation(layer_idx, &hidden_row)`. Models keep the hook as an
//! `Option<&mut dyn ActivationHook>` parameter (default `None` — a strict
//! no-op), so capture costs nothing when steering is unused.

use std::collections::{BTreeMap, BTreeSet};

/// Receives hidden-state activations while a model runs.
///
/// Contract: `activation` is the hidden state for *one* sequence position
/// (one row, `hidden_size` elements). The hook receives a snapshot; it
/// cannot observe or mutate the model's tensors. Implementations must be
/// cheap — they run on the hot forward path.
pub trait ActivationHook {
    /// Called once per captured (layer, position) pair.
    fn on_activation(&mut self, layer: usize, activation: &[f32]);
}

/// Trivial [`ActivationHook`] that snapshots every call into memory.
///
/// Useful for the CAA extraction path ([`crate::steering::caa`]) and as a
/// reference implementation when wiring real capture into a model.
#[derive(Debug, Clone, Default)]
pub struct RecordingHook {
    captures: Vec<LayerCapture>,
    layer_filter: Option<BTreeSet<usize>>,
    max_captures: usize,
}

/// One captured activation snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerCapture {
    pub layer: usize,
    pub activation: Vec<f32>,
}

impl RecordingHook {
    /// Record every layer, up to a generous default capture cap.
    #[must_use]
    pub fn new() -> Self {
        Self {
            captures: Vec::new(),
            layer_filter: None,
            max_captures: 65536,
        }
    }

    /// Restrict recording to the given layers (others are dropped early).
    #[must_use]
    pub fn with_layer_filter(mut self, layers: BTreeSet<usize>) -> Self {
        self.layer_filter = Some(layers);
        self
    }

    /// Cap total snapshots; further calls are silently dropped.
    #[must_use]
    pub fn with_max_captures(mut self, max: usize) -> Self {
        self.max_captures = max;
        self
    }

    /// Recorded snapshots, in arrival order.
    #[must_use]
    pub fn captures(&self) -> &[LayerCapture] {
        &self.captures
    }

    /// Drop all recorded snapshots.
    pub fn clear(&mut self) {
        self.captures.clear();
    }

    /// Mean activation per layer across all captured positions.
    ///
    /// This is the per-prompt representation CAA consumes: one mean row per
    /// captured layer. Layers captured multiple times (multi-token prompts)
    /// average all their rows.
    #[must_use]
    pub fn mean_per_layer(&self) -> PromptMeans {
        let mut sums: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
        for cap in &self.captures {
            let sum = sums.entry(cap.layer).or_insert_with(|| vec![0.0; cap.activation.len()]);
            for (s, a) in sum.iter_mut().zip(&cap.activation) {
                *s += a;
            }
            *counts.entry(cap.layer).or_default() += 1;
        }
        let means: PromptMeans = sums
            .into_iter()
            .map(|(layer, sum)| {
                let n = counts[&layer] as f32;
                (layer, sum.into_iter().map(|s| s / n).collect())
            })
            .collect();
        means
    }
}

impl ActivationHook for RecordingHook {
    fn on_activation(&mut self, layer: usize, activation: &[f32]) {
        if self.captures.len() >= self.max_captures {
            return;
        }
        if let Some(filter) = &self.layer_filter {
            if !filter.contains(&layer) {
                return;
            }
        }
        self.captures.push(LayerCapture {
            layer,
            activation: activation.to_vec(),
        });
    }
}

/// Per-layer mean activations for one prompt — the unit CAA diffs.
pub type PromptMeans = BTreeMap<usize, Vec<f32>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_snapshots_in_order() {
        let mut hook = RecordingHook::new();
        hook.on_activation(3, &[1.0, 2.0]);
        hook.on_activation(7, &[4.0, 5.0]);
        hook.on_activation(3, &[3.0, 4.0]);
        let caps = hook.captures();
        assert_eq!(caps.len(), 3);
        assert_eq!(caps[0].layer, 3);
        assert_eq!(caps[1].layer, 7);
        // Hook owns a copy: callers cannot retroactively change a capture.
        assert_eq!(caps[0].activation, vec![1.0, 2.0]);
    }

    #[test]
    fn layer_filter_drops_unwanted_layers() {
        let mut hook = RecordingHook::new().with_layer_filter(BTreeSet::from([5]));
        hook.on_activation(4, &[0.0]);
        hook.on_activation(5, &[1.0]);
        assert_eq!(hook.captures().len(), 1);
        assert_eq!(hook.captures()[0].layer, 5);
    }

    #[test]
    fn max_captures_caps_storage() {
        let mut hook = RecordingHook::new().with_max_captures(2);
        for i in 0..5 {
            hook.on_activation(0, &[i as f32]);
        }
        assert_eq!(hook.captures().len(), 2);
        assert_eq!(hook.captures()[1].activation, vec![1.0]);
    }

    #[test]
    fn mean_per_layer_averages_positions() {
        let mut hook = RecordingHook::new();
        // Layer 2 seen at three positions, layer 9 at one.
        hook.on_activation(2, &[1.0, 10.0]);
        hook.on_activation(2, &[2.0, 20.0]);
        hook.on_activation(9, &[100.0, 0.0]);
        hook.on_activation(2, &[3.0, 30.0]);
        let means = hook.mean_per_layer();
        assert_eq!(means.get(&2), Some(&vec![2.0, 20.0]));
        assert_eq!(means.get(&9), Some(&vec![100.0, 0.0]));
        assert!(!means.contains_key(&3));
    }

    #[test]
    fn clear_resets_captures() {
        let mut hook = RecordingHook::new();
        hook.on_activation(0, &[1.0]);
        hook.clear();
        assert!(hook.captures().is_empty());
    }
}
