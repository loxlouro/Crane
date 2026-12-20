//! CAA (Contrastive Activation Addition) extraction — A1.
//!
//! Builds a trait direction per layer from *many* positive/negative prompt
//! pairs: for each pair, run the positive prompt and the negative prompt
//! through the model with an [`ActivationHook`] attached, reduce each run to
//! a per-layer mean activation ([`RecordingHook::mean_per_layer`]), and set
//! the layer's direction to
//! `mean_over_pairs(positive_mean − negative_mean)` — the mean-difference
//! estimator used by CAA / repeng-style control vectors.
//!
//! A2 (mean-centering) is [`CaaOptions::mean_center`]: before diffing,
//! subtract a global per-layer mean — either one measured on separate
//! calibration prompts ([`CalibrationMeans`]) or, when none is supplied, the
//! mean of the pair set itself — so a shared offset in the activations does
//! not contaminate the direction.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::hook::PromptMeans;
use super::vector::SteeringVector;
use super::SteeringError;

/// One contrastive prompt pair used for CAA extraction.
///
/// The strings are documentation of intent; extraction itself operates on
/// the activations a hooked run produced for each side, so this slice never
/// needs the model to re-run them.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PromptPair {
    pub positive: String,
    pub negative: String,
}

/// Per-layer mean activations for the two sides of one pair.
pub type PromptActivations = (PromptMeans, PromptMeans);

/// Global per-layer means measured on calibration prompts (A2).
///
/// Computed once over neutral calibration data, then subtracted from pair
/// activations before diffing, so a model-wide activation offset (layer
/// bias, quantization shift, template artifact) is removed from both sides
/// symmetrically.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct CalibrationMeans {
    pub means: BTreeMap<usize, Vec<f32>>,
}

impl CalibrationMeans {
    /// Mean per layer across `recordings` (all sides treated as neutral).
    ///
    /// Recordings with mismatched widths for a layer are skipped rather
    /// than averaged together; a layer is only emitted when at least one
    /// usable recording exists.
    #[must_use]
    pub fn from_recordings(recordings: &[PromptMeans]) -> Self {
        let mut sums: BTreeMap<usize, (Vec<f64>, usize)> = BTreeMap::new();
        for rec in recordings {
            for (layer, act) in rec {
                let entry = sums.entry(*layer).or_insert_with(|| (vec![0.0; act.len()], 0));
                if entry.0.len() != act.len() {
                    continue;
                }
                for (s, a) in entry.0.iter_mut().zip(act) {
                    *s += f64::from(*a);
                }
                entry.1 += 1;
            }
        }
        Self {
            means: sums
                .into_iter()
                .filter_map(|(layer, (sum, n))| {
                    (n > 0).then(|| {
                        let n = f64::from(n as u32);
                        (layer, sum.into_iter().map(|s| (s / n) as f32).collect())
                    })
                })
                .collect(),
        }
    }

    /// Subtract the calibration mean for `layer` from `activation` in place.
    /// Missing layer ⇒ no-op (unsteered layers stay untouched).
    pub fn center(&self, layer: usize, activation: &mut [f32]) {
        if let Some(mean) = self.means.get(&layer) {
            for (a, m) in activation.iter_mut().zip(mean) {
                *a -= m;
            }
        }
    }

    /// Center every layer of a per-prompt mean map in place.
    pub fn center_prompt(&self, prompt: &mut PromptMeans) {
        for (layer, act) in prompt.iter_mut() {
            self.center(*layer, act);
        }
    }
}

/// Options for [`extract_caa`].
#[derive(Debug, Clone, Default)]
pub struct CaaOptions {
    /// Subtract the global per-layer mean before diffing (A2). When
    /// [`CaaOptions::calibration`] is `None`, the mean of the pair set
    /// itself is used (self-calibration).
    pub mean_center: bool,
    /// Explicit calibration means; preferred over self-calibration when
    /// neutral prompts are available.
    pub calibration: Option<CalibrationMeans>,
    /// L2-normalize each layer's direction after extraction. Off by
    /// default so [`CaaOptions`] stays `Default`-pure CAA; normalization is
    /// usually applied later via [`SteeringVector::normalize_layer`].
    pub normalize: bool,
}

/// Extract a [`SteeringVector`] from many positive/negative activation
/// pairs (A1), optionally mean-centered first (A2).
///
/// Each element of `pairs` is `(positive_prompt_means, negative_prompt_means)`
/// as produced by running both sides of a [`PromptPair`] through a hooked
/// model ([`super::hook::RecordingHook::mean_per_layer`]). A pair missing a
/// layer skips that layer (consistent per-layer coverage across pairs is not
/// required); a layer covered by no pair is absent from the result.
///
/// # Errors
///
/// [`SteeringError::InvalidInput`] when `pairs` is empty, any layer's
/// positive/negative widths disagree, or a zero-norm direction would need
/// normalization.
pub fn extract_caa(
    pairs: &[PromptActivations],
    options: &CaaOptions,
) -> Result<SteeringVector, SteeringError> {
    if pairs.is_empty() {
        return Err(SteeringError::InvalidInput(
            "CAA extraction needs at least one prompt pair".into(),
        ));
    }

    let hidden_size = infer_hidden_size(pairs)?;
    // Per-layer accumulators: sum of diffs, and (when self-calibrating)
    // sums/counts over every activation seen at that layer.
    let mut diff_sums: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut pair_counts: BTreeMap<usize, usize> = BTreeMap::new();

    let calibration = if options.mean_center && options.calibration.is_none() {
        Some(build_self_calibration(pairs))
    } else {
        options.calibration.clone()
    };

    for (pos, neg) in pairs {
        accumulate_pair(
            pos,
            neg,
            calibration.as_ref(),
            &mut diff_sums,
            &mut pair_counts,
        );
    }

    let mut vector = SteeringVector::new(hidden_size);
    for (layer, diff_sum) in diff_sums {
        let n = pair_counts[&layer];
        let mut direction: Vec<f32> =
            diff_sum.into_iter().map(|s| (s / n as f64) as f32).collect();
        if options.normalize {
            let norm = direction.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm <= f32::EPSILON {
                return Err(SteeringError::InvalidInput(format!(
                    "layer {layer} produced a zero-norm direction; cannot normalize"
                )));
            }
            for x in direction.iter_mut() {
                *x /= norm;
            }
        }
        vector.insert_layer(layer, direction)?;
    }
    Ok(vector)
}

/// All pairs must present a consistent hidden width; take the first.
fn infer_hidden_size(pairs: &[PromptActivations]) -> Result<usize, SteeringError> {
    for (pos, neg) in pairs {
        if let Some((_, act)) = pos.iter().next() {
            return Ok(act.len());
        }
        if let Some((_, act)) = neg.iter().next() {
            return Ok(act.len());
        }
    }
    Err(SteeringError::InvalidInput(
        "prompt pairs contain no captured activations".into(),
    ))
}

/// Accumulate the mean-difference for one pair, centering first when asked.
fn accumulate_pair(
    pos: &PromptMeans,
    neg: &PromptMeans,
    calibration: Option<&CalibrationMeans>,
    diff_sums: &mut BTreeMap<usize, Vec<f64>>,
    pair_counts: &mut BTreeMap<usize, usize>,
) {
    // Center copies, never the caller's data.
    let mut centered_pos = pos.clone();
    let mut centered_neg = neg.clone();
    if let Some(cal) = calibration {
        cal.center_prompt(&mut centered_pos);
        cal.center_prompt(&mut centered_neg);
    }
    for (layer, pos_act) in &centered_pos {
        let Some(neg_act) = centered_neg.get(layer) else {
            continue;
        };
        if pos_act.len() != neg_act.len() {
            continue;
        }
        let entry = diff_sums
            .entry(*layer)
            .or_insert_with(|| vec![0.0; pos_act.len()]);
        if entry.len() != pos_act.len() {
            continue;
        }
        for (s, (p, n)) in entry.iter_mut().zip(pos_act.iter().zip(neg_act)) {
            *s += f64::from(*p - *n);
        }
        *pair_counts.entry(*layer).or_default() += 1;
    }
}

/// Global per-layer means over the pair set itself (self-calibration):
/// both sides of every pair count as calibration data.
fn build_self_calibration(pairs: &[PromptActivations]) -> CalibrationMeans {
    let mut recordings: Vec<PromptMeans> = Vec::with_capacity(pairs.len() * 2);
    for (pos, neg) in pairs {
        recordings.push(pos.clone());
        recordings.push(neg.clone());
    }
    CalibrationMeans::from_recordings(&recordings)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::steering::hook::{ActivationHook, PromptMeans, RecordingHook};

    const HIDDEN: usize = 4;
    const LAYERS: [usize; 2] = [3, 9];
    /// Deterministic zero-sum noise per pair, per dimension.
    const NOISE: [[f32; HIDDEN]; 3] = [
        [0.25, -0.5, 0.125, 0.0],
        [-0.25, 0.5, -0.125, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ];
    fn base() -> Vec<f32> {
        vec![1.0, -2.0, 0.5, 3.0]
    }
    fn trait_dir() -> Vec<f32> {
        vec![0.5, 0.0, -0.25, 1.0]
    }
    /// Per-layer trait-direction scale (layer 9 opposes layer 3).
    fn scale(layer: usize) -> f32 {
        if layer == LAYERS[0] { 1.0 } else { -2.0 }
    }

    /// Positive = base + scale*trait + noise_i, negative = base − scale*trait
    /// + noise_i. Same noise on both sides of a pair, zero-sum across pairs,
    /// so CAA recovers exactly mean_i(2 * scale * trait).
    fn fixture(n_pairs: usize) -> Vec<PromptActivations> {
        (0..n_pairs)
            .map(|i| {
                let noise = NOISE[i % NOISE.len()];
                let mut pos = PromptMeans::new();
                let mut neg = PromptMeans::new();
                for &layer in &LAYERS {
                    let s = scale(layer);
                    let pos_v: Vec<f32> = (0..HIDDEN)
                        .map(|j| base()[j] + s * trait_dir()[j] + noise[j])
                        .collect();
                    let neg_v: Vec<f32> = (0..HIDDEN)
                        .map(|j| base()[j] - s * trait_dir()[j] + noise[j])
                        .collect();
                    pos.insert(layer, pos_v);
                    neg.insert(layer, neg_v);
                }
                (pos, neg)
            })
            .collect()
    }

    #[test]
    fn caa_recovers_mean_difference_per_layer() {
        let pairs = fixture(3);
        let v = extract_caa(&pairs, &CaaOptions::default()).unwrap();
        assert_eq!(v.hidden_size, HIDDEN);
        assert_eq!(v.layer_count(), 2);
        let expected = |layer: usize| -> Vec<f32> {
            trait_dir().iter().map(|t| 2.0 * scale(layer) * t).collect()
        };
        assert_eq!(v.get(3).unwrap(), &expected(3)[..]);
        assert_eq!(v.get(9).unwrap(), &expected(9)[..]);
    }

    #[test]
    fn caa_missing_layer_in_one_pair_skips_that_pair_for_that_layer() {
        let pairs = fixture(3);
        let mut degraded = pairs.clone();
        degraded[0].0.remove(&9);
        let v = extract_caa(&degraded, &CaaOptions::default()).unwrap();
        // Layer 3 keeps full coverage (all 3 pairs) and is unchanged…
        let full = extract_caa(&pairs, &CaaOptions::default()).unwrap();
        assert_eq!(v.get(3).unwrap(), full.get(3).unwrap());
        // …layer 9 still extracts from the remaining 2 pairs.
        assert!(v.get(9).is_some());
    }

    #[test]
    fn external_calibration_removes_constant_shift() {
        let pairs = fixture(2);
        let shift = 100.0;
        let shifted: Vec<PromptActivations> = pairs
            .iter()
            .map(|(pos, neg)| {
                (
                    pos.iter()
                        .map(|(&l, a)| (l, a.iter().map(|x| x + shift).collect()))
                        .collect(),
                    neg.iter()
                        .map(|(&l, a)| (l, a.iter().map(|x| x + shift).collect()))
                        .collect(),
                )
            })
            .collect();

        // Calibration measured on neutral data (a real calibration run).
        let neutral = LAYERS
            .iter()
            .map(|&l| (l, base().iter().map(|b| b + shift).collect::<Vec<f32>>()))
            .collect::<PromptMeans>();
        let calibration = CalibrationMeans::from_recordings(&[neutral.clone(), neutral]);

        let unshifted = extract_caa(&pairs, &CaaOptions::default()).unwrap();
        let centered = extract_caa(
            &shifted,
            &CaaOptions {
                mean_center: true,
                calibration: Some(calibration.clone()),
                ..CaaOptions::default()
            },
        )
        .unwrap();
        // Centering exactly removes the constant shift: the direction
        // recovered from shifted data matches the unshifted direction.
        assert_eq!(centered.get(3).unwrap(), unshifted.get(3).unwrap());
        assert_eq!(centered.get(9).unwrap(), unshifted.get(9).unwrap());

        // And per-unit: centering a shifted activation yields the original.
        let mut probe = shifted[0].0.get(&3).unwrap().clone();
        calibration.center(3, &mut probe);
        // Centering subtracts the calibration mean, so what remains is the
        // trait component plus this pair's noise — no constant shift.
        let expected: Vec<f32> = (0..HIDDEN)
            .map(|j| scale(3) * trait_dir()[j] + NOISE[0][j])
            .collect();
        assert_eq!(probe, expected);
    }

    #[test]
    fn self_calibration_without_explicit_data_matches_plain_diff() {
        let pairs = fixture(2);
        let shift = 7.5;
        let shifted: Vec<PromptActivations> = pairs
            .iter()
            .map(|(pos, neg)| {
                (
                    pos.iter()
                        .map(|(&l, a)| (l, a.iter().map(|x| x + shift).collect()))
                        .collect(),
                    neg.iter()
                        .map(|(&l, a)| (l, a.iter().map(|x| x + shift).collect()))
                        .collect(),
                )
            })
            .collect();
        let baseline = extract_caa(&pairs, &CaaOptions::default()).unwrap();
        let centered = extract_caa(
            &shifted,
            &CaaOptions {
                mean_center: true,
                calibration: None,
                ..CaaOptions::default()
            },
        )
        .unwrap();
        // A constant shift cancels in the plain diff; centering must not
        // change the recovered direction either way.
        assert_eq!(centered.get(3).unwrap(), baseline.get(3).unwrap());
        assert_eq!(centered.get(9).unwrap(), baseline.get(9).unwrap());
    }

    #[test]
    fn caa_normalizes_directions_when_asked() {
        let pairs = fixture(1);
        let v = extract_caa(
            &pairs,
            &CaaOptions {
                normalize: true,
                ..CaaOptions::default()
            },
        )
        .unwrap();
        let n = v.norm(3).unwrap();
        assert!((n - 1.0).abs() < 1e-5, "norm {n}");
    }

    #[test]
    fn caa_rejects_empty_pair_set() {
        let err = extract_caa(&[], &CaaOptions::default()).unwrap_err();
        assert!(matches!(err, SteeringError::InvalidInput(_)), "got {err}");
    }

    #[test]
    fn calibration_means_average_recordings() {
        let mut a = PromptMeans::new();
        let mut b = PromptMeans::new();
        a.insert(0, vec![1.0, 3.0]);
        b.insert(0, vec![3.0, 5.0]);
        let cal = CalibrationMeans::from_recordings(&[a, b]);
        assert_eq!(cal.means.get(&0), Some(&vec![2.0, 4.0]));
    }

    #[test]
    fn calibration_centering_is_noop_for_unknown_layer() {
        let mut act = vec![1.0, 2.0];
        CalibrationMeans::default().center(42, &mut act);
        assert_eq!(act, vec![1.0, 2.0]);
    }

    /// End-to-end through the hook: two synthetic "prompt runs" recorded via
    /// [`RecordingHook`] feed CAA extraction, closing the A1 loop.
    #[test]
    fn recording_hook_feeds_caa_extraction() {
        let mut pos_hook = RecordingHook::new();
        pos_hook.on_activation(1, &[2.0, 0.0]);
        pos_hook.on_activation(1, &[4.0, 0.0]); // mean 3.0
        let mut neg_hook = RecordingHook::new();
        neg_hook.on_activation(1, &[0.0, 0.0]);
        neg_hook.on_activation(1, &[2.0, 0.0]); // mean 1.0
        let pairs = vec![(pos_hook.mean_per_layer(), neg_hook.mean_per_layer())];
        let v = extract_caa(&pairs, &CaaOptions::default()).unwrap();
        assert_eq!(v.get(1), Some(&[2.0, 0.0][..]));
    }
}
