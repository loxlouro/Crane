//! Intervention application — B3.
//!
//! Two steering modes, applied to a hidden-state row `h` with strength `a`:
//!
//! - [`SteeringMode::Additive`]: `h <- h + a*v` — the classic control-vector
//!   push.
//! - [`SteeringMode::Projection`]: `h <- h - a*(h·d)d` (with `d = v/‖v‖`) —
//!   instead of adding a direction, *remove* the hidden state's component
//!   along the trait direction (e.g. scrub a refusal direction). `a = 1`
//!   removes the component entirely; `a < 1` attenuates it.

use std::sync::Arc;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::vector::SteeringVector;
use super::SteeringError;

/// How a steering direction modifies a hidden state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteeringMode {
    /// `h <- h + a*v`.
    #[default]
    Additive,
    /// `h <- h - a*(h·d)d`, `d = v/‖v‖`.
    Projection,
}

impl SteeringMode {
    /// Parse a mode name; used by the serving API (`"additive"` /
    /// `"projection"`). Unknown names fall back to [`SteeringMode::default`].
    #[must_use]
    pub fn parse(name: Option<&str>) -> Self {
        match name {
            Some("projection") => Self::Projection,
            _ => Self::Additive,
        }
    }
}

/// Apply `vector` to hidden-state row `h` in place with strength `strength`.
///
/// For [`SteeringMode::Projection`] the *normalized* vector is used
/// (`d = v/‖v‖`), so strength is the fraction of the parallel component
/// removed, independent of the vector's magnitude.
///
/// # Errors
///
/// [`SteeringError::DimensionMismatch`] when `h` and `vector` widths differ;
/// [`SteeringError::InvalidInput`] for a zero-norm vector in projection mode
/// (no direction to project onto).
pub fn apply_hidden_state(
    h: &mut [f32],
    vector: &[f32],
    strength: f32,
    mode: SteeringMode,
) -> Result<(), SteeringError> {
    if h.len() != vector.len() {
        return Err(SteeringError::DimensionMismatch {
            expected: h.len(),
            got: vector.len(),
            context: "apply_hidden_state",
        });
    }
    match mode {
        SteeringMode::Additive => {
            for (hi, vi) in h.iter_mut().zip(vector) {
                *hi += strength * vi;
            }
            Ok(())
        },
        SteeringMode::Projection => {
            let norm_sq: f32 = vector.iter().map(|v| v * v).sum();
            if norm_sq <= f32::EPSILON {
                return Err(SteeringError::InvalidInput(
                    "projection steering requires a non-zero direction".into(),
                ));
            }
            let d = vector;
            let coeff: f32 = h.iter().zip(d).map(|(hi, di)| hi * di).sum::<f32>() / norm_sq;
            for (hi, di) in h.iter_mut().zip(d) {
                *hi -= strength * coeff * di;
            }
            Ok(())
        },
    }
}

/// A loaded steering vector bound to a mode and per-layer strengths — the
/// request-local unit the serving layer holds (E1). `Arc`-shared and
/// immutable, so concurrent requests each carry their own `Option<Arc<_>>`
/// with no global state to mutate.
#[derive(Debug, Clone)]
pub struct SteeringApplier {
    vector: Arc<SteeringVector>,
    mode: SteeringMode,
    /// Default strength `a` for layers without an override.
    strength: f32,
    /// Per-layer strength overrides (`a` for that layer only).
    layer_strengths: BTreeMap<usize, f32>,
}

impl SteeringApplier {
    /// Bind a vector with a uniform strength.
    #[must_use]
    pub fn new(vector: Arc<SteeringVector>, mode: SteeringMode, strength: f32) -> Self {
        Self {
            vector,
            mode,
            strength,
            layer_strengths: BTreeMap::new(),
        }
    }

    /// Override the strength for one layer.
    #[must_use]
    pub fn with_layer_strength(mut self, layer: usize, strength: f32) -> Self {
        self.layer_strengths.insert(layer, strength);
        self
    }

    /// Effective strength for `layer` (override or default).
    #[must_use]
    pub fn strength_for(&self, layer: usize) -> f32 {
        self.layer_strengths.get(&layer).copied().unwrap_or(self.strength)
    }

    /// Steer `h` in place at `layer`. Layers the vector does not cover are
    /// a no-op returning `Ok(false)` — a vector file may legitimately
    /// target a subset of the model's layers.
    ///
    /// # Errors
    ///
    /// Propagates [`apply_hidden_state`] errors (dimension mismatch,
    /// zero-norm direction in projection mode).
    pub fn apply_layer(&self, layer: usize, h: &mut [f32]) -> Result<bool, SteeringError> {
        let Some(vector) = self.vector.get(layer) else {
            return Ok(false);
        };
        apply_hidden_state(h, vector, self.strength_for(layer), self.mode)?;
        Ok(true)
    }

    /// The bound vector.
    #[must_use]
    pub fn vector(&self) -> &SteeringVector {
        &self.vector
    }

    /// The bound mode.
    #[must_use]
    pub fn mode(&self) -> SteeringMode {
        self.mode
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-5, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn additive_scales_and_accumulates() {
        let mut h = vec![1.0, 2.0, 3.0];
        apply_hidden_state(&mut h, &[0.5, -1.0, 2.0], 2.0, SteeringMode::Additive).unwrap();
        approx_eq(&h, &[2.0, 0.0, 7.0]);
    }

    #[test]
    fn additive_zero_strength_is_identity() {
        let mut h = vec![1.0, 2.0];
        apply_hidden_state(&mut h, &[5.0, 5.0], 0.0, SteeringMode::Additive).unwrap();
        approx_eq(&h, &[1.0, 2.0]);
    }

    #[test]
    fn projection_removes_parallel_component_entirely_at_strength_one() {
        // h = [3, 4]; direction d = [1, 0]; h·d = 3 → h - 3d = [0, 4].
        let mut h = vec![3.0, 4.0];
        apply_hidden_state(&mut h, &[7.0, 0.0], 1.0, SteeringMode::Projection).unwrap();
        approx_eq(&h, &[0.0, 4.0]);
    }

    #[test]
    fn projection_preserves_orthogonal_component() {
        // 45° direction; h parallel to it must collapse to zero.
        let mut h = vec![1.0, 1.0];
        apply_hidden_state(&mut h, &[2.0, 2.0], 1.0, SteeringMode::Projection).unwrap();
        approx_eq(&h, &[0.0, 0.0]);
    }

    #[test]
    fn projection_is_direction_magnitude_independent() {
        // Same direction, wildly different vector magnitudes: the
        // normalized projection gives identical results.
        let h0 = vec![3.0, 4.0];
        let mut a = h0.clone();
        let mut b = h0.clone();
        apply_hidden_state(&mut a, &[1.0, 0.0], 1.0, SteeringMode::Projection).unwrap();
        apply_hidden_state(&mut b, &[1000.0, 0.0], 1.0, SteeringMode::Projection).unwrap();
        approx_eq(&a, &b);
    }

    #[test]
    fn projection_partial_strength_attenuates() {
        // h = [3, 4], d = [1, 0], a = 0.5 → [1.5, 4].
        let mut h = vec![3.0, 4.0];
        apply_hidden_state(&mut h, &[1.0, 0.0], 0.5, SteeringMode::Projection).unwrap();
        approx_eq(&h, &[1.5, 4.0]);
    }

    #[test]
    fn projection_rejects_zero_direction() {
        let mut h = vec![1.0, 2.0];
        let err =
            apply_hidden_state(&mut h, &[0.0, 0.0], 1.0, SteeringMode::Projection).unwrap_err();
        assert!(matches!(err, SteeringError::InvalidInput(_)), "got {err}");
    }

    #[test]
    fn dimension_mismatch_is_reported() {
        let mut h = vec![1.0, 2.0];
        let err =
            apply_hidden_state(&mut h, &[1.0, 2.0, 3.0], 1.0, SteeringMode::Additive).unwrap_err();
        assert_eq!(
            err,
            SteeringError::DimensionMismatch {
                expected: 2,
                got: 3,
                context: "apply_hidden_state",
            }
        );
    }

    #[test]
    fn applier_uses_per_layer_strength_overrides() {
        let mut v = SteeringVector::new(2);
        v.insert_layer(0, vec![1.0, 0.0]).unwrap();
        v.insert_layer(1, vec![1.0, 0.0]).unwrap();
        let applier = SteeringApplier::new(Arc::new(v), SteeringMode::Additive, 1.0)
            .with_layer_strength(1, 10.0);
        assert_eq!(applier.strength_for(0), 1.0);
        assert_eq!(applier.strength_for(1), 10.0);
        assert_eq!(applier.strength_for(2), 1.0); // fallback, not present

        let mut h0 = vec![1.0, 1.0];
        let mut h1 = vec![1.0, 1.0];
        assert!(applier.apply_layer(0, &mut h0).unwrap());
        assert!(applier.apply_layer(1, &mut h1).unwrap());
        approx_eq(&h0, &[2.0, 1.0]);
        approx_eq(&h1, &[11.0, 1.0]);
    }

    #[test]
    fn applier_uncovered_layer_is_noop() {
        let mut v = SteeringVector::new(2);
        v.insert_layer(4, vec![1.0, 1.0]).unwrap();
        let applier = SteeringApplier::new(Arc::new(v), SteeringMode::Additive, 1.0);
        let mut h = vec![1.0, 1.0];
        assert!(!applier.apply_layer(0, &mut h).unwrap());
        approx_eq(&h, &[1.0, 1.0]);
    }

    #[test]
    fn applier_projection_mode() {
        let mut v = SteeringVector::new(2);
        v.insert_layer(0, vec![1.0, 0.0]).unwrap();
        let applier = SteeringApplier::new(Arc::new(v), SteeringMode::Projection, 1.0);
        let mut h = vec![5.0, 7.0];
        assert!(applier.apply_layer(0, &mut h).unwrap());
        approx_eq(&h, &[0.0, 7.0]);
    }

    #[test]
    fn mode_parse_falls_back_to_additive() {
        assert_eq!(SteeringMode::parse(Some("projection")), SteeringMode::Projection);
        assert_eq!(SteeringMode::parse(Some("additive")), SteeringMode::Additive);
        assert_eq!(SteeringMode::parse(Some("bogus")), SteeringMode::Additive);
        assert_eq!(SteeringMode::parse(None), SteeringMode::Additive);
    }
}
