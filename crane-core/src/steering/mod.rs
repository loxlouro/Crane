//! Activation steering (UCVG-inspired control vectors).
//!
//! First slice of the UCVG-inspired steering plan
//! (see `P:\AI\crane-cuda13-port-plan.md`, items A1 / A2 / B3 / E1):
//!
//! - [`vector::SteeringVector`] — per-layer `f32` direction vectors
//!   (layer index → vector), with a documented JSON save/load format.
//! - [`caa`] — Contrastive Activation Addition (CAA) extraction: build a
//!   trait vector from *many* positive/negative prompt pairs as the mean of
//!   per-pair differences, with optional mean-centering on calibration
//!   activations (A2) before diffing.
//! - [`hook::ActivationHook`] — the capture interface a later session can
//!   wire into transformer blocks, plus a trivial [`hook::RecordingHook`].
//! - [`apply`] — intervention application in additive
//!   (`h <- h + a*v`) and projection (`h <- h - a*(h·d)d`) modes (B3).
//!
//! Everything here is plain `f32` math: no backend feature (CUDA/Metal/…)
//! is required, and all logic is exercised by CPU unit tests.

pub mod apply;
pub mod caa;
pub mod hook;
pub mod vector;

pub use apply::{apply_hidden_state, SteeringApplier, SteeringMode};
pub use caa::{extract_caa, CalibrationMeans, CaaOptions, PromptActivations, PromptPair};
pub use hook::{ActivationHook, RecordingHook};
pub use vector::{SteeringVector, FORMAT_TAG};

/// Errors raised by the steering module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SteeringError {
    /// An activation or vector had the wrong width for the context.
    DimensionMismatch {
        expected: usize,
        got: usize,
        context: &'static str,
    },
    /// Input was structurally valid but semantically unusable (empty
    /// extraction set, zero-norm vector in projection mode, …).
    InvalidInput(String),
    /// A saved vector file could not be parsed or failed validation.
    Format(String),
}

impl std::fmt::Display for SteeringError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DimensionMismatch {
                expected,
                got,
                context,
            } => write!(
                f,
                "steering {context}: expected dimension {expected}, got {got}"
            ),
            Self::InvalidInput(msg) => write!(f, "steering: {msg}"),
            Self::Format(msg) => write!(f, "steering vector file: {msg}"),
        }
    }
}

impl std::error::Error for SteeringError {}
