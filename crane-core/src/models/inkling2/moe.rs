// SPDX-License-Identifier: MIT

//! Inkling2's MoE router and its bridge to the packed expert dispatch.
//!
//! Inkling2 differs from Crane's built-in softmax router: expert scores are
//! sigmoids, only the selected top-k are renormalized, and the result is
//! multiplied by `route_scale` (8.0 in the released checkpoint). Routing is
//! computed here and handed to `SparseMoeBlock::forward_with_routing`, which
//! reuses the existing packed/quantized expert dispatch unchanged.

use candle_core::{D, DType, Result, Tensor, bail};

use super::config::Inkling2Config;
use crate::models::modules::moe::SparseMoeBlock;

/// Sigmoid scores -> descending top-k -> normalize the selected scores ->
/// multiply by `route_scale`.
///
/// `logits` must be `(num_tokens, num_experts)` in F32. Returns `topk_ids`
/// (`U32`) and `topk_weights` (`F32`), both `(num_tokens, top_k)`; each token's
/// weights sum to `route_scale`.
///
/// # Errors
///
/// Returns an error for a non-2D/non-F32 `logits`, a `top_k` outside
/// `1..=num_experts`, or a non-finite `route_scale`.
pub fn sigmoid_topk_routing(
    logits: &Tensor,
    top_k: usize,
    route_scale: f64,
) -> Result<(Tensor, Tensor)> {
    if logits.rank() != 2 {
        bail!(
            "sigmoid_topk_routing expects a 2D (tokens, experts) tensor, got rank {}",
            logits.rank()
        );
    }
    if logits.dtype() != DType::F32 {
        bail!(
            "sigmoid_topk_routing expects F32 logits, got {:?}",
            logits.dtype()
        );
    }
    let n_experts = logits.dim(1)?;
    if top_k == 0 || top_k > n_experts {
        bail!("sigmoid_topk_routing: top_k {top_k} must be in 1..={n_experts}");
    }
    if !route_scale.is_finite() {
        bail!("sigmoid_topk_routing: route_scale must be finite, got {route_scale}");
    }

    let probs = candle_nn::ops::sigmoid(logits)?;
    let topk_ids = probs
        .arg_sort_last_dim(false)?
        .narrow(D::Minus1, 0, top_k)?
        .contiguous()?;
    let selected = probs.gather(&topk_ids, D::Minus1)?;
    let total = selected.sum_keepdim(D::Minus1)?;
    let topk_weights = (selected.broadcast_div(&total)? * route_scale)?;
    Ok((topk_ids, topk_weights))
}

/// An Inkling2 MoE layer: its own sigmoid router plus a packed expert block.
///
/// The block's built-in router is unused; the expert weights (packed k-quants,
/// i-quants, or per-expert tensors) and their offload placement are reused
/// through [`SparseMoeBlock::forward_with_routing`].
pub struct Inkling2Moe {
    gate: Tensor,
    top_k: usize,
    route_scale: f64,
    experts: SparseMoeBlock,
}

impl Inkling2Moe {
    /// Build a layer from a `(num_experts, hidden)` F32 router weight and an
    /// already-loaded expert block.
    ///
    /// # Errors
    ///
    /// Returns an error if `gate` is not a 2D F32 tensor, if its expert count
    /// differs from the block's, or if `top_k`/`route_scale` are invalid.
    pub fn new(
        gate: Tensor,
        experts: SparseMoeBlock,
        top_k: usize,
        route_scale: f64,
    ) -> Result<Self> {
        if gate.rank() != 2 || gate.dtype() != DType::F32 {
            bail!(
                "Inkling2 router weight must be a 2D F32 tensor, got {:?} {:?}",
                gate.dtype(),
                gate.dims()
            );
        }
        let n_experts = gate.dim(0)?;
        if top_k == 0 || top_k > n_experts {
            bail!("Inkling2 top_k {top_k} must be in 1..={n_experts}");
        }
        if !route_scale.is_finite() {
            bail!("Inkling2 route_scale must be finite, got {route_scale}");
        }
        Ok(Self {
            gate,
            top_k,
            route_scale,
            experts,
        })
    }

    /// Take `num_experts_per_tok` and `route_scale` from a parsed config.
    pub fn from_config(
        cfg: &Inkling2Config,
        gate: Tensor,
        experts: SparseMoeBlock,
    ) -> Result<Self> {
        Self::new(gate, experts, cfg.num_experts_per_tok, cfg.route_scale)
    }

    /// Router logits `(num_tokens, num_experts)` for a `(num_tokens, hidden)`
    /// (or any shape ending in `hidden`) F32-convertible input.
    ///
    /// # Errors
    ///
    /// Returns an error if the last dimension differs from the router width
    /// or the matmul fails.
    pub fn router_logits(&self, xs: &Tensor) -> Result<Tensor> {
        let hidden = self.gate.dim(1)?;
        if xs.dim(D::Minus1)? != hidden {
            bail!(
                "Inkling2 router expects hidden {hidden}, got {:?}",
                xs.dims()
            );
        }
        let flat = xs.to_dtype(DType::F32)?.reshape(((), hidden))?;
        flat.matmul(&self.gate.t()?)
    }

    /// Compute `(topk_ids, topk_weights)` for a flattened token batch.
    pub fn route(&self, xs: &Tensor) -> Result<(Tensor, Tensor)> {
        let logits = self.router_logits(xs)?;
        sigmoid_topk_routing(&logits, self.top_k, self.route_scale)
    }

    /// Route `xs` and run the selected experts through the packed dispatch.
    /// The output has the same shape as `xs`.
    ///
    /// # Errors
    ///
    /// Returns an error if routing or expert dispatch fails.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let hidden = self.gate.dim(1)?;
        let flat = xs.to_dtype(DType::F32)?.reshape(((), hidden))?;
        let (topk_ids, topk_weights) = self.route(&flat)?;
        self.experts
            .forward_with_routing(&flat, &topk_ids, &topk_weights)?
            .reshape(xs.dims())
    }

    #[must_use]
    pub fn experts(&self) -> &SparseMoeBlock {
        &self.experts
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{Device, Tensor};
    use candle_nn::VarBuilder;

    use super::*;
    use crate::models::modules::moe::{MoeConfig, SparseMoeBlock};

    fn small_cfg() -> Inkling2Config {
        Inkling2Config::from_json(
            r#"{
                "model_type": "inkling2_loop_text",
                "vocab_size": 512, "vocab_size_unpadded": 512,
                "hidden_size": 4, "num_hidden_layers": 6,
                "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 8,
                "sconv_kernel_size": 4, "sliding_window": 16,
                "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 4,
                "route_scale": 8.0,
                "loop_start": 2, "loop_end": 4, "num_passes": 2, "gate_rank": 8,
                "local_layer_ids": [0, 1, 2, 3, 4, 5]
            }"#,
        )
        .unwrap()
    }

    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(&x, &y)| (x - y).abs() <= tol * (1.0 + x.abs().max(y.abs())))
    }

    #[test]
    fn sigmoid_routing_matches_hand_computed_weights() {
        let logits = Tensor::from_vec(vec![2.0f32, 1.0, 0.0, -1.0], (1, 4), &Device::Cpu).unwrap();
        let (ids, weights) = sigmoid_topk_routing(&logits, 2, 8.0).unwrap();
        assert_eq!(ids.dims(), &[1, 2]);
        assert_eq!(weights.dims(), &[1, 2]);
        assert_eq!(ids.to_vec2::<u32>().unwrap(), vec![vec![0, 1]]);
        let p0 = 1.0 / (1.0 + (-2.0f32).exp());
        let p1 = 1.0 / (1.0 + (-1.0f32).exp());
        let sum = p0 + p1;
        let expected = [p0 / sum * 8.0, p1 / sum * 8.0];
        assert!(close(
            &weights.to_vec2::<f32>().unwrap()[0],
            &expected,
            1e-5
        ));
    }

    #[test]
    fn routing_weights_sum_to_route_scale() {
        let logits = Tensor::from_vec(
            vec![3.0f32, -3.0, 0.5, 2.0, -1.0, 0.0, 4.0, -4.0],
            (2, 4),
            &Device::Cpu,
        )
        .unwrap();
        let (_, weights) = sigmoid_topk_routing(&logits, 3, 8.0).unwrap();
        let rows = weights.to_vec2::<f32>().unwrap();
        for row in rows {
            assert!(close(&[row.iter().sum::<f32>()], &[8.0], 1e-5));
        }
        let (ids_one, weights_one) = sigmoid_topk_routing(&logits, 1, 8.0).unwrap();
        assert!(
            ids_one
                .to_vec2::<u32>()
                .unwrap()
                .iter()
                .all(|row| row.len() == 1)
        );
        assert!(
            weights_one
                .to_vec2::<f32>()
                .unwrap()
                .iter()
                .flatten()
                .all(|&w| (w - 8.0).abs() < 1e-5)
        );
    }

    #[test]
    fn routing_rejects_invalid_inputs() {
        let logits = Tensor::from_vec(vec![1.0f32, 2.0], (2,), &Device::Cpu).unwrap();
        assert!(
            sigmoid_topk_routing(&logits, 1, 8.0)
                .unwrap_err()
                .to_string()
                .contains("2D")
        );
        let logits = Tensor::from_vec(vec![1.0f32, 2.0], (1, 2), &Device::Cpu).unwrap();
        assert!(
            sigmoid_topk_routing(&logits, 0, 8.0)
                .unwrap_err()
                .to_string()
                .contains("1..=2")
        );
        assert!(sigmoid_topk_routing(&logits, 3, 8.0).is_err());
        assert!(sigmoid_topk_routing(&logits, 1, f64::NAN).is_err());
        let f16 = logits.to_dtype(DType::F16).unwrap();
        assert!(
            sigmoid_topk_routing(&f16, 1, 8.0)
                .unwrap_err()
                .to_string()
                .contains("F32")
        );
    }

    fn packed_block(hidden: usize, inter: usize, n_experts: usize, top_k: usize) -> SparseMoeBlock {
        let gate_data: Vec<f32> = (0..n_experts * hidden)
            .map(|i| ((i as f32 + 1.0) * 0.31).sin())
            .collect();
        let gate = Tensor::from_vec(gate_data, (n_experts, hidden), &Device::Cpu).unwrap();
        let gate_up: Vec<f32> = (0..n_experts * 2 * inter * hidden)
            .map(|i| ((i as f32 + 1.0) * 0.17).sin() * 0.5)
            .collect();
        let down: Vec<f32> = (0..n_experts * hidden * inter)
            .map(|i| ((i as f32 + 1.0) * 0.11).cos() * 0.5)
            .collect();
        let gate_up =
            Tensor::from_vec(gate_up, (n_experts, 2 * inter, hidden), &Device::Cpu).unwrap();
        let down = Tensor::from_vec(down, (n_experts, hidden, inter), &Device::Cpu).unwrap();
        SparseMoeBlock::new_packed(
            0,
            gate,
            Arc::new(QTensor::quantize(&gate_up, GgmlDType::F32).unwrap()),
            Arc::new(QTensor::quantize(&down, GgmlDType::F32).unwrap()),
            n_experts,
            top_k,
            &Device::Cpu,
        )
        .unwrap()
    }

    fn dense_expert(
        gate_up: &[f32],
        down: &[f32],
        row: usize,
        hidden: usize,
        inter: usize,
        token_xs: &[f32],
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; hidden];
        for j in 0..inter {
            let gate: f32 = (0..hidden)
                .map(|c| gate_up[row * 2 * inter * hidden + j * hidden + c] * token_xs[c])
                .sum();
            let up: f32 = (0..hidden)
                .map(|c| gate_up[row * 2 * inter * hidden + (inter + j) * hidden + c] * token_xs[c])
                .sum();
            let silu = gate / (1.0 + (-gate).exp());
            let h = silu * up;
            for c in 0..hidden {
                out[c] += down[row * hidden * inter + c * inter + j] * h;
            }
        }
        out
    }

    #[test]
    fn forward_through_packed_experts_matches_scalar_reference() {
        let (hidden, inter, n_experts, top_k, tokens) = (4, 4, 4, 2, 3);
        let cfg = small_cfg();
        let block = packed_block(hidden, inter, n_experts, top_k);
        let xs: Vec<f32> = (0..tokens * hidden)
            .map(|i| ((i as f32 + 1.0) * 0.23).sin())
            .collect();
        let xs_t = Tensor::from_vec(xs.clone(), (tokens, hidden), &Device::Cpu).unwrap();
        let gate_up: Vec<f32> = (0..n_experts * 2 * inter * hidden)
            .map(|i| ((i as f32 + 1.0) * 0.17).sin() * 0.5)
            .collect();
        let down: Vec<f32> = (0..n_experts * hidden * inter)
            .map(|i| ((i as f32 + 1.0) * 0.11).cos() * 0.5)
            .collect();

        let gate: Vec<f32> = (0..n_experts * hidden)
            .map(|i| ((i as f32 + 1.0) * 0.31).sin())
            .collect();
        let moe = Inkling2Moe::from_config(
            &cfg,
            Tensor::from_vec(gate.clone(), (n_experts, hidden), &Device::Cpu).unwrap(),
            block,
        )
        .unwrap();
        let out = moe.forward(&xs_t).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(out.len(), tokens);

        for t in 0..tokens {
            let mut logits = vec![0.0f32; n_experts];
            for e in 0..n_experts {
                for c in 0..hidden {
                    logits[e] += xs[t * hidden + c] * gate[e * hidden + c];
                }
            }
            let mut scored: Vec<(usize, f32)> = logits
                .iter()
                .enumerate()
                .map(|(e, &l)| (e, 1.0 / (1.0 + (-l).exp())))
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            scored.truncate(top_k);
            let total: f32 = scored.iter().map(|(_, p)| p).sum();
            let mut expected = vec![0.0f32; hidden];
            for &(e, p) in &scored {
                let w = p / total * cfg.route_scale as f32;
                let expert_out = dense_expert(
                    &gate_up,
                    &down,
                    e,
                    hidden,
                    inter,
                    &xs[t * hidden..(t + 1) * hidden],
                );
                for c in 0..hidden {
                    expected[c] += w * expert_out[c];
                }
            }
            assert!(
                close(&out[t], &expected, 1e-4),
                "token {t}: got {:?}, expected {expected:?}",
                out[t]
            );
        }
    }

    #[test]
    fn router_weight_and_config_are_checked() {
        let cfg = small_cfg();
        let block = packed_block(4, 4, 4, 2);
        let bad_gate = Tensor::zeros((4,), DType::F32, &Device::Cpu).unwrap();
        assert!(Inkling2Moe::from_config(&cfg, bad_gate, packed_block(4, 4, 4, 2)).is_err());
        let bad_gate = Tensor::zeros((4, 4), DType::F16, &Device::Cpu).unwrap();
        assert!(Inkling2Moe::from_config(&cfg, bad_gate, packed_block(4, 4, 4, 2)).is_err());
        let gate = Tensor::zeros((4, 4), DType::F32, &Device::Cpu).unwrap();
        let err = Inkling2Moe::new(gate, block, 5, 8.0).err().unwrap();
        assert!(err.to_string().contains("1..=4"));
    }

    #[test]
    fn dense_block_can_also_use_caller_supplied_routing() {
        let hidden = 4;
        let inter = 4;
        let n_experts = 4;
        let mut tensors = std::collections::HashMap::new();
        let gate: Vec<f32> = (0..n_experts * hidden)
            .map(|i| ((i as f32 + 1.0) * 0.31).sin())
            .collect();
        tensors.insert(
            "gate.weight".to_string(),
            Tensor::from_vec(gate.clone(), (n_experts, hidden), &Device::Cpu).unwrap(),
        );
        for e in 0..n_experts {
            for (name, len) in [
                ("gate_proj", inter * hidden),
                ("up_proj", inter * hidden),
                ("down_proj", hidden * inter),
            ] {
                let data: Vec<f32> = (0..len)
                    .map(|i| ((i as f32 + e as f32 + 1.0) * 0.13).sin())
                    .collect();
                let dims = if name == "down_proj" {
                    (hidden, inter)
                } else {
                    (inter, hidden)
                };
                tensors.insert(
                    format!("experts.{e}.{name}.weight"),
                    Tensor::from_vec(data, dims, &Device::Cpu).unwrap(),
                );
            }
        }
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
        let cfg = MoeConfig {
            num_experts: n_experts,
            num_experts_per_tok: 2,
            moe_intermediate_size: inter,
            norm_topk_prob: false,
            decoder_sparse_step: None,
        };
        let block = SparseMoeBlock::new(&cfg, 0, hidden, vb, &Device::Cpu).unwrap();
        let moe = Inkling2Moe::new(
            Tensor::from_vec(gate, (n_experts, hidden), &Device::Cpu).unwrap(),
            block,
            2,
            8.0,
        )
        .unwrap();
        let xs = Tensor::from_vec(vec![0.5f32; hidden], (1, hidden), &Device::Cpu).unwrap();
        let out = moe.forward(&xs).unwrap();
        assert_eq!(out.dims(), &[1, hidden]);
        assert!(
            out.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
    }
}
