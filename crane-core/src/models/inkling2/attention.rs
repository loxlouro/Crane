// SPDX-License-Identifier: MIT

//! Inkling2 attention: no RoPE, relative-position bias, short causal convs on
//! K/V, attention sinks, L2 clipping and an output gate.
//!
//! The math mirrors `llama.cpp`'s `models/inkling2.cpp` at a tensor level:
//!
//! - `Q = clip(q_proj(x) * tau, q_clip)`, `K = conv(k_proj(x))`,
//!   `V = rms_norm(conv(v_proj(x)))`, `R = clip(rel_proj(x) * tau, rel_clip)`;
//! - `bias[q, k, h] = rel_bias[slot(q, k), :] . R[q, h, :] - sink[q, h]`;
//! - attention over the last `extent` keys (`sliding_window` for local layers,
//!   `rel_extent` for global layers) plus a zero-logit sink key with `V = 0`;
//! - `out = conv(o_proj(attn * sigmoid(gate_proj(x))))`.
//!
//! Weight loading (GGUF QMatMul/packed tensors) is added with the model forward
//! path; this module operates on dense `Tensor`s so the math stays testable.

use candle_core::{D, DType, Device, Result, Tensor};
use candle_nn::ops::softmax_last_dim;

use super::config::Inkling2Config;

/// Per-layer attention settings derived from [`Inkling2Config`].
#[derive(Debug, Clone)]
pub struct AttentionConfig {
    pub hidden: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub n_rel: usize,
    /// Number of relative slots: `sliding_window` (local) or `rel_extent` (global).
    pub extent: usize,
    pub is_local: bool,
    pub sconv_kernel: usize,
    pub qk_clip: f64,
    pub rel_clip: f64,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f64,
    pub norm_eps: f64,
}

impl AttentionConfig {
    #[must_use]
    pub fn new(cfg: &Inkling2Config, layer: usize) -> Self {
        let is_local = cfg.local_layer_ids.contains(&layer);
        Self {
            hidden: cfg.hidden_size,
            n_head: cfg.num_attention_heads,
            n_kv_head: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            n_rel: cfg.d_rel,
            extent: if is_local {
                cfg.sliding_window
            } else {
                cfg.rel_extent
            },
            is_local,
            sconv_kernel: cfg.sconv_kernel_size,
            qk_clip: cfg.qk_l2_clip_threshold,
            rel_clip: cfg.rel_l2_clip_threshold,
            log_scaling_n_floor: cfg.log_scaling_n_floor,
            log_scaling_alpha: cfg.log_scaling_alpha,
            norm_eps: cfg.rms_norm_eps,
        }
    }

    #[must_use]
    pub fn n_groups(&self) -> usize {
        self.n_head / self.n_kv_head
    }
}

/// Scale each row (last dimension) down to an L2 norm of at most `threshold`.
/// `scale`, when present, is a per-channel (per-head) multiplier applied first.
pub fn l2_clip(x: &Tensor, scale: Option<&Tensor>, threshold: f64) -> Result<Tensor> {
    let x = match scale {
        Some(s) => x.broadcast_mul(s)?,
        None => x.clone(),
    };
    let norm = x.sqr()?.sum(D::Minus1)?.sqrt()?;
    let denom = norm.clamp(threshold, f64::INFINITY)?;
    let factor = (threshold / denom)?;
    x.broadcast_mul(&factor.unsqueeze(D::Minus1)?)
}

/// RMS norm over the last dimension, without a learnable gamma (value norm).
pub fn rms_norm_no_gamma(x: &Tensor, eps: f64) -> Result<Tensor> {
    let ms = x.sqr()?.mean(D::Minus1)?;
    let denom = (ms + eps)?.sqrt()?;
    x.broadcast_div(&denom.unsqueeze(D::Minus1)?)
}

/// Dynamic log-scaling factor `1 + alpha * log(max(1, (pos + 1) / floor))`.
/// Only global (full-attention) layers multiply Q and R by it.
pub fn log_scaled_positions(
    positions: &[u32],
    floor: usize,
    alpha: f64,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let vals: Vec<f32> = positions
        .iter()
        .map(|&p| {
            let scaled = (p as f64 + 1.0) / floor as f64;
            (1.0 + alpha * scaled.max(1.0).ln()) as f32
        })
        .collect();
    Tensor::from_vec(vals, (positions.len(),), device)?.to_dtype(dtype)
}

/// Causal relative slot for query position `q` and key position `k`.
/// Returns `None` for future keys and for keys older than `extent`.
#[must_use]
pub fn relative_slot(q: u32, k: u32, extent: usize) -> Option<usize> {
    let d = i64::from(k) - i64::from(q);
    if d <= 0 && d > -(extent as i64) {
        Some((extent as i64 - 1 + d) as usize)
    } else {
        None
    }
}

/// Flattened slots and validity masks for all `(query, key)` pairs.
#[must_use]
pub fn relative_slots(q_pos: &[u32], k_pos: &[u32], extent: usize) -> (Vec<usize>, Vec<bool>) {
    let mut slots = Vec::with_capacity(q_pos.len() * k_pos.len());
    let mut valid = Vec::with_capacity(slots.capacity());
    for &q in q_pos {
        for &k in k_pos {
            match relative_slot(q, k, extent) {
                Some(s) => {
                    slots.push(s);
                    valid.push(true);
                },
                None => {
                    slots.push(0);
                    valid.push(false);
                },
            }
        }
    }
    (slots, valid)
}

/// Depthwise causal short convolution with recurrence state.
///
/// `x` is `[tokens, channels]`, `weight` is `[kernel, channels]`, `state` holds
/// the last `kernel - 1` inputs. Returns `(out, new_state)`.
pub fn short_conv(x: &Tensor, weight: &Tensor, state: &Tensor) -> Result<(Tensor, Tensor)> {
    let (nt, ch) = x.dims2()?;
    let (kernel, wch) = weight.dims2()?;
    if wch != ch || state.dims() != [kernel - 1, ch] {
        candle_core::bail!("short_conv: weight/state shape mismatch")
    }
    let ext = Tensor::cat(&[state, x], 0)?;
    let mut out: Option<Tensor> = None;
    for lag in 0..kernel {
        let col = ext.narrow(0, lag, nt)?;
        let term = col.broadcast_mul(&weight.narrow(0, kernel - 1 - lag, 1)?.squeeze(0)?)?;
        out = Some(match out {
            Some(o) => (o + term)?,
            None => term,
        });
    }
    let out = out.expect("kernel >= 1");
    let new_state = ext.narrow(0, nt, kernel - 1)?;
    Ok((out, new_state.contiguous()?))
}

/// Causal conv with the residual and `1/sqrt(kernel)` scaling used by Inkling2.
pub fn short_conv_residual(
    x: &Tensor,
    weight: &Tensor,
    state: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (conv, state) = short_conv(x, weight, state)?;
    let kernel = weight.dim(0)? as f64;
    let out = ((x + conv)? * (1.0 / kernel.sqrt()))?;
    Ok((out, state))
}

/// Scaled dot-product attention with relative bias, sink logit and a causal /
/// sliding-window mask. Tensors are head-major: `[head, tokens, dim]`.
pub fn attention_with_bias_and_sink(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    bias: &Tensor,
    sink: &Tensor,
    valid: &[bool],
    scale: f64,
) -> Result<Tensor> {
    let (n_head, n_q, d) = q.dims3()?;
    let n_k = k.dim(1)?;
    if bias.dims() != [n_head, n_q, n_k] || sink.dims() != [n_head, n_q] {
        candle_core::bail!("attention_with_bias_and_sink: bias/sink shape mismatch")
    }
    let scores = (q.matmul(&k.transpose(1, 2)?)? * scale)?;
    let scores = scores.broadcast_add(bias)?;
    let sink = sink.unsqueeze(D::Minus1)?;
    let scores = scores.broadcast_sub(&sink)?;

    let mask: Vec<f32> = valid
        .iter()
        .map(|&ok| if ok { 0.0 } else { f32::NEG_INFINITY })
        .collect();
    let mask = Tensor::from_vec(mask, (1, n_q, n_k), q.device())?;
    let scores = scores.broadcast_add(&mask)?;

    let sink_logit = Tensor::zeros((n_head, n_q, 1), DType::F32, q.device())?;
    let scores = Tensor::cat(&[scores, sink_logit], 2)?;
    let zero_v = Tensor::zeros((n_head, 1, d), v.dtype(), v.device())?;
    let v_ext = Tensor::cat(&[v, &zero_v], 1)?;

    let probs = softmax_last_dim(&scores.to_dtype(DType::F32)?)?.to_dtype(v.dtype())?;
    probs.matmul(&v_ext)
}

/// Dense-tensor weights of one Inkling2 attention layer. GGUF/quantized
/// loading maps into these tensors in the model forward path.
pub struct AttentionWeights {
    pub wq: Tensor,
    pub wk: Tensor,
    pub wv: Tensor,
    pub wo: Tensor,
    pub gate: Tensor,
    pub sink_proj: Tensor,
    pub rel: Tensor,
    pub rel_bias: Tensor,
    pub q_clip: Tensor,
    pub rel_clip: Tensor,
    pub k_conv: Tensor,
    pub v_conv: Tensor,
    pub post_conv: Tensor,
}

/// Recurrent state of one attention layer (last `kernel - 1` inputs per conv).
pub struct AttentionState {
    pub k: Tensor,
    pub v: Tensor,
    pub post: Tensor,
}

impl AttentionState {
    #[must_use]
    pub fn zeros(cfg: &AttentionConfig, dtype: DType, device: &Device) -> Self {
        let kch = cfg.n_kv_head * cfg.head_dim;
        let km1 = cfg.sconv_kernel.saturating_sub(1);
        Self {
            k: Tensor::zeros((km1, kch), dtype, device).expect("alloc k state"),
            v: Tensor::zeros((km1, kch), dtype, device).expect("alloc v state"),
            post: Tensor::zeros((km1, cfg.hidden), dtype, device).expect("alloc post state"),
        }
    }
}

/// One Inkling2 attention layer operating on dense weights.
pub struct Attention {
    cfg: AttentionConfig,
    w: AttentionWeights,
}

impl Attention {
    pub fn new(cfg: AttentionConfig, w: AttentionWeights) -> Self {
        Self { cfg, w }
    }

    /// Run attention for `x` (`[tokens, hidden]`), returning the output and the
    /// updated recurrent state. `q_pos`/`k_pos` are absolute positions.
    pub fn forward(
        &self,
        x: &Tensor,
        q_pos: &[u32],
        k_pos: &[u32],
        state: AttentionState,
    ) -> Result<(Tensor, AttentionState)> {
        let (nq, _hidden) = x.dims2()?;
        let cfg = &self.cfg;
        let d = cfg.head_dim;
        if q_pos.len() != nq {
            candle_core::bail!("attention: need one query position per token")
        }

        let tau = if cfg.is_local {
            None
        } else {
            Some(log_scaled_positions(
                q_pos,
                cfg.log_scaling_n_floor,
                cfg.log_scaling_alpha,
                x.dtype(),
                x.device(),
            )?)
        };

        let mut q = x.matmul(&self.w.wq)?.reshape((nq, cfg.n_head, d))?;
        q = l2_clip(&q, Some(&self.w.q_clip.t()?), cfg.qk_clip)?;
        if let Some(t) = &tau {
            q = q.broadcast_mul(&t.unsqueeze(1)?.unsqueeze(2)?)?;
        }
        let q = q.permute([1, 0, 2])?;

        let (k_proj, k_state) =
            short_conv_residual(&x.matmul(&self.w.wk)?, &self.w.k_conv, &state.k)?;
        let nk = k_proj.dim(0)?;
        if k_pos.len() != nk {
            candle_core::bail!("attention: need one key position per cached key")
        }
        let k = k_proj.reshape((nk, cfg.n_kv_head, d))?;
        let k = Tensor::cat(&vec![&k; cfg.n_groups()], 1)?;
        let k = k.permute([1, 0, 2])?;

        let (v_proj, v_state) =
            short_conv_residual(&x.matmul(&self.w.wv)?, &self.w.v_conv, &state.v)?;
        let v = rms_norm_no_gamma(&v_proj.reshape((nk, cfg.n_kv_head, d))?, cfg.norm_eps)?;
        let v = Tensor::cat(&vec![&v; cfg.n_groups()], 1)?;
        let v = v.permute([1, 0, 2])?;

        let mut r = x
            .matmul(&self.w.rel)?
            .reshape((nq, cfg.n_head, cfg.n_rel))?;
        r = l2_clip(&r, Some(&self.w.rel_clip.t()?), cfg.rel_clip)?;
        if let Some(t) = &tau {
            r = r.broadcast_mul(&t.unsqueeze(1)?.unsqueeze(2)?)?;
        }
        let rel_full = r
            .reshape((nq * cfg.n_head, cfg.n_rel))?
            .matmul(&self.w.rel_bias)?
            .reshape((nq, cfg.n_head, cfg.extent))?
            .permute([1, 0, 2])?
            .contiguous()?;

        let (slots, valid) = relative_slots(q_pos, k_pos, cfg.extent);
        let slots: Vec<i64> = (0..cfg.n_head)
            .flat_map(|_| slots.iter().copied())
            .map(|s| s as i64)
            .collect();
        let slots = Tensor::from_vec(slots, (cfg.n_head, nq, nk), x.device())?;
        let bias = rel_full.gather(&slots, 2)?;
        let sink = x.matmul(&self.w.sink_proj)?.permute([1, 0])?;

        let attn = attention_with_bias_and_sink(
            &q,
            &k,
            &v,
            &bias,
            &sink,
            &valid,
            1.0 / (d as f64).sqrt(),
        )?;

        let gate = x.matmul(&self.w.gate)?.reshape((nq, cfg.n_head, d))?;
        let attn = attn.permute([1, 0, 2])?;
        let gated = attn.broadcast_mul(&candle_nn::ops::sigmoid(&gate)?)?;
        let o = gated.reshape((nq, cfg.n_head * d))?.matmul(&self.w.wo)?;
        let (post, post_state) = short_conv_residual(&o, &self.w.post_conv, &state.post)?;

        Ok((
            post,
            AttentionState {
                k: k_state,
                v: v_state,
                post: post_state,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(local: bool) -> AttentionConfig {
        AttentionConfig {
            hidden: 8,
            n_head: 4,
            n_kv_head: 2,
            head_dim: 4,
            n_rel: 3,
            extent: if local { 4 } else { 6 },
            is_local: local,
            sconv_kernel: 3,
            qk_clip: 2.0,
            rel_clip: 1.5,
            log_scaling_n_floor: 4,
            log_scaling_alpha: 0.5,
            norm_eps: 1e-6,
        }
    }

    fn close(a: &Tensor, b: &[f32]) {
        let got = a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(got.len(), b.len());
        for (x, y) in got.iter().zip(b) {
            assert!((x - y).abs() < 1e-4, "{x} != {y}");
        }
    }

    #[test]
    fn l2_clip_bounds_row_norm() {
        let dev = Device::Cpu;
        let x = Tensor::new(&[[3.0f32, 4.0], [0.0, 0.5]], &dev).unwrap();
        let clipped = l2_clip(&x, None, 2.0).unwrap();
        let norms = clipped
            .sqr()
            .unwrap()
            .sum(D::Minus1)
            .unwrap()
            .sqrt()
            .unwrap();
        let n = norms.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!((n[0] - 2.0).abs() < 1e-5, "{n:?}");
        assert!((n[1] - 0.5).abs() < 1e-5, "{n:?}");

        let scale = Tensor::new(&[[1.0f32, 0.0], [0.0, 0.0]], &dev).unwrap();
        let scaled = l2_clip(&x, Some(&scale), 1.0).unwrap();
        close(&scaled, &[1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn rms_norm_no_gamma_unit_rms() {
        let dev = Device::Cpu;
        let x = Tensor::new(&[[3.0f32, 4.0]], &dev).unwrap();
        close(&rms_norm_no_gamma(&x, 1e-6).unwrap(), &[0.848528, 1.131371]);
    }

    #[test]
    fn log_scaling_matches_reference_formula() {
        let t = log_scaled_positions(&[0, 3, 4, 19], 4, 0.5, DType::F32, &Device::Cpu).unwrap();
        let expect =
            |p: u32| -> f32 { (1.0 + 0.5 * ((p as f64 + 1.0) / 4.0).max(1.0).ln()) as f32 };
        close(&t, &[expect(0), expect(3), expect(4), expect(19)]);
    }

    #[test]
    fn relative_slots_are_causal_and_windowed() {
        assert_eq!(relative_slot(5, 5, 6), Some(5));
        assert_eq!(relative_slot(5, 3, 6), Some(3));
        assert_eq!(relative_slot(5, 0, 6), Some(0));
        assert_eq!(relative_slot(5, 0, 5), None);
        assert_eq!(relative_slot(5, 6, 6), None);
        assert_eq!(relative_slot(5, 2, 4), Some(0));
        let (slots, valid) = relative_slots(&[2], &[0, 1, 2, 3], 4);
        assert_eq!(slots, vec![1, 2, 3, 0]);
        assert_eq!(valid, vec![true, true, true, false]);
    }

    #[test]
    fn short_conv_is_causal_and_stateful() {
        let dev = Device::Cpu;
        let x = Tensor::new(&[[1.0f32, 2.0], [3.0, 4.0]], &dev).unwrap();
        let w = Tensor::new(&[[1.0f32, 1.0], [2.0, 2.0], [3.0, 3.0]], &dev).unwrap();
        let st = Tensor::zeros((2, 2), DType::F32, &dev).unwrap();
        let (out, new_state) = short_conv(&x, &w, &st).unwrap();
        close(&out, &[1.0, 2.0, 5.0, 8.0]);
        assert_eq!(new_state.dims(), &[2, 2]);
        close(&new_state, &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn sink_captures_all_mass_when_logit_is_large() {
        let dev = Device::Cpu;
        let q = Tensor::zeros((1, 1, 2), DType::F32, &dev).unwrap();
        let k = Tensor::zeros((1, 1, 2), DType::F32, &dev).unwrap();
        let v = Tensor::ones((1, 1, 2), DType::F32, &dev).unwrap();
        let bias = Tensor::zeros((1, 1, 1), DType::F32, &dev).unwrap();
        let sink = Tensor::full(1000.0f32, (1, 1), &dev).unwrap();
        let out = attention_with_bias_and_sink(&q, &k, &v, &bias, &sink, &[true], 1.0).unwrap();
        close(&out, &[0.0, 0.0]);
    }

    #[test]
    fn attention_mask_excludes_future_keys() {
        let dev = Device::Cpu;
        let q = Tensor::zeros((1, 2, 2), DType::F32, &dev).unwrap();
        let k = Tensor::zeros((1, 2, 2), DType::F32, &dev).unwrap();
        let v = Tensor::new(&[[[1.0f32, 0.0], [0.0, 1.0]]], &dev).unwrap();
        let bias = Tensor::zeros((1, 2, 2), DType::F32, &dev).unwrap();
        let sink = Tensor::full(-1000.0f32, (1, 2), &dev).unwrap();
        let out = attention_with_bias_and_sink(
            &q,
            &k,
            &v,
            &bias,
            &sink,
            &[true, false, true, false],
            1.0,
        )
        .unwrap();
        close(&out, &[1.0, 0.0, 1.0, 0.0]);
    }

    fn weights(dev: &Device, c: &AttentionConfig) -> AttentionWeights {
        let h = c.n_head * c.head_dim;
        let kch = c.n_kv_head * c.head_dim;
        let hidden = 8;
        AttentionWeights {
            wq: Tensor::ones((hidden, h), DType::F32, dev).unwrap(),
            wk: Tensor::ones((hidden, kch), DType::F32, dev).unwrap(),
            wv: Tensor::ones((hidden, kch), DType::F32, dev).unwrap(),
            wo: Tensor::ones((h, hidden), DType::F32, dev).unwrap(),
            gate: Tensor::zeros((hidden, h), DType::F32, dev).unwrap(),
            sink_proj: Tensor::zeros((hidden, c.n_head), DType::F32, dev).unwrap(),
            rel: Tensor::zeros((hidden, c.n_rel * c.n_head), DType::F32, dev).unwrap(),
            rel_bias: Tensor::zeros((c.n_rel, c.extent), DType::F32, dev).unwrap(),
            q_clip: Tensor::ones((c.head_dim, c.n_head), DType::F32, dev).unwrap(),
            rel_clip: Tensor::ones((c.n_rel, c.n_head), DType::F32, dev).unwrap(),
            k_conv: Tensor::ones((c.sconv_kernel, kch), DType::F32, dev).unwrap(),
            v_conv: Tensor::ones((c.sconv_kernel, kch), DType::F32, dev).unwrap(),
            post_conv: Tensor::ones((c.sconv_kernel, hidden), DType::F32, dev).unwrap(),
        }
    }

    #[test]
    fn layer_forward_shapes_and_no_rope_for_local_and_global() {
        for local in [true, false] {
            let dev = Device::Cpu;
            let c = cfg(local);
            let attn = Attention::new(c.clone(), weights(&dev, &c));
            let x = Tensor::ones((2, 8), DType::F32, &dev).unwrap();
            let st = AttentionState::zeros(&c, DType::F32, &dev);
            let (out, st2) = attn.forward(&x, &[0, 1], &[0, 1], st).unwrap();
            assert_eq!(out.dims(), &[2, 8]);
            assert_eq!(st2.k.dims(), &[2, 8]);
            assert_eq!(st2.v.dims(), &[2, 8]);
            assert_eq!(st2.post.dims(), &[2, 8]);
        }
    }

    #[test]
    fn config_extent_matches_layer_kind() {
        let cfg = Inkling2Config::from_json(
            r#"{
                "model_type": "inkling2_loop_text",
                "vocab_size": 512, "vocab_size_unpadded": 512,
                "hidden_size": 32, "num_hidden_layers": 6,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                "sconv_kernel_size": 4, "sliding_window": 16,
                "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
                "loop_start": 2, "loop_end": 4, "num_passes": 2, "gate_rank": 8,
                "local_layer_ids": [0, 2, 4]
            }"#,
        )
        .unwrap();
        let local = AttentionConfig::new(&cfg, 2);
        let global = AttentionConfig::new(&cfg, 1);
        assert!(local.is_local);
        assert_eq!(local.extent, 16);
        assert!(!global.is_local);
        assert_eq!(global.extent, cfg.rel_extent);
        assert_eq!(local.n_groups(), 2);
    }
}
