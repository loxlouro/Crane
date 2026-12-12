// SPDX-License-Identifier: MIT

//! Inkling2 loop execution: the visit order of the prelude/core/coda and the
//! cross-pass message controller used from the second core pass on.
//!
//! The controller mirrors `llama.cpp`'s `graph::control`:
//! `gate = rms_norm([cur; message])`, `z = gate . down` (`gate_rank` wide),
//! `gain = tanh(z . gain)`, `forget = tanh(z . forget)`, and
//! `out = (1 - forget) * cur + gain * message`. It is applied to the Q, K, V
//! and FFN inputs of a core layer. Weight loading and the full forward path are
//! added in M2-3; this module operates on dense tensors so the math stays
//! testable without the multi-GB GGUF.

use candle_core::{Result, Tensor};

use super::attention::rms_norm_no_gamma;
use super::config::Inkling2Config;

/// One executed visit of a weight layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Visit {
    pub layer: usize,
    pub pass: usize,
    /// Flattened visit index, also the index into `LayerCache::visits`.
    pub index: usize,
}

#[must_use]
pub const fn ctrl_q() -> usize {
    0
}
#[must_use]
pub const fn ctrl_k() -> usize {
    1
}
#[must_use]
pub const fn ctrl_v() -> usize {
    2
}
#[must_use]
pub const fn ctrl_ffn() -> usize {
    3
}
pub const N_CTRL: usize = 4;

/// Pass-major order: prelude once, every core layer for each pass, coda once.
/// A later pass therefore sees all messages published by the previous pass.
#[must_use]
pub fn execution_plan(cfg: &Inkling2Config) -> Vec<Visit> {
    let loop_cfg = &cfg.loop_config;
    let mut plan = Vec::with_capacity(
        loop_cfg.core_start
            + loop_cfg.num_passes * (loop_cfg.core_end - loop_cfg.core_start)
            + (cfg.num_hidden_layers - loop_cfg.core_end),
    );
    let mut push = |layer: usize, pass: usize, plan: &mut Vec<Visit>| {
        let index = plan.len();
        plan.push(Visit { layer, pass, index });
    };
    for layer in 0..loop_cfg.core_start {
        push(layer, 0, &mut plan);
    }
    for pass in 0..loop_cfg.num_passes {
        for layer in loop_cfg.core_start..loop_cfg.core_end {
            push(layer, pass, &mut plan);
        }
    }
    for layer in loop_cfg.core_end..cfg.num_hidden_layers {
        push(layer, 0, &mut plan);
    }
    plan
}

/// Flattened visit slot for `(layer, pass)`, if the pair is executed.
#[must_use]
pub fn visit_index(cfg: &Inkling2Config, layer: usize, pass: usize) -> Option<usize> {
    let loop_cfg = &cfg.loop_config;
    if layer >= cfg.num_hidden_layers {
        return None;
    }
    let in_core = (loop_cfg.core_start..loop_cfg.core_end).contains(&layer);
    if in_core {
        (pass < loop_cfg.num_passes).then_some(
            loop_cfg.core_start + pass * (loop_cfg.core_end - loop_cfg.core_start) + layer
                - loop_cfg.core_start,
        )
    } else {
        (pass == 0).then_some(if layer < loop_cfg.core_start {
            layer
        } else {
            loop_cfg.core_start
                + loop_cfg.num_passes * (loop_cfg.core_end - loop_cfg.core_start)
                + layer
                - loop_cfg.core_end
        })
    }
}

/// Only core layers from the second pass on consume a previous-pass message.
#[must_use]
pub fn needs_message(cfg: &Inkling2Config, layer: usize, pass: usize) -> bool {
    pass > 0 && (cfg.loop_config.core_start..cfg.loop_config.core_end).contains(&layer)
}

/// Rank-`gate_rank` controller weights for one of the four mix points.
pub struct GateWeights {
    /// `[2 * hidden, rank]`
    pub down: Tensor,
    /// `[rank, 1]`
    pub gain: Tensor,
    /// `[rank, 1]`
    pub forget: Tensor,
}

/// The Q, K, V and FFN controllers of a looped weight layer.
pub struct LoopWeights {
    pub q: GateWeights,
    pub k: GateWeights,
    pub v: GateWeights,
    pub ffn: GateWeights,
}

impl LoopWeights {
    #[must_use]
    pub fn get(&self, ctrl: usize) -> Option<&GateWeights> {
        match ctrl {
            0 => Some(&self.q),
            1 => Some(&self.k),
            2 => Some(&self.v),
            3 => Some(&self.ffn),
            _ => None,
        }
    }
}

/// Mix a previous-pass message into a layer input. `cur` and `message` are
/// `[tokens, hidden]`; the result has the same shape as `cur`.
pub fn control(cur: &Tensor, message: &Tensor, w: &GateWeights, eps: f64) -> Result<Tensor> {
    let (nt, hidden) = cur.dims2()?;
    if message.dims() != [nt, hidden] {
        candle_core::bail!(
            "control: message {:?} != cur {:?}",
            message.dims(),
            cur.dims()
        );
    }
    if w.down.dim(0)? != 2 * hidden || w.gain.dim(0)? != w.down.dim(1)? {
        candle_core::bail!("control: down/gain shape mismatch")
    }
    if w.forget.dims() != w.gain.dims() {
        candle_core::bail!("control: forget/gain shape mismatch")
    }

    let gate = Tensor::cat(
        &[
            rms_norm_no_gamma(cur, eps)?,
            rms_norm_no_gamma(message, eps)?,
        ],
        1,
    )?;
    let z = gate.matmul(&w.down)?;
    let gain = z.matmul(&w.gain)?.tanh()?;
    let forget = z.matmul(&w.forget)?.tanh()?;
    let kept = cur.broadcast_mul(&(&Tensor::ones_like(&forget)? - &forget)?)?;
    kept.broadcast_add(&message.broadcast_mul(&gain)?)
}

/// Cross-pass state: the prelude output every pass restarts from, plus the 4
/// messages each core layer published on the previous pass.
pub struct LoopState {
    prelude: Option<Tensor>,
    messages: Vec<[Option<Tensor>; N_CTRL]>,
}

impl LoopState {
    #[must_use]
    pub fn new(cfg: &Inkling2Config) -> Self {
        Self {
            prelude: None,
            messages: vec![[None, None, None, None]; cfg.num_hidden_layers],
        }
    }

    /// Store the prelude output. Every core pass starts from this tensor, not
    /// from the output of the preceding pass.
    pub fn set_prelude(&mut self, x: &Tensor) -> Result<()> {
        x.dims2()?;
        self.prelude = Some(x.clone());
        Ok(())
    }

    /// The residual stream a core pass starts from.
    pub fn pass_input(&self) -> Result<Tensor> {
        match &self.prelude {
            Some(x) => Ok(x.clone()),
            None => candle_core::bail!("loop: prelude output has not been stored"),
        }
    }

    pub fn publish(&mut self, layer: usize, ctrl: usize, message: Tensor) -> Result<()> {
        let slot = self
            .messages
            .get_mut(layer)
            .and_then(|slot| slot.get_mut(ctrl))
            .ok_or_else(|| candle_core::Error::Msg(format!("loop: invalid slot {layer}/{ctrl}")))?;
        *slot = Some(message);
        Ok(())
    }

    #[must_use]
    pub fn message(&self, layer: usize, ctrl: usize) -> Option<&Tensor> {
        self.messages.get(layer)?.get(ctrl)?.as_ref()
    }

    pub fn reset(&mut self) {
        self.prelude = None;
        for slot in &mut self.messages {
            for message in slot {
                *message = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    fn cfg(layers: usize, start: usize, end: usize, passes: usize) -> Inkling2Config {
        Inkling2Config::from_json(&format!(
            r#"{{
                "model_type": "inkling2_loop_text",
                "vocab_size": 512, "vocab_size_unpadded": 512,
                "hidden_size": 8, "num_hidden_layers": {layers},
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                "sconv_kernel_size": 4, "sliding_window": 16,
                "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
                "loop_start": {start}, "loop_end": {end}, "num_passes": {passes}, "gate_rank": 4,
                "local_layer_ids": [0]
            }}"#
        ))
        .unwrap()
    }

    fn weights(dev: &Device, hidden: usize, rank: usize) -> GateWeights {
        GateWeights {
            down: Tensor::zeros((2 * hidden, rank), DType::F32, dev).unwrap(),
            gain: Tensor::zeros((rank, 1), DType::F32, dev).unwrap(),
            forget: Tensor::zeros((rank, 1), DType::F32, dev).unwrap(),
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
    fn execution_plan_is_pass_major_and_visits_are_unique() {
        let plan = execution_plan(&cfg(6, 2, 4, 2));
        let got: Vec<(usize, usize, usize)> =
            plan.iter().map(|v| (v.layer, v.pass, v.index)).collect();
        assert_eq!(
            got,
            vec![
                (0, 0, 0),
                (1, 0, 1),
                (2, 0, 2),
                (3, 0, 3),
                (2, 1, 4),
                (3, 1, 5),
                (4, 0, 6),
                (5, 0, 7),
            ]
        );
        let released = execution_plan(&cfg(24, 6, 18, 3));
        assert_eq!(released.len(), 48);
        let mut indices: Vec<usize> = released.iter().map(|v| v.index).collect();
        indices.sort_unstable();
        assert_eq!(indices, (0..48).collect::<Vec<_>>());
    }

    #[test]
    fn visit_index_and_needs_message_match_the_plan() {
        let cfg = cfg(6, 2, 4, 2);
        assert_eq!(visit_index(&cfg, 2, 0), Some(2));
        assert_eq!(visit_index(&cfg, 2, 1), Some(4));
        assert_eq!(visit_index(&cfg, 3, 1), Some(5));
        assert_eq!(visit_index(&cfg, 0, 0), Some(0));
        assert_eq!(visit_index(&cfg, 0, 1), None);
        assert_eq!(visit_index(&cfg, 2, 2), None);
        assert_eq!(visit_index(&cfg, 6, 0), None);
        assert!(!needs_message(&cfg, 2, 0));
        assert!(needs_message(&cfg, 2, 1));
        assert!(needs_message(&cfg, 3, 1));
        assert!(!needs_message(&cfg, 0, 1));
        assert!(!needs_message(&cfg, 4, 1));
    }

    #[test]
    fn zero_gates_keep_cur_unchanged() {
        let dev = Device::Cpu;
        let cur = Tensor::new(&[[1.0f32, -2.0, 3.0, 4.0], [0.5, 0.5, -1.0, 2.0]], &dev).unwrap();
        let msg = Tensor::full(9.0f32, cur.dims(), &dev).unwrap();
        let out = control(&cur, &msg, &weights(&dev, 4, 3), 1e-6).unwrap();
        assert_eq!(out.dims(), cur.dims());
        close(&out, &[1.0, -2.0, 3.0, 4.0, 0.5, 0.5, -1.0, 2.0]);
    }

    #[test]
    fn control_matches_reference_scalar_math() {
        let dev = Device::Cpu;
        let hidden = 4;
        let rank = 3;
        let cur = Tensor::new(&[[1.0f32, -2.0, 3.0, 4.0], [0.5, 0.5, -1.0, 2.0]], &dev).unwrap();
        let msg = Tensor::new(&[[2.0f32, 1.0, -1.0, 0.5], [-3.0, 2.0, 1.0, 1.0]], &dev).unwrap();
        let down = Tensor::new(
            &[
                [0.2f32, -0.1, 0.5],
                [0.0, 0.3, 0.2],
                [-0.4, 0.1, 0.0],
                [0.1, 0.2, -0.3],
                [0.5, 0.0, 0.2],
                [-0.2, 0.4, 0.1],
                [0.3, -0.3, 0.2],
                [0.1, 0.1, -0.5],
            ],
            &dev,
        )
        .unwrap();
        let gain = Tensor::new(&[[0.7f32], [-0.4], [0.2]], &dev).unwrap();
        let forget = Tensor::new(&[[0.3f32], [0.2], [-0.1]], &dev).unwrap();
        let w = GateWeights { down, gain, forget };
        let out = control(&cur, &msg, &w, 1e-6).unwrap();

        let c = cur.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let m = msg.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let d = w.down.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let g = w.gain.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let f = w.forget.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let mut expected = Vec::new();
        for t in 0..2 {
            let base = t * hidden;
            let ms_c = (0..hidden).map(|i| c[base + i] * c[base + i]).sum::<f32>() / hidden as f32;
            let ms_m = (0..hidden).map(|i| m[base + i] * m[base + i]).sum::<f32>() / hidden as f32;
            let nc = (ms_c + 1e-6).sqrt();
            let nm = (ms_m + 1e-6).sqrt();
            let mut gate = Vec::with_capacity(2 * hidden);
            for i in 0..hidden {
                gate.push(c[base + i] / nc);
            }
            for i in 0..hidden {
                gate.push(m[base + i] / nm);
            }
            let mut z = vec![0.0f32; rank];
            for k in 0..rank {
                z[k] = (0..2 * hidden).map(|j| gate[j] * d[j * rank + k]).sum();
            }
            let gain_v = z
                .iter()
                .zip(g.iter())
                .map(|(a, b)| a * b)
                .sum::<f32>()
                .tanh();
            let forget_v = z
                .iter()
                .zip(f.iter())
                .map(|(a, b)| a * b)
                .sum::<f32>()
                .tanh();
            for i in 0..hidden {
                expected.push((1.0 - forget_v) * c[base + i] + gain_v * m[base + i]);
            }
        }
        close(&out, &expected);
    }

    #[test]
    fn control_rejects_message_shape_mismatch() {
        let dev = Device::Cpu;
        let cur = Tensor::zeros((2, 4), DType::F32, &dev).unwrap();
        let msg = Tensor::zeros((2, 5), DType::F32, &dev).unwrap();
        let err = control(&cur, &msg, &weights(&dev, 4, 2), 1e-6)
            .unwrap_err()
            .to_string();
        assert!(err.contains("message"), "{err}");
    }

    #[test]
    fn loop_state_messages_are_per_layer_and_controller() {
        let cfg = cfg(6, 2, 4, 2);
        let mut state = LoopState::new(&cfg);
        let dev = Device::Cpu;
        for (layer, ctrl, value) in [
            (2, ctrl_q(), 1.0f32),
            (3, ctrl_q(), 2.0f32),
            (2, ctrl_ffn(), 3.0f32),
        ] {
            state
                .publish(layer, ctrl, Tensor::full(value, (1, 8), &dev).unwrap())
                .unwrap();
        }
        assert_eq!(
            state
                .message(2, ctrl_q())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()[0],
            1.0
        );
        assert_eq!(
            state
                .message(3, ctrl_q())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()[0],
            2.0
        );
        assert_eq!(
            state
                .message(2, ctrl_ffn())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()[0],
            3.0
        );
        assert!(state.message(2, ctrl_k()).is_none());
        assert!(state.message(0, ctrl_q()).is_none());
        assert!(
            state
                .publish(
                    6,
                    ctrl_q(),
                    Tensor::zeros((1, 8), DType::F32, &dev).unwrap()
                )
                .is_err()
        );
        state.reset();
        assert!(state.message(2, ctrl_q()).is_none());
        assert!(state.message(3, ctrl_q()).is_none());
    }

    #[test]
    fn every_pass_restarts_from_the_prelude_output() {
        let cfg = cfg(6, 2, 4, 3);
        let dev = Device::Cpu;
        let mut state = LoopState::new(&cfg);
        assert!(state.pass_input().is_err());
        let prelude = Tensor::new(&[[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]], &dev).unwrap();
        state.set_prelude(&prelude).unwrap();
        let ones = Tensor::ones_like(&prelude).unwrap();
        for _ in 0..cfg.loop_config.num_passes {
            let input = state.pass_input().unwrap();
            let changed = (&input + &ones).unwrap();
            assert_eq!(changed.dims(), prelude.dims());
            let next = execution_plan(&cfg).len();
            assert_eq!(next, 10);
        }
        close(
            &state.pass_input().unwrap(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        );
    }

    #[test]
    fn gate_weights_lookup_covers_all_four_controllers() {
        let dev = Device::Cpu;
        let weights = || GateWeights {
            down: Tensor::zeros((8, 4), DType::F32, &dev).unwrap(),
            gain: Tensor::zeros((4, 1), DType::F32, &dev).unwrap(),
            forget: Tensor::zeros((4, 1), DType::F32, &dev).unwrap(),
        };
        let all = LoopWeights {
            q: weights(),
            k: weights(),
            v: weights(),
            ffn: weights(),
        };
        for ctrl in 0..N_CTRL {
            assert!(all.get(ctrl).is_some());
        }
        assert!(all.get(N_CTRL).is_none());
    }
}
