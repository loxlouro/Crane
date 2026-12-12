// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use candle_core::quantized::gguf_file::Value;
use candle_core::{Result, bail};
use serde::Deserialize;

use crate::quantized::gguf_metadata::GgufMetadata;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum TokenIds {
    One(u32),
    Many(Vec<u32>),
}

impl TokenIds {
    fn first(&self) -> Option<u32> {
        match self {
            Self::One(id) => Some(*id),
            Self::Many(ids) => ids.first().copied(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct LoopConfig {
    #[serde(alias = "loop_start")]
    pub core_start: usize,
    #[serde(alias = "loop_end")]
    pub core_end: usize,
    #[serde(default = "default_num_passes")]
    pub num_passes: usize,
    #[serde(default = "default_gate_rank")]
    pub gate_rank: usize,
    #[serde(default)]
    pub is_varloop: bool,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            core_start: 6,
            core_end: 18,
            num_passes: default_num_passes(),
            gate_rank: default_gate_rank(),
            is_varloop: false,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Inkling2Config {
    pub vocab_size: usize,
    #[serde(default = "default_unpadded_vocab", alias = "vocab_size_unpadded")]
    pub unpadded_vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_max_positions", alias = "model_max_length")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    eos_token_id: Option<TokenIds>,

    #[serde(default = "default_d_rel", alias = "attention.relative_length")]
    pub d_rel: usize,
    #[serde(default = "default_rel_extent", alias = "attention.relative_extent")]
    pub rel_extent: usize,
    #[serde(default = "default_log_scaling_n_floor")]
    pub log_scaling_n_floor: usize,
    #[serde(default = "default_log_scaling_alpha")]
    pub log_scaling_alpha: f64,
    #[serde(default)]
    pub q_bias: bool,
    #[serde(default)]
    pub o_bias: bool,
    #[serde(default = "default_true")]
    pub use_value_norm_no_gamma: bool,
    #[serde(default = "default_qk_clip")]
    pub qk_l2_clip_threshold: f64,
    #[serde(default = "default_rel_clip")]
    pub rel_l2_clip_threshold: f64,
    #[serde(default)]
    pub rope_dimension_count: usize,

    #[serde(default)]
    pub local_layer_ids: Vec<usize>,
    #[serde(default = "default_sliding_window", alias = "sliding_window")]
    pub sliding_window: usize,
    #[serde(default = "default_sconv_kernel")]
    pub sconv_kernel_size: usize,
    #[serde(default = "default_attn_res_block")]
    pub n_layers_per_attn_res_block: usize,
    #[serde(default = "default_true")]
    pub attn_res_normalize_values: bool,

    #[serde(default = "default_num_experts", alias = "num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub n_shared_experts: usize,
    #[serde(default = "default_moe_intermediate", alias = "moe_intermediate_size")]
    pub moe_intermediate_size: usize,
    #[serde(default = "default_route_scale")]
    pub route_scale: f64,
    #[serde(default = "default_gate_softcap", alias = "gate_softcap")]
    pub gate_softcap: f64,
    #[serde(default = "default_up_softcap", alias = "up_softcap")]
    pub up_softcap: f64,
    #[serde(default = "default_true")]
    pub use_gate_bias: bool,
    #[serde(default = "default_final_logit_softcap", alias = "final_logit_softcap")]
    pub final_logit_softcapping: f64,

    #[serde(default, alias = "loop_config")]
    pub loop_config: LoopConfig,
    #[serde(default = "default_block_size")]
    pub block_size: usize,
}

fn default_true() -> bool {
    true
}
fn default_unpadded_vocab() -> usize {
    200_058
}
fn default_head_dim() -> usize {
    128
}
fn default_rms_norm_eps() -> f64 {
    1e-6
}
fn default_max_positions() -> usize {
    1_048_576
}
fn default_d_rel() -> usize {
    16
}
fn default_rel_extent() -> usize {
    1024
}
fn default_log_scaling_n_floor() -> usize {
    8192
}
fn default_log_scaling_alpha() -> f64 {
    0.1
}
fn default_qk_clip() -> f64 {
    512.0_f64.sqrt()
}
fn default_rel_clip() -> f64 {
    8.0
}
fn default_sliding_window() -> usize {
    1024
}
fn default_sconv_kernel() -> usize {
    4
}
fn default_attn_res_block() -> usize {
    6
}
fn default_num_experts() -> usize {
    128
}
fn default_experts_per_tok() -> usize {
    8
}
fn default_moe_intermediate() -> usize {
    1152
}
fn default_route_scale() -> f64 {
    8.0
}
fn default_gate_softcap() -> f64 {
    4.0
}
fn default_up_softcap() -> f64 {
    25.0
}
fn default_final_logit_softcap() -> f64 {
    30.0
}
fn default_num_passes() -> usize {
    3
}
fn default_gate_rank() -> usize {
    64
}
fn default_block_size() -> usize {
    8
}

impl Inkling2Config {
    pub fn from_json(json: &str) -> Result<Self> {
        let value: serde_json::Value =
            serde_json::from_str(json).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let wrapped = value.get("text_config").is_some();
        let text = value
            .get("text_config")
            .cloned()
            .unwrap_or_else(|| value.clone());
        let top_type = value.get("model_type").and_then(serde_json::Value::as_str);
        let text_type = text.get("model_type").and_then(serde_json::Value::as_str);
        let ok = if wrapped {
            top_type.map_or(true, |t| t == "inkling2_loop")
                && text_type.map_or(true, |t| t == "inkling2_loop_text")
        } else {
            text_type == Some("inkling2_loop_text")
        };
        if !ok {
            bail!("expected model_type inkling2_loop, got {top_type:?} / {text_type:?}")
        }
        let mut cfg: Self = serde_json::from_value(text.clone())
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        if ["loop_start", "loop_end", "num_passes", "gate_rank"]
            .iter()
            .any(|k| text.get(*k).is_some())
        {
            let mut loop_config = cfg.loop_config;
            for (key, field) in [
                ("loop_start", 0),
                ("loop_end", 1),
                ("num_passes", 2),
                ("gate_rank", 3),
            ] {
                if let Some(v) = text.get(key).and_then(serde_json::Value::as_u64) {
                    let v = v as usize;
                    match field {
                        0 => loop_config.core_start = v,
                        1 => loop_config.core_end = v,
                        2 => loop_config.num_passes = v,
                        _ => loop_config.gate_rank = v,
                    }
                }
            }
            cfg.loop_config = loop_config;
        }
        if cfg.eos_token_id.is_none() {
            if let Some(id) = value.get("eos_token_id") {
                cfg.eos_token_id = Some(
                    serde_json::from_value(id.clone())
                        .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
                );
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_gguf(md: &HashMap<String, Value>) -> Result<Self> {
        let md = GgufMetadata::new(md);
        let arch = md.string("general.architecture")?;
        if arch != "inkling2_loop" {
            bail!("expected GGUF architecture inkling2_loop, got {arch}")
        }
        let key = |k: &str| format!("inkling2_loop.{k}");
        let u = |k: &str| md.u32_lenient(&key(k)).map(|v| v as usize);
        let f = |k: &str, default: f64| md.opt_f32(&key(k)).map_or(default, f64::from);

        let num_hidden_layers = u("block_count")?;
        let vocab_size = md
            .array_len("tokenizer.ggml.tokens")
            .or_else(|_| u("vocab_size"))?;
        let unpadded_vocab_size = u("vocab_size_unpadded").unwrap_or(vocab_size);
        let num_attention_heads = u("attention.head_count")?;
        let num_key_value_heads = u("attention.head_count_kv")?;

        let pattern = md
            .get(&key("attention.sliding_window_pattern"))
            .ok()
            .and_then(|v| v.to_vec().ok());
        let local_layer_ids = match pattern {
            Some(pattern) => {
                if pattern.len() != num_hidden_layers {
                    bail!(
                        "attention.sliding_window_pattern has {} entries for {num_hidden_layers} layers",
                        pattern.len()
                    )
                }
                pattern
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| match v {
                        Value::Bool(b) => *b,
                        Value::U8(n) => *n != 0,
                        Value::I8(n) => *n != 0,
                        Value::U32(n) => *n != 0,
                        Value::I32(n) => *n != 0,
                        _ => true,
                    })
                    .map(|(i, _)| i)
                    .collect()
            },
            None => {
                let block =
                    u("attention.n_layers_per_attn_res_block").unwrap_or(default_attn_res_block());
                if block == 0 {
                    bail!("attention.n_layers_per_attn_res_block must be positive")
                }
                (0..num_hidden_layers)
                    .filter(|i| (i + 1) % block != 0)
                    .collect()
            },
        };

        let cfg = Self {
            vocab_size,
            unpadded_vocab_size,
            hidden_size: u("embedding_length")?,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim: u("attention.key_length").unwrap_or(default_head_dim()),
            rms_norm_eps: f("attention.layer_norm_rms_epsilon", default_rms_norm_eps()),
            max_position_embeddings: u("context_length").unwrap_or(default_max_positions()),
            eos_token_id: md
                .opt_u32("tokenizer.ggml.eos_token_id")
                .or_else(|| md.opt_u32(&key("eos_token_id")))
                .map(TokenIds::One),

            d_rel: u("attention.relative_length").unwrap_or(default_d_rel()),
            rel_extent: u("attention.relative_extent").unwrap_or(default_rel_extent()),
            log_scaling_n_floor: u("log_scaling.n_floor").unwrap_or(default_log_scaling_n_floor()),
            log_scaling_alpha: f("log_scaling.alpha", default_log_scaling_alpha()),
            q_bias: md.opt_u32(&key("attention.q_bias")).is_some_and(|v| v != 0),
            o_bias: md.opt_u32(&key("attention.o_bias")).is_some_and(|v| v != 0),
            use_value_norm_no_gamma: !md
                .opt_u32(&key("attention.value_norm_gamma"))
                .is_some_and(|v| v != 0),
            qk_l2_clip_threshold: f("attention.qk_clip", default_qk_clip()),
            rel_l2_clip_threshold: f("attention.relative_clip", default_rel_clip()),
            rope_dimension_count: u("rope.dimension_count").unwrap_or(0),

            local_layer_ids,
            sliding_window: u("attention.sliding_window").unwrap_or(default_sliding_window()),
            sconv_kernel_size: u("shortconv.l_cache").unwrap_or(default_sconv_kernel()),
            n_layers_per_attn_res_block: u("attention.n_layers_per_attn_res_block")
                .unwrap_or(default_attn_res_block()),
            attn_res_normalize_values: !md
                .opt_u32(&key("attention.res_normalize_values"))
                .is_some_and(|v| v == 0),

            num_experts: u("expert_count")?,
            num_experts_per_tok: u("expert_used_count")?,
            n_shared_experts: u("expert_shared_count").unwrap_or(0),
            moe_intermediate_size: u("expert_feed_forward_length")?,
            route_scale: f("expert_weights_scale", default_route_scale()),
            gate_softcap: f("expert_gate_softcap", default_gate_softcap()),
            up_softcap: f("expert_up_softcap", default_up_softcap()),
            use_gate_bias: !md
                .opt_u32(&key("expert_use_gate_bias"))
                .is_some_and(|v| v == 0),
            final_logit_softcapping: f("final_logit_softcapping", default_final_logit_softcap()),

            loop_config: LoopConfig {
                core_start: u("loop.start")?,
                core_end: u("loop.end")?,
                num_passes: u("loop.count")?,
                gate_rank: u("loop.gate_rank")?,
                is_varloop: md.opt_u32(&key("loop.varloop")).is_some_and(|v| v != 0),
            },
            block_size: u("block_size").unwrap_or(default_block_size()),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.vocab_size < self.unpadded_vocab_size {
            bail!(
                "invalid vocab sizes: {} / {}",
                self.vocab_size,
                self.unpadded_vocab_size
            )
        }
        if self.hidden_size == 0 || self.num_hidden_layers == 0 {
            bail!("hidden_size and num_hidden_layers must be positive")
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.num_attention_heads % self.num_key_value_heads != 0
        {
            bail!(
                "num_attention_heads {} must be a positive multiple of num_key_value_heads {}",
                self.num_attention_heads,
                self.num_key_value_heads
            )
        }
        if self.head_dim == 0 || self.rope_dimension_count != 0 {
            bail!(
                "invalid head_dim {} or non-zero RoPE dim {}",
                self.head_dim,
                self.rope_dimension_count
            )
        }
        for (name, v) in [
            ("rms_norm_eps", self.rms_norm_eps),
            ("log_scaling_alpha", self.log_scaling_alpha),
            ("qk_l2_clip_threshold", self.qk_l2_clip_threshold),
            ("rel_l2_clip_threshold", self.rel_l2_clip_threshold),
            ("route_scale", self.route_scale),
            ("gate_softcap", self.gate_softcap),
            ("up_softcap", self.up_softcap),
            ("final_logit_softcapping", self.final_logit_softcapping),
        ] {
            if !v.is_finite() || v <= 0.0 {
                bail!("{name} must be finite and positive, got {v}")
            }
        }
        if self.log_scaling_n_floor == 0 || self.d_rel == 0 || self.rel_extent == 0 {
            bail!("log_scaling_n_floor, d_rel and rel_extent must be positive")
        }
        if self.sliding_window == 0
            || self.sconv_kernel_size == 0
            || self.n_layers_per_attn_res_block == 0
        {
            bail!("sliding_window, sconv_kernel_size and attn_res block size must be positive")
        }
        if self.local_layer_ids.is_empty()
            || self
                .local_layer_ids
                .iter()
                .any(|&i| i >= self.num_hidden_layers)
        {
            bail!("invalid local_layer_ids: {:?}", self.local_layer_ids)
        }
        if self.num_experts == 0 || self.n_shared_experts >= self.num_experts {
            bail!(
                "invalid expert counts: {} routed, {} shared",
                self.num_experts,
                self.n_shared_experts
            )
        }
        if !(1..=self.num_experts).contains(&self.num_experts_per_tok) {
            bail!(
                "num_experts_per_tok {} must be in [1, {}]",
                self.num_experts_per_tok,
                self.num_experts
            )
        }
        if self.moe_intermediate_size == 0 {
            bail!("moe_intermediate_size must be positive")
        }
        if self.loop_config.core_start >= self.loop_config.core_end
            || self.loop_config.core_end > self.num_hidden_layers
        {
            bail!(
                "loop range {}..{} is invalid for {} layers",
                self.loop_config.core_start,
                self.loop_config.core_end,
                self.num_hidden_layers
            )
        }
        if self.loop_config.num_passes == 0 || self.loop_config.gate_rank == 0 {
            bail!("loop num_passes and gate_rank must be positive")
        }
        Ok(())
    }

    pub fn visits_for_layer(&self, layer: usize) -> usize {
        if (self.loop_config.core_start..self.loop_config.core_end).contains(&layer) {
            self.loop_config.num_passes
        } else {
            1
        }
    }

    pub fn visits_per_weight_layer(&self) -> usize {
        self.loop_config.num_passes.max(1)
    }

    pub fn is_local_layer(&self, layer: usize) -> bool {
        self.local_layer_ids.contains(&layer)
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id.as_ref().and_then(TokenIds::first)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    const RELEASED_CONFIG: &str = r#"{
        "model_type": "inkling2_loop",
        "eos_token_id": 200006,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "model_max_length": 1048576,
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "d_rel": 16,
            "rel_extent": 1024,
            "q_bias": false,
            "o_bias": false,
            "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-06,
            "use_value_norm_no_gamma": true,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
            "sconv_kernel_size": 4,
            "unpadded_vocab_size": 200058,
            "final_logit_softcapping": 30.0,
            "swa_head_dim": 128,
            "swa_num_attention_heads": 24,
            "swa_num_key_value_heads": 8,
            "sliding_window_size": 1024,
            "n_layers_per_attn_res_block": 6,
            "attn_res_normalize_values": true,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "n_shared_experts": 0,
            "intermediate_size": 1152,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": true,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": false
            }
        }
    }"#;

    fn released_gguf_metadata() -> HashMap<String, Value> {
        let u = |v: u32| Value::U32(v);
        let pattern: Vec<Value> = (0..24)
            .map(|i| if (i + 1) % 6 == 0 { u(0) } else { u(1) })
            .collect();
        let heads: Vec<Value> = vec![u(24); 24];
        let kv_heads: Vec<Value> = vec![u(8); 24];
        let mut md: HashMap<String, Value> = [
            ("block_count", u(24)),
            ("embedding_length", u(2304)),
            ("attention.head_count", Value::Array(heads)),
            ("attention.head_count_kv", Value::Array(kv_heads)),
            ("attention.key_length", u(128)),
            ("vocab_size", u(201_024)),
            ("vocab_size_unpadded", u(200_058)),
            ("expert_count", u(128)),
            ("expert_used_count", u(8)),
            ("expert_feed_forward_length", u(1152)),
            ("loop.start", u(6)),
            ("loop.end", u(18)),
            ("loop.count", u(3)),
            ("loop.gate_rank", u(64)),
            ("attention.sliding_window", u(1024)),
            ("shortconv.l_cache", u(4)),
            ("attention.relative_length", u(16)),
            ("attention.relative_extent", u(1024)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("attention.qk_clip", Value::F32(22.627_417)),
            ("attention.relative_clip", Value::F32(8.0)),
            ("rope.dimension_count", u(0)),
            ("attention.sliding_window_pattern", Value::Array(pattern)),
            ("log_scaling.n_floor", u(8192)),
            ("log_scaling.alpha", Value::F32(0.1)),
            ("expert_weights_scale", Value::F32(8.0)),
            ("expert_gate_softcap", Value::F32(4.0)),
            ("expert_up_softcap", Value::F32(25.0)),
            ("final_logit_softcapping", Value::F32(30.0)),
            ("context_length", u(1_048_576)),
        ]
        .into_iter()
        .map(|(k, v)| (format!("inkling2_loop.{k}"), v))
        .collect();
        md.insert(
            "general.architecture".into(),
            Value::String("inkling2_loop".into()),
        );
        md.insert("tokenizer.ggml.eos_token_id".into(), u(200_006));
        md.insert(
            "tokenizer.ggml.tokens".into(),
            Value::Array(vec![Value::String(String::new()); 201_024]),
        );
        md
    }

    #[test]
    fn parses_released_config() {
        let cfg = Inkling2Config::from_json(RELEASED_CONFIG).unwrap();
        assert_eq!(cfg.hidden_size, 2304);
        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.num_experts, 128);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert_eq!(cfg.local_layer_ids.len(), 20);
        assert_eq!(cfg.eos_token_id(), Some(200_006));
        assert_eq!(cfg.loop_config.num_passes, 3);
    }

    #[test]
    fn loop_visits() {
        let cfg = Inkling2Config::from_json(RELEASED_CONFIG).unwrap();
        assert_eq!(cfg.visits_for_layer(0), 1);
        assert_eq!(cfg.visits_for_layer(5), 1);
        assert_eq!(cfg.visits_for_layer(6), 3);
        assert_eq!(cfg.visits_for_layer(17), 3);
        assert_eq!(cfg.visits_for_layer(18), 1);
        assert_eq!(cfg.visits_for_layer(23), 1);
        assert_eq!(cfg.visits_per_weight_layer(), 3);
    }

    #[test]
    fn gguf_metadata_matches_hf_config() {
        let gguf = Inkling2Config::from_gguf(&released_gguf_metadata()).unwrap();
        let hf = Inkling2Config::from_json(RELEASED_CONFIG).unwrap();
        assert_eq!(gguf.vocab_size, hf.vocab_size);
        assert_eq!(gguf.unpadded_vocab_size, hf.unpadded_vocab_size);
        assert_eq!(gguf.hidden_size, hf.hidden_size);
        assert_eq!(gguf.num_hidden_layers, hf.num_hidden_layers);
        assert_eq!(gguf.num_attention_heads, hf.num_attention_heads);
        assert_eq!(gguf.num_key_value_heads, hf.num_key_value_heads);
        assert_eq!(gguf.head_dim, hf.head_dim);
        assert!(close(gguf.rms_norm_eps, hf.rms_norm_eps));
        assert_eq!(gguf.max_position_embeddings, hf.max_position_embeddings);
        assert_eq!(gguf.eos_token_id(), hf.eos_token_id());
        assert_eq!(gguf.d_rel, hf.d_rel);
        assert_eq!(gguf.rel_extent, hf.rel_extent);
        assert_eq!(gguf.log_scaling_n_floor, hf.log_scaling_n_floor);
        assert!(close(gguf.log_scaling_alpha, hf.log_scaling_alpha));
        assert!(close(gguf.qk_l2_clip_threshold, hf.qk_l2_clip_threshold));
        assert!(close(gguf.rel_l2_clip_threshold, hf.rel_l2_clip_threshold));
        assert_eq!(gguf.rope_dimension_count, hf.rope_dimension_count);
        assert_eq!(gguf.local_layer_ids, hf.local_layer_ids);
        assert_eq!(gguf.sliding_window, hf.sliding_window);
        assert_eq!(gguf.sconv_kernel_size, hf.sconv_kernel_size);
        assert_eq!(
            gguf.n_layers_per_attn_res_block,
            hf.n_layers_per_attn_res_block
        );
        assert_eq!(gguf.num_experts, hf.num_experts);
        assert_eq!(gguf.num_experts_per_tok, hf.num_experts_per_tok);
        assert_eq!(gguf.moe_intermediate_size, hf.moe_intermediate_size);
        assert!(close(gguf.route_scale, hf.route_scale));
        assert!(close(gguf.gate_softcap, hf.gate_softcap));
        assert!(close(gguf.up_softcap, hf.up_softcap));
        assert!(close(
            gguf.final_logit_softcapping,
            hf.final_logit_softcapping
        ));
        assert_eq!(gguf.loop_config, hf.loop_config);
        assert_eq!(gguf.visits_per_weight_layer(), 3);
    }

    #[test]
    fn gguf_rejects_wrong_architecture() {
        let mut md = released_gguf_metadata();
        md.insert("general.architecture".into(), Value::String("llama".into()));
        let err = Inkling2Config::from_gguf(&md).unwrap_err().to_string();
        assert!(
            err.contains("expected GGUF architecture inkling2_loop"),
            "{err}"
        );
    }

    #[test]
    fn gguf_reports_missing_required_key() {
        let mut md = released_gguf_metadata();
        md.remove("inkling2_loop.loop.count");
        let err = Inkling2Config::from_gguf(&md).unwrap_err().to_string();
        assert!(err.contains("loop.count"), "{err}");
    }

    #[test]
    fn gguf_without_pattern_uses_layer_block() {
        let mut md = released_gguf_metadata();
        md.remove("inkling2_loop.attention.sliding_window_pattern");
        let cfg = Inkling2Config::from_gguf(&md).unwrap();
        assert_eq!(cfg.local_layer_ids.len(), 20);
        assert!(!cfg.is_local_layer(5));
        assert!(cfg.is_local_layer(4));
    }

    #[test]
    fn accepts_plan_aliases_and_bare_text_config() {
        let json = r#"{
            "model_type": "inkling2_loop_text",
            "hidden_size": 256, "num_hidden_layers": 6, "vocab_size": 512,
            "vocab_size_unpadded": 512,
            "num_attention_heads": 8, "num_key_value_heads": 2,
            "num_experts": 16, "num_experts_per_tok": 4,
            "moe_intermediate_size": 64, "sliding_window": 32,
            "final_logit_softcap": 20.0, "gate_softcap": 3.0, "up_softcap": 20.0,
            "loop_start": 2, "loop_end": 4, "num_passes": 2, "gate_rank": 16,
            "local_layer_ids": [0, 1, 2, 3, 4]
        }"#;
        let cfg = Inkling2Config::from_json(json).unwrap();
        assert_eq!(cfg.num_experts, 16);
        assert_eq!(cfg.moe_intermediate_size, 64);
        assert_eq!(cfg.sliding_window, 32);
        assert_eq!(cfg.final_logit_softcapping, 20.0);
        assert_eq!(cfg.gate_softcap, 3.0);
        assert_eq!(cfg.up_softcap, 20.0);
        assert_eq!(
            cfg.loop_config,
            LoopConfig {
                core_start: 2,
                core_end: 4,
                num_passes: 2,
                gate_rank: 16,
                is_varloop: false,
            }
        );
    }

    #[test]
    fn rejects_wrong_model_type() {
        let bad = RELEASED_CONFIG.replace("inkling2_loop_text", "some_other_model");
        let err = Inkling2Config::from_json(&bad).unwrap_err().to_string();
        assert!(err.contains("expected model_type inkling2_loop"), "{err}");
    }

    #[test]
    fn rejects_invalid_invariants() {
        let bad =
            RELEASED_CONFIG.replace("\"num_experts_per_tok\": 8", "\"num_experts_per_tok\": 129");
        let err = Inkling2Config::from_json(&bad).unwrap_err().to_string();
        assert!(err.contains("num_experts_per_tok"), "{err}");
        let bad = RELEASED_CONFIG.replace("\"core_end\": 18", "\"core_end\": 25");
        let err = Inkling2Config::from_json(&bad).unwrap_err().to_string();
        assert!(err.contains("loop range"), "{err}");
    }
}
