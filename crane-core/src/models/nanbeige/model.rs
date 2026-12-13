use std::io::Write;

use anyhow::{Error as E, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Activation, VarBuilder};
use candle_transformers::generation::LogitsProcessor;
use tokenizers::Tokenizer;

use crate::generation::based::ModelForCausalLM;
use crate::generation::GenerationConfig;
use crate::models::modules::attention::{AttentionConfig, RopeMode};
use crate::models::modules::rotary::RotaryEmbedding;
use crate::models::modules::transformer::TransformerBlock;
use crate::models::with_tracing::{linear_no_bias, Linear, RmsNorm};
use crate::utils::token_output_stream::TokenOutputStream;
use crate::utils::utils;

#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_num_loops")]
    pub num_loops: usize,
    #[serde(default)]
    pub skip_loop_final_norm: bool,
    #[serde(default)]
    pub use_cache: bool,
}

fn default_rope_theta() -> f64 {
    10000.0
}
fn default_rms_norm_eps() -> f64 {
    1e-6
}
fn default_hidden_act() -> Activation {
    Activation::Silu
}
fn default_num_loops() -> usize {
    1
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }
}

struct NanbeigeInner {
    embed_tokens: candle_nn::Embedding,
    /// Logical layers: num_physical_layers * num_loops.
    /// Each logical layer owns its own KV cache; weights are shared across loops via Tensor Arc clones.
    layers: Vec<TransformerBlock>,
    norm: RmsNorm,
    rotary_emb: RotaryEmbedding,
    device: Device,
    dtype: DType,
    num_physical_layers: usize,
    num_loops: usize,
    skip_loop_final_norm: bool,
}

impl NanbeigeInner {
    fn new(cfg: &Config, vb: &VarBuilder) -> candle_core::Result<Self> {
        let vb_m = vb.pp("model");
        let embed_tokens =
            candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, vb_m.pp("embed_tokens"))?;
        let head_dim = cfg.head_dim();
        let rotary_emb = RotaryEmbedding::new(
            head_dim,
            cfg.max_position_embeddings,
            cfg.rope_theta,
            vb_m.device(),
        )?;
        let attn_cfg = AttentionConfig {
            dim: cfg.hidden_size,
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim,
            qkv_bias: cfg.attention_bias,
            o_bias: cfg.attention_bias,
            rope_mode: RopeMode::HalfSplit,
            use_qk_norm: false,
            norm_eps: cfg.rms_norm_eps,
        };

        let num_loops = cfg.num_loops.max(1);
        let mut physical_layers = Vec::with_capacity(cfg.num_hidden_layers);
        let vb_l = vb_m.pp("layers");
        for layer_idx in 0..cfg.num_hidden_layers {
            let layer = TransformerBlock::new(
                &attn_cfg,
                cfg.intermediate_size,
                cfg.hidden_act,
                vb_l.pp(layer_idx),
            )?;
            physical_layers.push(layer);
        }

        // Build logical layers: loop 0 uses the physical layers, further loops clone them
        // (weights shared, KV caches reset).
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers * num_loops);
        for loop_idx in 0..num_loops {
            for layer_idx in 0..cfg.num_hidden_layers {
                if loop_idx == 0 {
                    // move physical layer into logical list
                    // we'll push clones for loop 0 later; to avoid move issues, clone all loops uniformly
                    layers.push(physical_layers[layer_idx].clone());
                } else {
                    layers.push(physical_layers[layer_idx].clone());
                }
            }
        }
        // drop physical_layers (their weights are Arc-shared with clones)
        drop(physical_layers);

        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_m.pp("norm"))?;
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            rotary_emb,
            device: vb.device().clone(),
            dtype: vb.dtype(),
            num_physical_layers: cfg.num_hidden_layers,
            num_loops,
            skip_loop_final_norm: cfg.skip_loop_final_norm,
        })
    }

    fn forward(
        &mut self,
        input_ids: &Tensor,
        seqlen_offset: usize,
        attn_mask: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        let (_b_size, seq_len) = input_ids.dims2()?;
        let mut xs = self.embed_tokens.forward(input_ids)?;
        let (cos, sin) = self.rotary_emb.forward(seqlen_offset, seq_len)?;
        let cos = cos.to_dtype(self.dtype)?;
        let sin = sin.to_dtype(self.dtype)?;

        for loop_idx in 0..self.num_loops {
            for layer_idx in 0..self.num_physical_layers {
                let logical = loop_idx * self.num_physical_layers + layer_idx;
                xs = self.layers[logical].forward(&xs, Some((&cos, &sin)), attn_mask)?;
            }
            if !self.skip_loop_final_norm {
                xs = xs.apply(&self.norm)?;
            }
        }
        if self.skip_loop_final_norm {
            xs = xs.apply(&self.norm)?;
        }
        Ok(xs)
    }

    fn clear_kv_cache(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.clear_kv_cache();
        }
    }
}

pub struct Model {
    inner: NanbeigeInner,
    lm_head: Linear,
    pub device: Device,
    pub dtype: DType,
    pub tokenizer: TokenOutputStream,
    max_position_embeddings: usize,
    eos_token_id: Option<u32>,
    eos_token_str: String,
    cfg: Config,
}

impl Model {
    pub fn new(model_path: &str, device: &Device, dtype: &DType) -> Result<Self> {
        let tokenizer_path = std::path::Path::new(model_path).join("tokenizer.json");
        if !tokenizer_path.exists() {
            anyhow::bail!("Tokenizer not found at {}", tokenizer_path.display());
        }
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(E::msg)?;

        let config_path = std::path::Path::new(model_path).join("config.json");
        let config_data = std::fs::read(&config_path)?;
        let cfg: Config = serde_json::from_slice(&config_data)?;

        let filenames = utils::get_safetensors_files(model_path)?;
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&filenames, *dtype, device)? };

        let inner = NanbeigeInner::new(&cfg, &vb)?;
        let lm_head = if cfg.tie_word_embeddings {
            Linear::from_weights(inner.embed_tokens.embeddings().clone(), None)
        } else if vb.contains_tensor("lm_head.weight") {
            linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))?
        } else {
            Linear::from_weights(inner.embed_tokens.embeddings().clone(), None)
        };

        // Resolve EOS: prefer config-provided token id; fall back to common strings.
        let eos_token_id = {
            // try read eos_token_id from raw config json
            let raw: serde_json::Value = serde_json::from_slice(&config_data).unwrap_or_default();
            raw.get("eos_token_id")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32)
        };
        let eos_token_str = if tokenizer.token_to_id("<|im_end|>").is_some() {
            "<|im_end|>".to_string()
        } else if tokenizer.token_to_id("</s>").is_some() {
            "</s>".to_string()
        } else {
            "<|im_end|>".to_string()
        };

        Ok(Self {
            inner,
            lm_head,
            device: device.clone(),
            dtype: *dtype,
            tokenizer: TokenOutputStream::new(tokenizer),
            max_position_embeddings: cfg.max_position_embeddings,
            eos_token_id,
            eos_token_str,
            cfg,
        })
    }

    pub fn max_position_embeddings(&self) -> usize {
        self.max_position_embeddings
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn forward_step(&mut self, input_ids: &[u32], start_pos: usize) -> candle_core::Result<Tensor> {
        let input = Tensor::new(input_ids, &self.device)?.unsqueeze(0)?;
        let (_b, seq_len) = input.dims2()?;
        let logits = self.inner.forward(&input, start_pos, None)?;
        logits.narrow(1, seq_len - 1, 1)?.apply(&self.lm_head)
    }

    pub fn clear_kv_cache(&mut self) {
        self.inner.clear_kv_cache();
    }

    pub fn warmup(&mut self) {
        let _ = self.generate(
            &[1, 2, 3],
            &GenerationConfig::with_max_tokens(4),
            None,
        );
    }

    fn eos_id(&self) -> Option<u32> {
        if let Some(id) = self.eos_token_id {
            return Some(id);
        }
        self.tokenizer.get_token(&self.eos_token_str)
    }

    pub fn generate(
        &mut self,
        input_ids: &[u32],
        config: &GenerationConfig,
        mut streamer: Option<&mut dyn crate::generation::streamer::TokenStreamer>,
    ) -> Result<Vec<u32>> {
        self.tokenizer.clear();
        self.clear_kv_cache();
        let mut logits_processor = LogitsProcessor::new(1024, config.temperature, config.top_p);
        let mut tokens = input_ids.to_vec();
        std::io::stdout().flush()?;
        let mut generated_tokens = 0usize;
        let eos_token = self.eos_id();
        let start_gen = std::time::Instant::now();
        for index in 0..config.max_new_tokens {
            let context_size = if index > 0 { 1 } else { tokens.len() };
            let start_pos = tokens.len().saturating_sub(context_size);
            let ctxt = &tokens[start_pos..];
            let input = Tensor::new(ctxt, &self.device)?.unsqueeze(0)?;
            let hs = self.inner.forward(&input, start_pos, None)?;
            let logits = hs.narrow(1, hs.dim(1)? - 1, 1)?.apply(&self.lm_head)?;
            let logits = logits.squeeze(0)?.squeeze(0)?.to_dtype(DType::F32)?;
            let logits = if config.repetition_penalty == 1. {
                logits
            } else {
                let start_at = tokens.len().saturating_sub(config.repeat_last_n);
                candle_transformers::utils::apply_repeat_penalty(
                    &logits,
                    config.repetition_penalty,
                    &tokens[start_at..],
                )?
            };
            let next_token = logits_processor.sample(&logits)?;
            tokens.push(next_token);
            generated_tokens += 1;

            if let Some(eos) = eos_token {
                if next_token == eos {
                    if let Some(ref mut s) = streamer {
                        s.finalize()?;
                    }
                    break;
                }
            }

            if let Some(ref mut s) = streamer {
                s.append(next_token)?;
            }
        }
        let dt = start_gen.elapsed();
        if config.report_speed {
            println!(
                "\n{generated_tokens} tokens generated ({:.2} token/s)\n",
                generated_tokens as f64 / dt.as_secs_f64(),
            );
        }
        Ok(tokens)
    }
}

impl ModelForCausalLM for Model {
    fn device(&self) -> &Device {
        &self.device
    }

    fn generate(
        &mut self,
        input_ids: &[u32],
        config: &GenerationConfig,
        streamer: Option<&mut dyn crate::generation::streamer::TokenStreamer>,
    ) -> Result<Vec<u32>> {
        Model::generate(self, input_ids, config, streamer)
    }
}
