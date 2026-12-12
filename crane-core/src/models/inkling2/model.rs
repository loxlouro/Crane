// SPDX-License-Identifier: MIT

//! Skeleton of the Inkling2 model: GGUF metadata loading and the per-visit
//! cache layout. Weight loading and the forward math are added in M2.

use std::collections::HashMap;
use std::path::Path;

use candle_core::quantized::gguf_file::Value;
use candle_core::{DType, Device, Result, Tensor, bail};

use super::config::Inkling2Config;

/// Number of executions of each weight layer, in layer order: one for
/// prelude/coda, `num_passes` for the looping core.
#[must_use]
pub fn visit_layout(cfg: &Inkling2Config) -> Vec<usize> {
    (0..cfg.num_hidden_layers)
        .map(|layer| cfg.visits_for_layer(layer))
        .collect()
}

/// Short causal-conv state (the last `sconv_kernel_size - 1` K/V columns).
pub struct ConvState {
    pub k: Tensor,
    pub v: Tensor,
}

impl ConvState {
    fn new(cfg: &Inkling2Config, dtype: DType, device: &Device) -> Result<Self> {
        let shape = (
            cfg.num_key_value_heads,
            cfg.sconv_kernel_size.saturating_sub(1),
            cfg.head_dim,
        );
        Ok(Self {
            k: Tensor::zeros(shape, dtype, device)?,
            v: Tensor::zeros(shape, dtype, device)?,
        })
    }

    fn reset(&mut self) -> Result<()> {
        let k = self.k.zeros_like()?;
        let v = self.v.zeros_like()?;
        self.k = k;
        self.v = v;
        Ok(())
    }
}

/// State of one visit of a weight layer. A core layer has a separate cache
/// for each pass; KV tensors are filled by the M2 forward path.
pub struct VisitCache {
    pub conv: ConvState,
    pub kv_k: Option<Tensor>,
    pub kv_v: Option<Tensor>,
    pub cached: usize,
}

impl VisitCache {
    fn new(cfg: &Inkling2Config, dtype: DType, device: &Device) -> Result<Self> {
        Ok(Self {
            conv: ConvState::new(cfg, dtype, device)?,
            kv_k: None,
            kv_v: None,
            cached: 0,
        })
    }

    /// Start a fresh sequence in this visit.
    pub fn reset(&mut self) -> Result<()> {
        self.kv_k = None;
        self.kv_v = None;
        self.cached = 0;
        self.conv.reset()
    }
}

/// All visits of one weight layer.
pub struct LayerCache {
    pub layer: usize,
    pub visits: Vec<VisitCache>,
}

impl LayerCache {
    /// Allocate the cache of weight layer `layer`.
    pub fn new(cfg: &Inkling2Config, layer: usize, dtype: DType, device: &Device) -> Result<Self> {
        let visits = (0..cfg.visits_for_layer(layer))
            .map(|_| VisitCache::new(cfg, dtype, device))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { layer, visits })
    }

    /// Cache slot for `pass` (core layers have one slot per pass).
    #[must_use]
    pub fn visit(&self, pass: usize) -> Option<&VisitCache> {
        self.visits.get(pass)
    }

    #[must_use]
    pub fn visit_mut(&mut self, pass: usize) -> Option<&mut VisitCache> {
        self.visits.get_mut(pass)
    }

    /// Reset every visit of this layer.
    pub fn reset(&mut self) -> Result<()> {
        for visit in &mut self.visits {
            visit.reset()?;
        }
        Ok(())
    }
}

/// Model shell: config, compute dtype and the allocated per-visit cache
/// layout. Weights and the forward math are added in M2.
pub struct Model {
    cfg: Inkling2Config,
    caches: Vec<LayerCache>,
    seen: usize,
    device: Device,
    dtype: DType,
}

fn compute_dtype(device: &Device) -> DType {
    if device.is_cuda() {
        DType::BF16
    } else if device.is_cpu() {
        DType::F32
    } else {
        DType::F16
    }
}

impl Model {
    /// Allocate the cache layout for a parsed config, without weight I/O.
    pub fn from_config(cfg: Inkling2Config, device: &Device) -> Result<Self> {
        let dtype = compute_dtype(device);
        let caches = (0..cfg.num_hidden_layers)
            .map(|layer| LayerCache::new(&cfg, layer, dtype, device))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            cfg,
            caches,
            seen: 0,
            device: device.clone(),
            dtype,
        })
    }

    /// Build the same shell from GGUF metadata, without reading tensors.
    pub fn from_metadata(md: &HashMap<String, Value>, device: &Device) -> Result<Self> {
        Self::from_config(Inkling2Config::from_gguf(md)?, device)
    }

    /// Open a GGUF file, parse its metadata and allocate the cache layout.
    /// Tensor-to-layer mapping and weight loading follow in M2.
    pub fn load_gguf(path: &Path, device: &Device) -> Result<Self> {
        let mmap = crate::quantized::gguf_file::mmap_gguf_file(path).map_err(|e| {
            candle_core::Error::Msg(format!("cannot open GGUF {}: {e}", path.display()))
        })?;
        let (ct, _) = crate::quantized::extended_gguf::read_content(mmap.as_ref())?;
        for name in ["token_embd.weight", "output.weight"] {
            if !ct.tensor_infos.contains_key(name) {
                bail!("GGUF {} is missing {name}", path.display())
            }
        }
        Self::from_metadata(&ct.metadata, device)
    }

    #[must_use]
    pub fn config(&self) -> &Inkling2Config {
        &self.cfg
    }

    #[must_use]
    pub fn caches(&self) -> &[LayerCache] {
        &self.caches
    }

    /// Cache slot of weight layer `layer` on pass `pass`.
    #[must_use]
    pub fn visit_cache(&self, layer: usize, pass: usize) -> Option<&VisitCache> {
        self.caches.get(layer)?.visit(pass)
    }

    pub fn visit_cache_mut(&mut self, layer: usize, pass: usize) -> Option<&mut VisitCache> {
        self.caches.get_mut(layer)?.visit_mut(pass)
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    #[must_use]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    #[must_use]
    pub fn seen_tokens(&self) -> usize {
        self.seen
    }

    /// Drop every cache, starting a new sequence.
    pub fn reset(&mut self) -> Result<()> {
        for cache in &mut self.caches {
            cache.reset()?;
        }
        self.seen = 0;
        Ok(())
    }

    /// The attention/loop/MoE math is implemented in M2.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Tensor> {
        if tokens.is_empty() {
            bail!("inkling2: forward needs at least one token")
        }
        bail!("inkling2: forward math is not implemented yet (M2)")
    }
}

/// GGUF-loaded Inkling2 model together with its tokenizer and stop tokens.
pub struct TextModel {
    pub tokenizer: tokenizers::Tokenizer,
    eos_token_ids: Vec<u32>,
    pub inner: Model,
}

impl TextModel {
    /// Load config, per-visit caches, tokenizer and EOS ids from a GGUF file.
    ///
    /// # Errors
    ///
    /// Returns an error if the GGUF cannot be read, has no usable tokenizer,
    /// or its metadata does not describe an `inkling2_loop` model.
    pub fn from_gguf_file(path: &Path, device: &Device) -> anyhow::Result<Self> {
        use crate::utils::tokenizer_utils::resolve_gguf_tokenizer;

        let mmap = crate::quantized::gguf_file::mmap_gguf_file(path)?;
        let (ct, _) = crate::quantized::extended_gguf::read_content(mmap.as_ref())?;
        let tokenizer = resolve_gguf_tokenizer(&ct, path)?;
        let mut eos_token_ids = Vec::new();
        if let Some(id) = ct
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.to_u32().ok())
        {
            eos_token_ids.push(id);
        }
        drop(mmap);

        let inner = Model::load_gguf(path, device)?;
        if eos_token_ids.is_empty()
            && let Some(id) = inner.config().eos_token_id()
        {
            eos_token_ids.push(id);
        }
        Ok(Self {
            tokenizer,
            eos_token_ids,
            inner,
        })
    }

    #[must_use]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Run one forward pass; the full math is still gated behind M2.
    ///
    /// # Errors
    ///
    /// Returns an error if the forward pass fails.
    pub fn forward_step(&mut self, tokens: &[u32]) -> Result<Tensor> {
        self.inner.forward(tokens)
    }

    /// Reset every per-visit cache, starting a fresh sequence.
    ///
    /// # Errors
    ///
    /// Returns an error if a cache could not be reset.
    pub fn reset(&mut self) -> Result<()> {
        self.inner.reset()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_cfg() -> Inkling2Config {
        Inkling2Config::from_json(
            r#"{
                "model_type": "inkling2_loop_text",
                "vocab_size": 512, "vocab_size_unpadded": 512,
                "hidden_size": 32, "num_hidden_layers": 6,
                "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 8,
                "sconv_kernel_size": 4, "sliding_window": 16,
                "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
                "loop_start": 2, "loop_end": 4, "num_passes": 2, "gate_rank": 8,
                "local_layer_ids": [0, 1, 2, 3, 4, 5]
            }"#,
        )
        .unwrap()
    }

    fn small_metadata() -> HashMap<String, Value> {
        let u = |v: u32| Value::U32(v);
        let md: HashMap<String, Value> = [
            ("block_count", u(6)),
            ("embedding_length", u(32)),
            ("attention.head_count", u(8)),
            ("attention.head_count_kv", u(2)),
            ("attention.key_length", u(8)),
            ("vocab_size", u(512)),
            ("expert_count", u(8)),
            ("expert_used_count", u(2)),
            ("expert_feed_forward_length", u(16)),
            ("loop.start", u(2)),
            ("loop.end", u(4)),
            ("loop.count", u(2)),
            ("loop.gate_rank", u(8)),
        ]
        .into_iter()
        .map(|(k, v)| (format!("inkling2_loop.{k}"), v))
        .collect();
        let mut md = md;
        md.insert(
            "general.architecture".into(),
            Value::String("inkling2_loop".into()),
        );
        md
    }

    fn all_zero(t: &Tensor) -> bool {
        t.flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|&v| v == 0.0)
    }

    #[test]
    fn visit_layout_matches_loop_range() {
        let cfg = small_cfg();
        assert_eq!(visit_layout(&cfg), vec![1, 1, 2, 2, 1, 1]);
        assert_eq!(visit_layout(&cfg).iter().sum::<usize>(), 8);
    }

    #[test]
    fn model_shell_allocates_per_visit_state() {
        let model = Model::from_config(small_cfg(), &Device::Cpu).unwrap();
        assert_eq!(model.caches().len(), 6);
        assert_eq!(model.caches()[0].visits.len(), 1);
        assert_eq!(model.caches()[2].visits.len(), 2);
        assert_eq!(model.caches()[3].visits.len(), 2);
        assert_eq!(model.caches()[5].visits.len(), 1);
        assert_eq!(model.seen_tokens(), 0);
        assert_eq!(model.dtype(), DType::F32);
        assert!(model.device().is_cpu());
        for cache in model.caches() {
            for visit in &cache.visits {
                assert_eq!(visit.conv.k.dims(), &[2, 3, 8]);
                assert_eq!(visit.conv.v.dims(), &[2, 3, 8]);
                assert!(visit.kv_k.is_none() && visit.kv_v.is_none());
                assert_eq!(visit.cached, 0);
            }
        }
    }

    #[test]
    fn cache_reset_clears_conv_and_kv() {
        let cfg = small_cfg();
        let mut cache = LayerCache::new(&cfg, 2, DType::F32, &Device::Cpu).unwrap();
        let visit = &mut cache.visits[0];
        let ones = Tensor::ones((2, 3, 8), DType::F32, &Device::Cpu).unwrap();
        visit.kv_k = Some(ones.clone());
        visit.kv_v = Some(ones.clone());
        visit.cached = 4;
        let dirty = (&visit.conv.k + &ones).unwrap();
        visit.conv.k = dirty;
        cache.reset().unwrap();
        assert!(cache.visits.iter().all(|v| {
            v.kv_k.is_none()
                && v.kv_v.is_none()
                && v.cached == 0
                && all_zero(&v.conv.k)
                && all_zero(&v.conv.v)
        }));
    }

    #[test]
    fn visit_cache_is_isolated_per_pass() {
        let mut model = Model::from_config(small_cfg(), &Device::Cpu).unwrap();
        assert!(model.visit_cache(0, 1).is_none());
        assert!(model.visit_cache(6, 0).is_none());
        let ones = Tensor::ones((2, 3, 8), DType::F32, &Device::Cpu).unwrap();
        model.visit_cache_mut(2, 0).unwrap().conv.k = ones;
        assert!(all_zero(&model.visit_cache(2, 1).unwrap().conv.k));
        assert!(!all_zero(&model.visit_cache(2, 0).unwrap().conv.k));
        assert!(all_zero(&model.visit_cache(3, 0).unwrap().conv.k));
    }

    #[test]
    fn shell_from_gguf_metadata() {
        let model = Model::from_metadata(&small_metadata(), &Device::Cpu).unwrap();
        assert_eq!(model.config().num_experts, 8);
        assert_eq!(model.caches().len(), 6);
        assert_eq!(model.caches()[2].visits.len(), 2);
    }

    #[test]
    fn load_gguf_reports_missing_file() {
        let err = Model::load_gguf(Path::new("/missing-inkling2.gguf"), &Device::Cpu)
            .err()
            .expect("missing GGUF must fail")
            .to_string();
        assert!(err.contains("cannot open GGUF"), "{err}");
    }

    #[test]
    fn forward_is_explicitly_deferred_to_m2() {
        let mut model = Model::from_config(small_cfg(), &Device::Cpu).unwrap();
        assert!(
            model
                .forward(&[])
                .unwrap_err()
                .to_string()
                .contains("at least one token")
        );
        assert!(model.forward(&[1]).unwrap_err().to_string().contains("M2"));
        assert_eq!(model.seen_tokens(), 0);
    }
}
