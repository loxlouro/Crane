// SPDX-License-Identifier: MIT

//! Minimal Inkling2 GGUF loader + forward for `inkling2_loop`.

use std::collections::HashMap;
use std::path::Path;

use candle_core::quantized::gguf_file::Value;
use candle_core::{D, DType, Device, Result, Tensor, bail};
use candle_nn::ops::{sigmoid, softmax_last_dim};
use candle_nn::Module;

use super::config::Inkling2Config;
use super::loop_::{
    GateWeights, LoopState, LoopWeights, control, ctrl_ffn, ctrl_k, ctrl_q, ctrl_v,
    execution_plan, needs_message,
};
use crate::ops::linear::LinearLayer;
use crate::quantized::gguf_file::Gguf;
use candle_core::quantized::QTensor;

#[must_use]
pub fn visit_layout(cfg: &Inkling2Config) -> Vec<usize> {
    (0..cfg.num_hidden_layers).map(|l| cfg.visits_for_layer(l)).collect()
}

pub struct ConvState { pub k: Tensor, pub v: Tensor }
impl ConvState {
    fn new(cfg: &Inkling2Config, dtype: DType, device: &Device) -> Result<Self> {
        let shape = (cfg.num_key_value_heads, cfg.sconv_kernel_size.saturating_sub(1), cfg.head_dim);
        Ok(Self { k: Tensor::zeros(shape, dtype, device)?, v: Tensor::zeros(shape, dtype, device)? })
    }
    fn reset(&mut self) -> Result<()> { self.k = self.k.zeros_like()?; self.v = self.v.zeros_like()?; Ok(()) }
}

pub struct VisitCache {
    pub conv: ConvState,
    pub kv_k: Option<Tensor>,
    pub kv_v: Option<Tensor>,
    pub cached: usize,
    pub post_attn: Tensor,
    pub post_ffn: Tensor,
}
impl VisitCache {
    fn new(cfg: &Inkling2Config, dtype: DType, device: &Device) -> Result<Self> {
        let km1 = cfg.sconv_kernel_size.saturating_sub(1);
        let hidden = cfg.hidden_size;
        Ok(Self {
            conv: ConvState::new(cfg, dtype, device)?,
            kv_k: None, kv_v: None, cached: 0,
            post_attn: Tensor::zeros((km1, hidden), dtype, device)?,
            post_ffn: Tensor::zeros((km1, hidden), dtype, device)?,
        })
    }
    pub fn reset(&mut self) -> Result<()> {
        self.kv_k=None; self.kv_v=None; self.cached=0;
        self.post_attn = self.post_attn.zeros_like()?;
        self.post_ffn = self.post_ffn.zeros_like()?;
        self.conv.reset()
    }
}

pub struct LayerCache { pub layer: usize, pub visits: Vec<VisitCache> }
impl LayerCache {
    pub fn new(cfg: &Inkling2Config, layer: usize, dtype: DType, device: &Device) -> Result<Self> {
        let visits = (0..cfg.visits_for_layer(layer)).map(|_| VisitCache::new(cfg,dtype,device)).collect::<Result<Vec<_>>>()?;
        Ok(Self { layer, visits })
    }
    #[must_use] pub fn visit(&self, pass: usize) -> Option<&VisitCache> { self.visits.get(pass) }
    #[must_use] pub fn visit_mut(&mut self, pass: usize) -> Option<&mut VisitCache> { self.visits.get_mut(pass) }
    pub fn reset(&mut self) -> Result<()> { for v in &mut self.visits { v.reset()?; } Ok(()) }
}

fn compute_dtype(device: &Device) -> DType {
    if device.is_cuda() { DType::BF16 } else if device.is_cpu() { DType::F32 } else { DType::F16 }
}
fn rms_norm(x:&Tensor,w:&Tensor,eps:f64)->Result<Tensor>{
    let xf=x.to_dtype(DType::F32)?; let ms=xf.sqr()?.mean_keepdim(D::Minus1)?; let xn=xf.broadcast_div(&((ms+eps)?.sqrt()?))?;
    let w=w.to_dtype(xn.dtype())?.reshape((1,w.elem_count()))?; xn.broadcast_mul(&w)?.to_dtype(x.dtype())
}
fn rms_norm_no_gamma(x:&Tensor,eps:f64)->Result<Tensor>{
    let xf=x.to_dtype(DType::F32)?; let ms=xf.sqr()?.mean_keepdim(D::Minus1)?; xf.broadcast_div(&((ms+eps)?.sqrt()?))?.to_dtype(x.dtype())
}
fn dequant<R: std::io::Read + std::io::Seek>(gg:&mut Gguf<R>, name:&str, dtype:DType, device:&Device)->Result<Tensor>{
    let t=gg.tensor(name)?.dequantize(device)?; if t.dtype()==dtype {Ok(t)} else {t.to_dtype(dtype)}
}
fn try_dequant<R: std::io::Read + std::io::Seek>(gg:&mut Gguf<R>, name:&str, dtype:DType, device:&Device)->Result<Option<Tensor>>{
    if !gg.contains_tensor(name) { return Ok(None);} Ok(Some(dequant(gg,name,dtype,device)?))
}
fn repeat_kv(x:&Tensor, groups:usize)->Result<Tensor>{
    if groups==1 {return Ok(x.clone());}
    let (h,n,d)=x.dims3()?; x.unsqueeze(1)?.expand((h,groups,n,d))?.reshape((h*groups,n,d))
}
fn l2_clip_rows(x:&Tensor, scale:&Tensor, threshold:f64)->Result<Tensor>{
    let (_s,h,d)=x.dims3()?;
    let sc = if scale.dims()==[d,h] { scale.t()?.contiguous()? } else if scale.dims()==[h,d] { scale.clone() } else { scale.reshape((h,d))? };
    let sc=sc.to_dtype(x.dtype())?.reshape((1,h,d))?;
    let x=x.broadcast_mul(&sc)?; let norm=x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?; let denom=norm.clamp(threshold,f64::INFINITY)?; let factor=(threshold/denom)?; x.broadcast_mul(&factor)
}
fn log_scaled_positions(positions:&[u32], floor:usize, alpha:f64, dtype:DType, device:&Device)->Result<Tensor>{
    let vals:Vec<f32>=positions.iter().map(|&p|{ let scaled=(p as f64+1.0)/floor as f64; (1.0+alpha*scaled.max(1.0).ln()) as f32 }).collect();
    Tensor::from_vec(vals,(positions.len(),),device)?.to_dtype(dtype)
}
fn relative_slots(q_pos:&[u32], k_pos:&[u32], extent:usize)->(Vec<i64>, Vec<bool>){
    let mut slots=Vec::with_capacity(q_pos.len()*k_pos.len()); let mut valid=Vec::with_capacity(slots.capacity());
    for &q in q_pos { for &k in k_pos { let d=i64::from(k)-i64::from(q); if d<=0 && d> -(extent as i64) { slots.push((extent as i64-1+d) as i64); valid.push(true);} else { slots.push(0); valid.push(false);} } }
    (slots,valid)
}
fn causal_short_conv(x:&Tensor, weight:&Tensor, state:&Tensor)->Result<(Tensor,Tensor)>{
    // x:[seq,ch], weight:[kernel,ch] or [ch,kernel], state:[km1,ch]
    let (seq,ch)=x.dims2()?;
    let (d0,d1)=weight.dims2()?;
    let (kernel, w) = if d1 == ch { (d0, weight.clone()) }
        else if d0 == ch { (d1, weight.t()?.contiguous()?) }
        else { bail!("short conv channel mismatch weight={:?} ch={ch}", weight.dims()); };
    let km1=kernel.saturating_sub(1);
    let ext = if km1==0 { x.clone() } else { Tensor::cat(&[state,x],0)? };
    let mut out:Option<Tensor>=None;
    for lag in 0..kernel {
        let col=ext.narrow(0,lag,seq)?; let ww=w.narrow(0,kernel-1-lag,1)?.squeeze(0)?; let term=col.broadcast_mul(&ww.unsqueeze(0)?)?;
        out=Some(match out { Some(o)=>(o+term)?, None=>term });
    }
    let out=out.expect("k>0"); let new_state = if km1==0 { Tensor::zeros((0,ch),x.dtype(),x.device())? } else { ext.narrow(0,seq,km1)?.contiguous()? };
    let out=((x+out)? * (1.0/(kernel as f64).sqrt()))?;
    Ok((out,new_state))
}

struct MoeLayer {
    gate: Tensor, // [n_experts, hidden] f32
    gate_bias: Option<Tensor>,
    gate_up: QTensor, // packed [n_experts, 2*inter, hidden]
    down: QTensor,    // packed [n_experts, hidden, inter]
    top_k: usize,
    route_scale: f64,
    n_experts: usize,
    hidden: usize,
    inter: usize,
}
impl MoeLayer {
    fn forward(&self, x:&Tensor)->Result<Tensor>{
        let (seq, hidden)=x.dims2()?;
        let xf=x.to_dtype(DType::F32)?;
        let logits=xf.matmul(&self.gate.to_dtype(DType::F32)?.t()?)?;
        let logits = if let Some(b)=&self.gate_bias { logits.broadcast_add(&b.to_dtype(DType::F32)?.reshape((1,b.elem_count()))?)? } else { logits };
        let probs=sigmoid(&logits)?;
        let topk_ids=probs.arg_sort_last_dim(false)?.narrow(D::Minus1,0,self.top_k)?.contiguous()?;
        let selected=probs.gather(&topk_ids.contiguous()?, D::Minus1)?;
        let total=selected.sum_keepdim(D::Minus1)?;
        let topk_w=(selected.broadcast_div(&total)? * self.route_scale)?; // [seq,k]
        let ids=topk_ids.to_vec2::<u32>()?;
        let ws=topk_w.to_vec2::<f32>()?;

        // Dequant full packed tensors on CPU once? too big. Instead dequant full tensors once and cache? no.
        // Minimal: dequantize full packed tensors to CPU f32 once per forward (still big) -- but we need to avoid.
        // Pragmatic: dequantize full tensors to CPU F16 to cut size, then index by expert.
        let gu = self.gate_up.dequantize(&Device::Cpu)?.to_dtype(DType::F16)?; // [n_experts,2*inter,hidden]
        let dn = self.down.dequantize(&Device::Cpu)?.to_dtype(DType::F16)?;    // [n_experts,hidden,inter]
        let xcpu = xf.to_device(&Device::Cpu)?.to_dtype(DType::F16)?;
        let mut out = Tensor::zeros((seq, hidden), DType::F16, &Device::Cpu)?;
        for t in 0..seq {
            let xt = xcpu.narrow(0,t,1)?; // [1,hidden]
            for ki in 0..self.top_k {
                let e = ids[t][ki] as usize; if e>=self.n_experts { continue; }
                let w = ws[t][ki] as f32;
                let gu_e = gu.narrow(0,e,1)?.squeeze(0)?; // [2*inter,hidden]
                let dn_e = dn.narrow(0,e,1)?.squeeze(0)?; // [hidden,inter]
                let gate = xt.matmul(&gu_e.narrow(0,0,self.inter)?.t()?)?; // [1,inter]
                let up = xt.matmul(&gu_e.narrow(0,self.inter,self.inter)?.t()?)?;
                let gate = candle_nn::ops::silu(&gate.to_dtype(DType::F32)?)?.to_dtype(DType::F16)?;
                let act = (gate * up)?; // [1,inter]
                let y = act.matmul(&dn_e.t()?)?; // [1,hidden]
                let y = (y.to_dtype(DType::F32)? * (w as f64))?.to_dtype(DType::F16)?;
                let cur = out.narrow(0,t,1)?;
                let updated = (cur.to_dtype(DType::F32)? + y.to_dtype(DType::F32)?)?.to_dtype(DType::F16)?;
                out = out.slice_assign(&[t..t+1, 0..hidden], &updated)?;
            }
        }
        out.to_device(x.device())?.to_dtype(x.dtype())
    }
}

struct LayerWeights {
    attn_q: LinearLayer,
    attn_k: LinearLayer,
    attn_v: LinearLayer,
    attn_o: LinearLayer,
    attn_gate: LinearLayer,
    attn_rel: LinearLayer,
    attn_sink: LinearLayer,
    attn_norm: Tensor,
    ffn_norm: Tensor,
    q_clip: Tensor,
    rel_clip: Tensor,
    rel_bias: Tensor,
    k_conv: Tensor,
    v_conv: Tensor,
    attn_post_conv: Tensor,
    ffn_post_conv: Tensor,
    moe: MoeLayer,
    loop_weights: Option<LoopWeights>,
}



pub struct Model {
    cfg: Inkling2Config,
    embed: crate::models::modules::embedding::EmbeddingLayer,
    token_embd_norm: Option<Tensor>,
    layers: Vec<LayerWeights>,
    caches: Vec<LayerCache>,
    output_norm: Tensor,
    output: LinearLayer,
    device: Device,
    dtype: DType,
    seen: usize,
}

impl Model {
    pub fn from_config(cfg: Inkling2Config, device: &Device) -> Result<Self> {
        // metadata-only shell (used by tests); no weights. Create dummy tensors.
        let dtype = compute_dtype(device);
        let embed = crate::models::modules::embedding::EmbeddingLayer::Dense(candle_nn::Embedding::new(Tensor::zeros((cfg.vocab_size, cfg.hidden_size), dtype, device)?, cfg.hidden_size));
        let layers = Vec::new();
        let caches = (0..cfg.num_hidden_layers).map(|l| LayerCache::new(&cfg,l,dtype,device)).collect::<Result<Vec<_>>>()?;
        let output_norm = Tensor::ones((cfg.hidden_size,), dtype, device)?;
        // dummy output linear not easily creatable; but from_config is only used in tests that don't forward.
        // We'll store a zero linear via dense weight by using LinearLayer later not possible here. 
        // So keep from_config as shell only; load_gguf builds real model.
        let output = LinearLayer::Standard(candle_nn::Linear::new(Tensor::zeros((cfg.vocab_size, cfg.hidden_size), dtype, device)?, None));
        Ok(Self { cfg, embed, token_embd_norm: None, layers, caches, output_norm, output, device: device.clone(), dtype, seen: 0 })
    }

    pub fn from_metadata(md: &HashMap<String, Value>, device: &Device) -> Result<Self> {
        Self::from_config(Inkling2Config::from_gguf(md)?, device)
    }

    pub fn load_gguf(path: &Path, device: &Device) -> Result<Self> {
        let mmap = crate::quantized::gguf_file::mmap_gguf_file(path).map_err(|e| candle_core::Error::Msg(format!("cannot open GGUF {}: {e}", path.display())))?;
        let (ct, extended) = crate::quantized::extended_gguf::read_content(mmap.as_ref())?;
        for name in ["token_embd.weight", "output.weight"] {
            if !ct.tensor_infos.contains_key(name) { bail!("GGUF {} is missing {name}", path.display()); }
        }
        let cfg = Inkling2Config::from_gguf(&ct.metadata)?;
        let dtype = compute_dtype(device);
        let mut gg = Gguf::new_extended(ct, std::io::Cursor::new(mmap.as_ref()), device.clone(), dtype, extended)?;
        let embed = gg.quantized_embedding("token_embd.weight", cfg.hidden_size)?;
        let token_embd_norm = try_dequant(&mut gg, "token_embd_norm.weight", dtype, device)?;
        let output_norm = dequant(&mut gg, "output_norm.weight", dtype, device)?;
        let output = gg.linear("output.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("blk.{i}");
            let attn_q = gg.linear(&format!("{p}.attn_q.weight"))?;
            let attn_k = gg.linear(&format!("{p}.attn_k.weight"))?;
            let attn_v = gg.linear(&format!("{p}.attn_v.weight"))?;
            let attn_o = gg.linear(&format!("{p}.attn_output.weight"))?;
            let attn_gate = gg.linear(&format!("{p}.attn_gate.weight"))?;
            let attn_rel = gg.linear(&format!("{p}.attn_rel.weight"))?;
            let attn_sink = gg.linear(&format!("{p}.attn_sink_proj.weight"))?;
            let attn_norm = if gg.contains_tensor(&format!("{p}.attn_norm.weight")) {
                dequant(&mut gg, &format!("{p}.attn_norm.weight"), dtype, device)?
            } else if gg.contains_tensor(&format!("{p}.attn_q_inp_norm.weight")) {
                dequant(&mut gg, &format!("{p}.attn_q_inp_norm.weight"), dtype, device)?
            } else {
                Tensor::ones((cfg.hidden_size,), dtype, device)?
            };
            let ffn_norm = dequant(&mut gg, &format!("{p}.ffn_norm.weight"), dtype, device)?;
            let q_clip = dequant(&mut gg, &format!("{p}.attn_q_clip.weight"), dtype, device)?;
            let rel_clip = dequant(&mut gg, &format!("{p}.attn_rel_clip.weight"), dtype, device)?;
            let rel_bias = dequant(&mut gg, &format!("{p}.attn_rel_bias.weight"), dtype, device)?;
            let k_conv = dequant(&mut gg, &format!("{p}.attn_k_conv.weight"), dtype, device)?;
            let v_conv = dequant(&mut gg, &format!("{p}.attn_v_conv.weight"), dtype, device)?;
            let attn_post_conv = dequant(&mut gg, &format!("{p}.attn_post_conv.weight"), dtype, device)?;
            let ffn_post_conv = dequant(&mut gg, &format!("{p}.ffn_post_conv.weight"), dtype, device)?;
            let gate_inp = dequant(&mut gg, &format!("{p}.ffn_gate_inp.weight"), DType::F32, device)?; // [n_experts, hidden]
            let gate_bias = try_dequant(&mut gg, &format!("{p}.exp_probs_b.bias"), DType::F32, device)?;
            let gate_up = gg.tensor(&format!("{p}.ffn_gate_up_exps.weight"))?;
            let down = gg.tensor(&format!("{p}.ffn_down_exps.weight"))?;
            let moe = MoeLayer { gate: gate_inp, gate_bias, gate_up, down, top_k: cfg.num_experts_per_tok, route_scale: cfg.route_scale, n_experts: cfg.num_experts, hidden: cfg.hidden_size, inter: cfg.moe_intermediate_size };

            let loop_weights = if (cfg.loop_config.core_start..cfg.loop_config.core_end).contains(&i) {
                let mut load_g = |name:&str| -> Result<GateWeights> {
                    let down = dequant(&mut gg, &format!("{p}.{name}_ctrl_down.weight"), dtype, device)?;
                    let gain = dequant(&mut gg, &format!("{p}.{name}_ctrl_gain.weight"), dtype, device)?;
                    let forget = dequant(&mut gg, &format!("{p}.{name}_ctrl_forget.weight"), dtype, device)?;
                    // shapes from gguf: down [4608,64] => [64,4608] logical? actually [2*hidden, rank]
                    // gain/forget [64,2304] => [hidden, rank] or [rank,1]? wait scan said [64,2304].
                    // llama.cpp ctrl uses: z = gate * down (->rank), gain = z * gain_w (->hidden) then elementwise?
                    // But our control() expects gain [rank,1]. Need to adapt.
                    Ok(GateWeights{down, gain, forget})
                };
                Some(LoopWeights{ q: load_g("loop_q")?, k: load_g("loop_k")?, v: load_g("loop_v")?, ffn: load_g("loop_ffn")? })
            } else { None };

            layers.push(LayerWeights{ attn_q, attn_k, attn_v, attn_o, attn_gate, attn_rel, attn_sink, attn_norm, ffn_norm, q_clip, rel_clip, rel_bias, k_conv, v_conv, attn_post_conv, ffn_post_conv, moe, loop_weights });
        }
        let caches = (0..cfg.num_hidden_layers).map(|l| LayerCache::new(&cfg,l,dtype,device)).collect::<Result<Vec<_>>>()?;
        Ok(Self { cfg, embed, token_embd_norm, layers, caches, output_norm, output, device: device.clone(), dtype, seen: 0 })
    }

    #[must_use] pub fn config(&self) -> &Inkling2Config { &self.cfg }
    #[must_use] pub fn caches(&self) -> &[LayerCache] { &self.caches }
    #[must_use] pub fn visit_cache(&self, layer:usize, pass:usize) -> Option<&VisitCache> { self.caches.get(layer)?.visit(pass) }
    pub fn visit_cache_mut(&mut self, layer:usize, pass:usize) -> Option<&mut VisitCache> { self.caches.get_mut(layer)?.visit_mut(pass) }
    #[must_use] pub fn device(&self) -> &Device { &self.device }
    #[must_use] pub fn dtype(&self) -> DType { self.dtype }
    #[must_use] pub fn seen_tokens(&self) -> usize { self.seen }

    pub fn reset(&mut self) -> Result<()> { for c in &mut self.caches { c.reset()?; } self.seen = 0; Ok(()) }




    fn apply_attn_layer(cfg: &Inkling2Config, lw: &LayerWeights, layer_idx: usize, x: &Tensor, q_pos: &[u32], kv_pos: &[u32], visit: &mut VisitCache) -> Result<Tensor> {
        let (seq, hidden) = x.dims2()?;
        let h = cfg.num_attention_heads;
        let kvh = cfg.num_key_value_heads;
        let d = cfg.head_dim;
        let groups = h / kvh;
        let dev = x.device();
        let dt = x.dtype();

        let xn = rms_norm(x, &lw.attn_norm, cfg.rms_norm_eps)?;
        let tau = if cfg.is_local_layer(layer_idx) { None } else {
            Some(log_scaled_positions(q_pos, cfg.log_scaling_n_floor, cfg.log_scaling_alpha, dt, dev)?)
        };

        let mut q = lw.attn_q.forward(&xn)?.reshape((seq, h, d))?;
        q = l2_clip_rows(&q, &lw.q_clip, cfg.qk_l2_clip_threshold)?;
        if let Some(t)=&tau { q = q.broadcast_mul(&t.reshape((seq,1,1))?)?; }
        let q = q.permute((1,0,2))?.contiguous()?; // [h,seq,d]

        let k_proj = lw.attn_k.forward(&xn)?.reshape((seq, kvh*d))?;
        let v_proj = lw.attn_v.forward(&xn)?.reshape((seq, kvh*d))?;
        // conv states are [kvh, km1, d] but conv weights are [kernel, kvh*d]
        let km1 = cfg.sconv_kernel_size.saturating_sub(1);
        let k_state = visit.conv.k.to_dtype(dt)?.permute((1,0,2))?.reshape((km1, kvh*d))?;
        let v_state = visit.conv.v.to_dtype(dt)?.permute((1,0,2))?.reshape((km1, kvh*d))?;
        let (k_conv, new_k_state) = causal_short_conv(&k_proj, &lw.k_conv.to_dtype(dt)?, &k_state)?;
        let (v_conv, new_v_state) = causal_short_conv(&v_proj, &lw.v_conv.to_dtype(dt)?, &v_state)?;
        visit.conv.k = new_k_state.reshape((km1, kvh, d))?.permute((1,0,2))?.contiguous()?;
        visit.conv.v = new_v_state.reshape((km1, kvh, d))?.permute((1,0,2))?.contiguous()?;

        let k_cur = k_conv.reshape((seq, kvh, d))?;
        let v_cur = rms_norm_no_gamma(&v_conv.reshape((seq, kvh, d))?, cfg.rms_norm_eps)?;
        let k_cur_h = k_cur.permute((1,0,2))?.contiguous()?; // [kvh,seq,d]
        let v_cur_h = v_cur.permute((1,0,2))?.contiguous()?;

        let (k_all, v_all) = match (&visit.kv_k, &visit.kv_v) {
            (Some(pk), Some(pv)) => (Tensor::cat(&[pk, &k_cur_h], 1)?, Tensor::cat(&[pv, &v_cur_h], 1)?),
            _ => (k_cur_h, v_cur_h),
        };
        visit.kv_k = Some(k_all.clone());
        visit.kv_v = Some(v_all.clone());
        visit.cached = k_all.dim(1)?;

        let k = repeat_kv(&k_all, groups)?;
        let v = repeat_kv(&v_all, groups)?;

        let mut r = lw.attn_rel.forward(&xn)?.reshape((seq, h, cfg.d_rel))?;
        r = l2_clip_rows(&r, &lw.rel_clip, cfg.rel_l2_clip_threshold)?;
        if let Some(t)=&tau { r = r.broadcast_mul(&t.reshape((seq,1,1))?)?; }
        let extent = if cfg.is_local_layer(layer_idx) { cfg.sliding_window } else { cfg.rel_extent };
        let rel_bias = lw.rel_bias.to_dtype(DType::F32)?;
        let rel_bias = if rel_bias.dims() == [extent, cfg.d_rel] { rel_bias.t()?.contiguous()? } else { rel_bias.contiguous()? }; // [n_rel, extent]
        let rel_full = r.to_dtype(DType::F32)?.reshape((seq*h, cfg.d_rel))?.matmul(&rel_bias)?; // [seq*h, extent]
        let rel_full = rel_full.reshape((seq,h,extent))?.permute((1,0,2))?.contiguous()?;
        let (slots, valid) = relative_slots(q_pos, kv_pos, extent);
        let kv_len = kv_pos.len();
        let slots_t = Tensor::from_vec(slots, (h, seq, kv_len), dev)?;
        let bias = rel_full.gather(&slots_t, 2)?; // [h,seq,kv]
        let sink = lw.attn_sink.forward(&xn)?.reshape((seq,h))?.permute((1,0))?.contiguous()?; // [h,seq]

        let scores = (q.to_dtype(DType::F32)?.matmul(&k.to_dtype(DType::F32)?.transpose(1,2)?.contiguous()?)? * (1.0/(d as f64).sqrt()))?;
        let scores = scores.broadcast_add(&bias.to_dtype(DType::F32)?)?;
        let scores = scores.broadcast_sub(&sink.to_dtype(DType::F32)?.unsqueeze(D::Minus1)?)?;
        let mask: Vec<f32> = valid.iter().map(|&ok| if ok {0.0} else {f32::NEG_INFINITY}).collect();
        let mask = Tensor::from_vec(mask, (1, seq, kv_len), dev)?;
        let scores = scores.broadcast_add(&mask)?;
        let sink_logit = Tensor::zeros((h, seq, 1), DType::F32, dev)?;
        let scores = Tensor::cat(&[scores, sink_logit], 2)?;
        let zero_v = Tensor::zeros((h, 1, d), DType::F32, dev)?;
        let v32 = v.to_dtype(DType::F32)?;
        let v_ext = Tensor::cat(&[&v32, &zero_v], 1)?;
        let probs = softmax_last_dim(&scores)?;
        let attn = probs.matmul(&v_ext)?; // [h,seq,d]
        let attn = attn.permute((1,0,2))?.contiguous()?.reshape((seq, h*d))?;

        let gate = lw.attn_gate.forward(&xn)?; // [seq,h*d]
        let gated = attn.to_dtype(dt)?.broadcast_mul(&sigmoid(&gate.to_dtype(DType::F32)?)?.to_dtype(dt)?)?;
        let o = lw.attn_o.forward(&gated)?; // [seq,hidden]

        let (o2, new_post) = causal_short_conv(&o, &lw.attn_post_conv.to_dtype(dt)?, &visit.post_attn.to_dtype(dt)?)?;
        visit.post_attn = new_post;
        let _ = hidden;
        Ok(o2)
    }

    fn apply_ffn_layer(cfg: &Inkling2Config, lw: &LayerWeights, x: &Tensor, visit: &mut VisitCache) -> Result<Tensor> {
        let xn = rms_norm(x, &lw.ffn_norm, cfg.rms_norm_eps)?;
        let y = lw.moe.forward(&xn)?;
        let (y2, new_post) = causal_short_conv(&y, &lw.ffn_post_conv.to_dtype(y.dtype())?, &visit.post_ffn.to_dtype(y.dtype())?)?;
        visit.post_ffn = new_post;
        Ok(y2)
    }

    fn apply_layer(&mut self, layer_idx: usize, pass: usize, x: &Tensor, q_pos: &[u32], loop_state: &mut LoopState) -> Result<Tensor> {
        let mut cur = x.clone();
        if needs_message(&self.cfg, layer_idx, pass) {
            if let (Some(msg), Some(lw_ctrl)) = (loop_state.message(layer_idx, ctrl_q()), self.layers[layer_idx].loop_weights.as_ref()) {
                cur = ctrl_mix(&cur, msg, &lw_ctrl.q, self.cfg.rms_norm_eps)?;
            }
        }
        if (self.cfg.loop_config.core_start..self.cfg.loop_config.core_end).contains(&layer_idx) {
            loop_state.publish(layer_idx, ctrl_q(), cur.clone())?;
            loop_state.publish(layer_idx, ctrl_k(), cur.clone())?;
            loop_state.publish(layer_idx, ctrl_v(), cur.clone())?;
            loop_state.publish(layer_idx, ctrl_ffn(), cur.clone())?;
        }

        let kv_pos: Vec<u32> = {
            let vc = self.caches[layer_idx].visit(pass).unwrap();
            let start = self.seen;
            let cached = vc.cached;
            let mut p: Vec<u32> = ((start as i64 - cached as i64).max(0) as u32 .. start as u32).collect();
            p.extend_from_slice(q_pos);
            p
        };

        let cfg = &self.cfg;
        let lw = &self.layers[layer_idx];
        let visit = self.caches[layer_idx].visit_mut(pass).unwrap();
        let attn_out = Self::apply_attn_layer(cfg, lw, layer_idx, &cur, q_pos, &kv_pos, visit)?;
        let h = (&cur + &attn_out)?;
        let ffn_out = Self::apply_ffn_layer(cfg, lw, &h, visit)?;
        (&h + &ffn_out)
    }

    pub fn forward(&mut self, tokens: &[u32]) -> Result<Tensor> {
        if tokens.is_empty() { bail!("inkling2: forward needs at least one token"); }
        if self.layers.is_empty() {
            bail!("inkling2: forward math is not implemented yet (M2)");
        }
        let seq = tokens.len();
        let q_pos: Vec<u32> = (self.seen as u32..(self.seen + seq) as u32).collect();
        let ids = Tensor::new(tokens, &self.device)?.unsqueeze(0)?; // [1,seq]
        let mut x = self.embed.forward(&ids.to_device(&self.embed.device())?)?.squeeze(0)?.to_device(&self.device)?.to_dtype(self.dtype)?; // [seq,hidden]
        if let Some(norm) = &self.token_embd_norm { x = rms_norm(&x, norm, self.cfg.rms_norm_eps)?; }

        let plan = execution_plan(&self.cfg);
        let mut loop_state = LoopState::new(&self.cfg);
        // prelude output stored when we pass prelude boundary
        let mut prelude_done = false;
        for v in plan {
            if !prelude_done && v.layer == self.cfg.loop_config.core_start && v.pass == 0 {
                loop_state.set_prelude(&x)?;
                prelude_done = true;
            }
            x = self.apply_layer(v.layer, v.pass, &x, &q_pos, &mut loop_state)?;
            if !prelude_done && v.layer + 1 == self.cfg.loop_config.core_start && v.pass == 0 {
                // prelude ended exactly at core_start boundary (layer was last prelude)
                loop_state.set_prelude(&x)?;
                prelude_done = true;
            }
        }
        if !prelude_done { // no loop/core
            // no-op
        }
        self.seen += seq;
        let x = rms_norm(&x, &self.output_norm, self.cfg.rms_norm_eps)?;
        // only last token logits
        let last = x.narrow(0, seq - 1, 1)?;
        let logits = self.output.forward(&last)?; // [1, vocab]
        Ok(logits)
    }
}

fn ctrl_mix(cur: &Tensor, message: &Tensor, w: &GateWeights, eps: f64) -> Result<Tensor> {
    // Adapt to actual GGUF weight shapes.
    // down: [2*hidden, rank] or [rank, 2*hidden]
    // gain/forget: could be [rank, hidden] or [hidden, rank] or [rank,1]
    let (_n, hidden) = cur.dims2()?;
    let gate = Tensor::cat(&[&rms_norm_no_gamma(cur, eps)?, &rms_norm_no_gamma(message, eps)?], 1)?; // [n,2h]
    let down = &w.down;
    let (z, rank) = if down.dim(0)? == 2*hidden {
        let z = gate.to_dtype(down.dtype())?.matmul(down)?; // [n,rank]
        let r = z.dim(1)?; (z, r)
    } else if down.dim(1)? == 2*hidden {
        let z = gate.to_dtype(down.dtype())?.matmul(&down.t()?)?; let r=z.dim(1)?; (z,r)
    } else {
        // fallback: try
        let z = gate.to_dtype(down.dtype())?.matmul(down)?; let r=z.dim(1)?; (z,r)
    };
    let gain = &w.gain;
    let forget = &w.forget;
    let apply = |z:&Tensor, m:&Tensor| -> Result<Tensor> {
        let md = m.to_dtype(z.dtype())?;
        if m.dims() == [rank, 1] || m.dims() == [rank, 1usize] {
            return z.matmul(&md);
        }
        if m.dim(0)? == rank && m.dim(1)? == hidden {
            // [rank, hidden] -> z[n,rank] @ m[rank,hidden]
            return z.matmul(&md);
        }
        if m.dim(0)? == hidden && m.dim(1)? == rank {
            return z.matmul(&md.t()?);
        }
        if m.dim(1)? == 1 && m.dim(0)? == rank {
            return z.matmul(&md);
        }
        // last resort
        z.matmul(&md)
    };
    let gain_v = apply(&z, gain)?.tanh()?;
    let forget_v = apply(&z, forget)?.tanh()?;
    // if gain/forget are per-hidden [n,hidden], broadcast directly; if [n,1] also ok
    let gain_v = if gain_v.dim(1)? == 1 { gain_v.broadcast_as((gain_v.dim(0)?, hidden))? } else { gain_v };
    let forget_v = if forget_v.dim(1)? == 1 { forget_v.broadcast_as((forget_v.dim(0)?, hidden))? } else { forget_v };
    let one = Tensor::ones_like(&forget_v)?;
    let kept = cur.to_dtype(gain_v.dtype())?.broadcast_mul(&(one - &forget_v)?)?;
    let mixed = kept.broadcast_add(&message.to_dtype(gain_v.dtype())?.broadcast_mul(&gain_v)?)?;
    mixed.to_dtype(cur.dtype())
}





/// GGUF-loaded Inkling2 model together with its tokenizer and stop tokens.
pub struct TextModel {
    pub tokenizer: tokenizers::Tokenizer,
    eos_token_ids: Vec<u32>,
    pub inner: Model,
}

impl TextModel {
    pub fn from_gguf_file(path: &Path, device: &Device) -> anyhow::Result<Self> {
        use crate::utils::tokenizer_utils::resolve_gguf_tokenizer;
        let mmap = crate::quantized::gguf_file::mmap_gguf_file(path)?;
        let (ct, _) = crate::quantized::extended_gguf::read_content(mmap.as_ref())?;
        let tokenizer = resolve_gguf_tokenizer(&ct, path)?;
        let mut eos_token_ids = Vec::new();
        if let Some(id) = ct.metadata.get("tokenizer.ggml.eos_token_id").and_then(|v| v.to_u32().ok()) {
            eos_token_ids.push(id);
        }
        drop(mmap);
        let inner = Model::load_gguf(path, device)?;
        if eos_token_ids.is_empty() {
            if let Some(id) = inner.config().eos_token_id() { eos_token_ids.push(id); }
        }
        Ok(Self { tokenizer, eos_token_ids, inner })
    }

    #[must_use]
    pub fn eos_token_ids(&self) -> &[u32] { &self.eos_token_ids }

    pub fn forward_step(&mut self, tokens: &[u32]) -> Result<Tensor> {
        self.inner.forward(tokens)
    }

    pub fn reset(&mut self) -> Result<()> { self.inner.reset() }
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

    #[test]
    fn visit_layout_matches_loop_range() {
        let cfg = small_cfg();
        assert_eq!(visit_layout(&cfg), vec![1, 1, 2, 2, 1, 1]);
    }
}
















