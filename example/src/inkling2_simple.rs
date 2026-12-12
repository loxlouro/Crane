//! Greedy text generation with a ThinkingMachines Inkling-2-Mini GGUF
//! (`inkling2_loop`, MoE + loop transformer).
//!
//! Usage:
//!   cargo run --release --bin inkling2_simple -- \
//!       /path/to/Inkling-2-Mini-UD-Q4_K_M.gguf "Write a Rust function."
//!
//! Config, tokenizer and the per-visit cache layout are loaded from GGUF
//! metadata. The greedy loop below becomes runnable once the M2 forward math
//! is wired into the weight loader.

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use crane_core::models::Device;
use crane_core::models::inkling2::TextModel;

fn main() -> Result<()> {
    crane_core::utils::sycl_env::ensure_sycl_runtime_env();
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or_else(|| anyhow::anyhow!("usage: inkling2_simple <model.gguf> [prompt]"))?;
    let prompt = args.next().unwrap_or_else(|| "Hello!".to_string());
    let max_new_tokens: usize = std::env::var("MAX_NEW_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);

    #[cfg(feature = "sycl")]
    let device = Device::new_sycl(0)?;
    #[cfg(not(feature = "sycl"))]
    let device = Device::cuda_if_available(0)?;
    eprintln!("Device: {device:?}");

    let t = Instant::now();
    let mut model = TextModel::from_gguf_file(Path::new(&path), &device)?;
    eprintln!("Loaded in {:.1}s", t.elapsed().as_secs_f64());
    let cfg = model.inner.config();
    eprintln!(
        "Inkling2: {} weight layers, {} experts, top-{}, {} visits/token",
        cfg.num_hidden_layers,
        cfg.num_experts,
        cfg.num_experts_per_tok,
        cfg.visits_per_weight_layer(),
    );

    let ids = model
        .tokenizer
        .encode(prompt, false)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec();

    let t = Instant::now();
    let mut logits = model.forward_step(&ids)?;
    device.synchronize()?;
    eprintln!(
        "Prefill: {} tokens in {:.2}s",
        ids.len(),
        t.elapsed().as_secs_f64()
    );

    let eos = model.eos_token_ids().to_vec();
    let mut generated = 0usize;
    let t = Instant::now();
    for _ in 0..max_new_tokens {
        let next = logits.squeeze(0)?.argmax(0)?.to_scalar::<u32>()?;
        if eos.contains(&next) {
            break;
        }
        let piece = model
            .tokenizer
            .decode(&[next], false)
            .map_err(anyhow::Error::msg)?;
        print!("{piece}");
        logits = model.forward_step(&[next])?;
        generated += 1;
    }
    println!();
    eprintln!(
        "Decode: {generated} tokens in {:.2}s",
        t.elapsed().as_secs_f64()
    );
    Ok(())
}
