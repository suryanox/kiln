// Type a sentence, watch SmolLM2-135M continue it.
// Usage: cargo run --release --bin generate -- "The capital of France is"
use std::io::Write;

use kiln::{Gpu, HIDDEN, LAYERS, MAX_TOKENS, Res, values};
use safetensors::SafeTensors;
use tokenizers::Tokenizer;

const NEW_TOKENS: usize = 40;

fn main() -> Res<()> {
    let prompt = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "The capital of France is".to_string());

    let tokenizer = Tokenizer::from_file("tokenizer.json").map_err(|e| e.to_string())?;
    let end = tokenizer.token_to_id("<|endoftext|>");

    // load the model once
    let file = std::fs::read("model.safetensors")?;
    let model = SafeTensors::deserialize(&file)?;
    let gpu = Gpu::new()?;
    let embed = values(&model, "model.embed_tokens.weight")?;
    let vocab = embed.len() / HIDDEN;
    let layers = (0..LAYERS)
        .map(|n| gpu.load_layer(&model, n))
        .collect::<Res<Vec<_>>>()?;
    let final_norm = gpu.stream.clone_htod(&values(&model, "model.norm.weight")?)?;
    let output = gpu.weights(&embed, HIDDEN)?;

    // words -> token ids
    let encoded = tokenizer.encode(prompt.as_str(), false).map_err(|e| e.to_string())?;
    let mut ids: Vec<u32> = encoded.get_ids().to_vec();
    let prompt_len = ids.len();
    if prompt_len == 0 || prompt_len + NEW_TOKENS > MAX_TOKENS {
        return Err("prompt must be between 1 and 984 tokens".into());
    }

    print!("{prompt}");
    std::io::stdout().flush()?;
    let mut printed = tokenizer.decode(&ids, true).map_err(|e| e.to_string())?.len();
    let mut start = std::time::Instant::now();
    let mut made = 0;

    // one KV cache per layer; `past` counts the tokens already in it
    let mut caches = (0..LAYERS)
        .map(|_| gpu.new_cache())
        .collect::<Res<Vec<_>>>()?;
    let mut past = 0;

    // set KILN_TIMING=1 to split each token's layers into CPU queuing and GPU finishing
    let timing = std::env::var("KILN_TIMING").is_ok();
    let (mut queue_secs, mut wait_secs) = (0.0, 0.0);

    for _ in 0..NEW_TOKENS {
        // only the tokens the model hasn't seen: the prompt first, then one at a time
        let new = &ids[past..];
        let tokens = new.len();
        let x_cpu: Vec<f32> = new
            .iter()
            .map(|&id| id as usize)
            .flat_map(|id| embed[id * HIDDEN..(id + 1) * HIDDEN].iter().copied())
            .collect();
        let mut x = gpu.stream.clone_htod(&x_cpu)?;
        let queue_start = std::time::Instant::now();
        for (layer, cache) in layers.iter().zip(&mut caches) {
            let next = gpu.layer_cached(&x, layer, cache, past, tokens)?;
            gpu.recycle(std::mem::replace(&mut x, next));
        }
        // skip the first pass: it runs the whole prompt
        if timing && made > 0 {
            let queued = queue_start.elapsed().as_secs_f64();
            gpu.stream.synchronize()?;
            queue_secs += queued;
            wait_secs += queue_start.elapsed().as_secs_f64() - queued;
        }
        past = ids.len();
        let x = gpu.timed("rmsnorm", || gpu.rmsnorm(&x, &final_norm, tokens))?;

        // score the vocabulary for the last token, take the best
        let all = gpu.timed("copy to CPU and back", || gpu.stream.clone_dtoh(&x))?;
        let last = gpu.timed("copy to CPU and back", || {
            gpu.stream.clone_htod(&all[(tokens - 1) * HIDDEN..])
        })?;
        let logits = gpu.timed("word scoring", || gpu.linear(&last, &output, HIDDEN, vocab, 1))?;
        let logits = gpu.timed("copy to CPU and back", || gpu.stream.clone_dtoh(&logits))?;
        let next = (0..vocab)
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap() as u32;
        made += 1;
        // start timing after the first token, so the prompt and setup don't count
        if made == 1 {
            start = std::time::Instant::now();
            // set KILN_PROFILE=1 to time each part from here on
            if std::env::var("KILN_PROFILE").is_ok() {
                gpu.profile.replace(Some(Default::default()));
            }
        }

        if Some(next) == end {
            break;
        }
        ids.push(next);

        // print only the new text, waiting if a character is still incomplete
        let text = tokenizer.decode(&ids, true).map_err(|e| e.to_string())?;
        if !text.ends_with('\u{FFFD}') {
            print!("{}", text.get(printed..).unwrap_or(""));
            std::io::stdout().flush()?;
            printed = text.len();
        }
    }

    let secs = start.elapsed().as_secs_f64();
    let timed = made - 1;
    println!("\n\n{timed} tokens in {secs:.2} s = {:.1} tokens/s", timed as f64 / secs);
    if timing {
        let ms = 1000.0 / timed as f64; // total seconds -> ms per token
        println!(
            "layers per token: CPU queuing {:.3} ms, then waiting for GPU {:.3} ms (whole token {:.3} ms)",
            queue_secs * ms,
            wait_secs * ms,
            secs * ms
        );
    }

    if let Some(times) = gpu.profile.borrow().as_ref() {
        let total: f64 = times.values().sum();
        let mut parts: Vec<_> = times.iter().collect();
        parts.sort_by(|a, b| b.1.total_cmp(a.1)); // slowest first
        println!("\nwhere the time went:");
        for (name, secs) in parts {
            println!("{name:<22} {:>8.1} ms {:>5.1}%", secs * 1000.0, secs / total * 100.0);
        }
    }

    Ok(())
}
