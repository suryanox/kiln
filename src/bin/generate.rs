use std::time::Instant;

use kiln::{Buf, Cache, Gpu, HIDDEN, LAYERS, Layer, MAX_TOKENS, Position, Res, Weights, values};
use safetensors::SafeTensors;
use tokenizers::Tokenizer;

struct Engine {
    gpu: Gpu,
    embed: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Buf,
    output: Weights,
}

struct Run {
    ids: Vec<u32>,
    timed: usize,
    secs: f64,
    passes: usize,
    drafted: usize,
    accepted: usize,
}

impl Engine {
    fn load() -> Res<Self> {
        let file = std::fs::read("model.safetensors")?;
        let model = SafeTensors::deserialize(&file)?;
        let gpu = Gpu::new()?;
        let embed = values(&model, "model.embed_tokens.weight")?;
        let layers = (0..LAYERS)
            .map(|n| gpu.load_layer(&model, n))
            .collect::<Res<Vec<_>>>()?;
        let final_norm = gpu.stream.clone_htod(&values(&model, "model.norm.weight")?)?;
        let output = gpu.weights(&embed, HIDDEN)?;
        Ok(Self { gpu, embed, layers, final_norm, output })
    }

    fn forward(&self, input: &[u32], position: &Position, caches: &mut [Cache]) -> Res<Buf> {
        let embedded: Vec<f32> = input
            .iter()
            .map(|&id| id as usize)
            .flat_map(|id| self.embed[id * HIDDEN..(id + 1) * HIDDEN].iter().copied())
            .collect();
        let mut x = self.gpu.stream.clone_htod(&embedded)?;
        for (layer, cache) in self.layers.iter().zip(caches) {
            let next = self.gpu.layer_cached(&x, layer, cache, position, input.len())?;
            self.gpu.recycle(std::mem::replace(&mut x, next));
        }
        Ok(self.gpu.timed("rmsnorm", || self.gpu.rmsnorm(&x, &self.final_norm, input.len()))?)
    }

    fn predict(&self, hidden: &Buf, rows: usize) -> Res<Vec<u32>> {
        let gpu = &self.gpu;
        let vocab = self.embed.len() / HIDDEN;
        let all = gpu.timed("copy to CPU and back", || gpu.stream.clone_dtoh(hidden))?;
        let last = gpu.timed("copy to CPU and back", || {
            gpu.stream.clone_htod(&all[all.len() - rows * HIDDEN..])
        })?;
        let logits = gpu.timed("word scoring", || gpu.linear(&last, &self.output, HIDDEN, vocab, rows))?;
        let logits = gpu.timed("copy to CPU and back", || gpu.stream.clone_dtoh(&logits))?;
        Ok(logits
            .chunks(vocab)
            .map(|row| (0..vocab).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap() as u32)
            .collect())
    }

    fn run(&self, prompt: &[u32], count: usize, max_draft: usize, end: Option<u32>) -> Res<Run> {
        let mut caches = (0..LAYERS)
            .map(|_| self.gpu.new_cache())
            .collect::<Res<Vec<_>>>()?;
        let mut ids = prompt.to_vec();
        let mut position = self.gpu.stream.clone_htod(&[0i32])?;
        let goal = prompt.len() + count;
        let (mut past, mut passes, mut drafted, mut accepted) = (0, 0, 0, 0);
        let (mut start, mut first) = (Instant::now(), ids.len());

        'generate: while ids.len() < goal {
            let guess = draft(&ids, max_draft.min(goal - ids.len() - 1));
            let input = [&ids[past..], &guess[..]].concat();
            self.gpu.stream.memcpy_htod(&[past as i32], &mut position)?;
            let hidden = self.forward(&input, &position, &mut caches)?;
            let predictions = self.predict(&hidden, guess.len() + 1)?;
            passes += 1;
            drafted += guess.len();

            for (i, &next) in predictions.iter().enumerate() {
                if Some(next) == end {
                    break 'generate;
                }
                ids.push(next);
                if guess.get(i) != Some(&next) {
                    break;
                }
                accepted += 1;
            }
            past = ids.len() - 1;

            if passes == 1 {
                (start, first) = (Instant::now(), ids.len());
                if std::env::var("KILN_PROFILE").is_ok() {
                    self.gpu.profile.replace(Some(Default::default()));
                }
            }
        }

        let secs = start.elapsed().as_secs_f64();
        let timed = ids.len() - first;
        Ok(Run { ids, timed, secs, passes, drafted, accepted })
    }
}

fn draft(ids: &[u32], max: usize) -> Vec<u32> {
    for n in (1..=3).rev().filter(|&n| n < ids.len()) {
        let tail = &ids[ids.len() - n..];
        if let Some(at) = (0..ids.len() - n).rev().find(|&i| &ids[i..i + n] == tail) {
            return ids[at + n..].iter().take(max).copied().collect();
        }
    }
    Vec::new()
}

fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() -> Res<()> {
    let prompt = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "The capital of France is".to_string());
    let count = setting("KILN_TOKENS", 200);
    let max_draft = setting("KILN_DRAFT", 4);

    let tokenizer = Tokenizer::from_file("tokenizer.json").map_err(|e| e.to_string())?;
    let end = tokenizer.token_to_id("<|endoftext|>");
    let encoded = tokenizer.encode(prompt.as_str(), false).map_err(|e| e.to_string())?;
    let prompt_ids = encoded.get_ids();
    if prompt_ids.is_empty() || prompt_ids.len() + count > MAX_TOKENS {
        return Err(format!("prompt plus KILN_TOKENS must be 1 to {MAX_TOKENS} tokens").into());
    }

    let engine = Engine::load()?;
    engine.run(prompt_ids, count, 0, end)?;
    engine.gpu.profile.replace(None);
    let run = engine.run(prompt_ids, count, max_draft, end)?;

    println!("{}", tokenizer.decode(&run.ids, true).map_err(|e| e.to_string())?);
    println!(
        "\npasses {}, guesses accepted {}/{}",
        run.passes, run.accepted, run.drafted
    );
    println!(
        "{} tokens in {:.2} s = {:.1} tokens/s",
        run.timed,
        run.secs,
        run.timed as f64 / run.secs
    );

    if let Some(times) = engine.gpu.step_times()? {
        let total: f64 = times.values().sum();
        let mut parts: Vec<_> = times.iter().collect();
        parts.sort_by(|a, b| b.1.total_cmp(a.1));
        let per_token = 1000.0 / run.timed as f64;
        println!(
            "\nGPU time in steps {:.3} ms per token, wall time {:.3} ms per token",
            total * per_token,
            run.secs * per_token
        );
        println!("\nwhere the GPU time went:");
        for (name, secs) in parts {
            println!("{name:<22} {:>8.1} ms {:>5.1}%", secs * 1000.0, secs / total * 100.0);
        }
    }

    Ok(())
}
