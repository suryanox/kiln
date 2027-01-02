// Usage: cargo run --release --bin compare -- eval.txt
use kiln::{Gpu, HIDDEN, LAYERS, MAX_TOKENS, Precision, Res, Weights, values};
use safetensors::SafeTensors;
use tokenizers::Tokenizer;

fn hidden(gpu: &Gpu, model: &SafeTensors, x_cpu: &[f32], tokens: usize) -> Res<kiln::Buf> {
    let final_norm = gpu.stream.clone_htod(&values(model, "model.norm.weight")?)?;
    let mut x = gpu.stream.clone_htod(x_cpu)?;
    for n in 0..LAYERS {
        let layer = gpu.load_layer(model, n)?;
        x = gpu.layer(&x, &layer, tokens)?;
    }
    Ok(gpu.rmsnorm(&x, &final_norm, tokens)?)
}

fn score(gpu: &Gpu, x: &kiln::Buf, output: &Weights, vocab: usize, tokens: usize) -> Res<Vec<f32>> {
    let logits = gpu.linear(x, output, HIDDEN, vocab, tokens)?;
    Ok(gpu.stream.clone_dtoh(&logits)?)
}

fn best(row: &[f32]) -> usize {
    (0..row.len()).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap()
}

fn loss(logits: &[f32], ids: &[usize], vocab: usize) -> f64 {
    let mut total = 0.0;
    for (row, &next) in logits.chunks(vocab).zip(&ids[1..]) {
        let biggest = row.iter().fold(f32::MIN, |m, &v| m.max(v));
        let sum: f64 = row.iter().map(|&v| ((v - biggest) as f64).exp()).sum();
        total += sum.ln() - (row[next] - biggest) as f64;
    }
    total / (ids.len() - 1) as f64
}

fn report(name: &str, logits: &[f32], f32_logits: &[f32], ids: &[usize], vocab: usize) {
    let same = logits
        .chunks(vocab)
        .zip(f32_logits.chunks(vocab))
        .filter(|(a, b)| best(a) == best(b))
        .count();
    println!(
        "{name:<20} same next token as f32: {same}/{} ({:.1}%)   loss: {:.4}",
        ids.len(),
        same as f64 / ids.len() as f64 * 100.0,
        loss(logits, ids, vocab)
    );
}

fn main() -> Res<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "eval.txt".to_string());
    let text = std::fs::read_to_string(path)?;
    let tokenizer = Tokenizer::from_file("tokenizer.json").map_err(|e| e.to_string())?;
    let encoded = tokenizer.encode(text.as_str(), false).map_err(|e| e.to_string())?;
    let ids: Vec<usize> = encoded.get_ids().iter().take(MAX_TOKENS).map(|&id| id as usize).collect();
    let tokens = ids.len();
    if tokens < 2 {
        return Err("need at least 2 tokens of text".into());
    }

    let file = std::fs::read("model.safetensors")?;
    let model = SafeTensors::deserialize(&file)?;
    let mut gpu = Gpu::new()?;
    let embed = values(&model, "model.embed_tokens.weight")?;
    let vocab = embed.len() / HIDDEN;
    let x_cpu: Vec<f32> = ids
        .iter()
        .flat_map(|&id| embed[id * HIDDEN..(id + 1) * HIDDEN].iter().copied())
        .collect();

    gpu.precision = Precision::F32;
    let output_f32 = gpu.weights(&embed, HIDDEN)?;
    let x = hidden(&gpu, &model, &x_cpu, tokens)?;
    let reference = score(&gpu, &x, &output_f32, vocab, tokens)?;

    gpu.precision = Precision::F16;
    let output_f16 = gpu.weights(&embed, HIDDEN)?;
    let x = hidden(&gpu, &model, &x_cpu, tokens)?;
    let all_f16 = score(&gpu, &x, &output_f16, vocab, tokens)?;

    gpu.precision = Precision::Int8;
    let output_i8 = gpu.weights(&embed, HIDDEN)?;
    let x = hidden(&gpu, &model, &x_cpu, tokens)?;
    let all_i8 = score(&gpu, &x, &output_i8, vocab, tokens)?;
    let f32_scoring = score(&gpu, &x, &output_f32, vocab, tokens)?;

    println!("{tokens} tokens");
    report("f32", &reference, &reference, &ids, vocab);
    report("fp16", &all_f16, &reference, &ids, vocab);
    report("int8", &all_i8, &reference, &ids, vocab);
    report("int8, f32 scoring", &f32_scoring, &reference, &ids, vocab);

    Ok(())
}
