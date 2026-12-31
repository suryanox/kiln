// The whole SmolLM2-135M model: token ids in, next token out.
// Writes token_ids.txt and logits.bin so check_model.py can compare with PyTorch.
use kiln::{Gpu, HIDDEN, LAYERS, Res, values};
use safetensors::SafeTensors;

fn main() -> Res<()> {
    let file = std::fs::read("model.safetensors")?;
    let model = SafeTensors::deserialize(&file)?;
    let gpu = Gpu::new()?;

    // the embedding table: one row of HIDDEN numbers per token in the vocabulary
    let embed = values(&model, "model.embed_tokens.weight")?;
    let vocab = embed.len() / HIDDEN;

    let layers = (0..LAYERS)
        .map(|n| gpu.load_layer(&model, n))
        .collect::<Res<Vec<_>>>()?;
    let final_norm = gpu.stream.clone_htod(&values(&model, "model.norm.weight")?)?;
    // SmolLM2 reuses the embedding table as its output layer
    let output = gpu.stream.clone_htod(&embed)?;

    // made-up token ids, until we add the tokenizer
    let ids: [usize; 8] = [504, 2766, 281, 7042, 314, 260, 4649, 28];
    let tokens = ids.len();

    // 1. look up each token's row
    let x_cpu: Vec<f32> = ids
        .iter()
        .flat_map(|&id| embed[id * HIDDEN..(id + 1) * HIDDEN].iter().copied())
        .collect();
    let mut x = gpu.stream.clone_htod(&x_cpu)?;

    // 2. all the layers, then the final norm
    for layer in &layers {
        x = gpu.layer(&x, layer, tokens)?;
    }
    let x = gpu.rmsnorm(&x, &final_norm, tokens)?;

    // 3. score every word in the vocabulary, using the last token only
    let all = gpu.stream.clone_dtoh(&x)?;
    let last = gpu.stream.clone_htod(&all[(tokens - 1) * HIDDEN..])?;
    let logits = gpu.linear(&last, &output, HIDDEN, vocab, 1)?;
    let logits = gpu.stream.clone_dtoh(&logits)?;

    // 4. the next token is the one with the highest score
    let next = (0..vocab)
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap();
    println!("vocabulary: {vocab}");
    println!("Kiln next token: {next}");

    let ids_text: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
    std::fs::write("token_ids.txt", ids_text.join(" "))?;
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write("logits.bin", bytes)?;

    Ok(())
}
