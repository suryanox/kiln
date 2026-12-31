// Causal attention with SmolLM2-135M's shape, checked against a CPU version.
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;

const HEADS: usize = 9; // num_attention_heads
const KV_HEADS: usize = 3; // num_key_value_heads
const DIM: usize = 64; // head_dim

// made-up numbers between -1 and 1
fn fake(len: usize, step: f32) -> Vec<f32> {
    (0..len).map(|i| (i as f32 * step).sin()).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // more than 256 tokens, so workers have to handle several each
    let tokens = 300;
    let q_cpu = fake(tokens * HEADS * DIM, 0.7);
    let k_cpu = fake(tokens * KV_HEADS * DIM, 0.3);
    let v_cpu = fake(tokens * KV_HEADS * DIM, 1.1);

    // the CPU version is the answer we compare against
    let mut expected = vec![0.0f32; q_cpu.len()];
    for pos in 0..tokens {
        for head in 0..HEADS {
            let q_at = (pos * HEADS + head) * DIM;
            let kv = |j: usize| (j * KV_HEADS + head / (HEADS / KV_HEADS)) * DIM;

            let scores: Vec<f32> = (0..=pos)
                .map(|j| {
                    let dot: f32 = (0..DIM).map(|d| q_cpu[q_at + d] * k_cpu[kv(j) + d]).sum();
                    dot / (DIM as f32).sqrt()
                })
                .collect();
            let biggest = scores.iter().fold(f32::MIN, |m, &s| m.max(s));
            let weights: Vec<f32> = scores.iter().map(|s| (s - biggest).exp()).collect();
            let sum: f32 = weights.iter().sum();

            for d in 0..DIM {
                let mixed: f32 = (0..=pos).map(|j| weights[j] * v_cpu[kv(j) + d]).sum();
                expected[q_at + d] = mixed / sum;
            }
        }
    }

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = ctx.load_module(compile_ptx(include_str!("../attention.cu"))?)?;
    let kernel = module.load_function("attention")?;

    let q = stream.clone_htod(&q_cpu)?;
    let k = stream.clone_htod(&k_cpu)?;
    let v = stream.clone_htod(&v_cpu)?;
    let mut out = stream.alloc_zeros::<f32>(q_cpu.len())?;

    let heads = HEADS as i32;
    let kv_heads = KV_HEADS as i32;
    let dim = DIM as i32;
    let cfg = LaunchConfig {
        grid_dim: (HEADS as u32, tokens as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(&heads)
            .arg(&kv_heads)
            .arg(&dim)
            .arg(&q)
            .arg(&k)
            .arg(&v)
            .arg(&mut out)
            .launch(cfg)?;
    }

    let got = stream.clone_dtoh(&out)?;
    let max_diff = got
        .iter()
        .zip(&expected)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    println!("attention: {tokens} tokens, {HEADS} heads, {KV_HEADS} kv heads");
    println!("biggest GPU vs CPU difference: {max_diff:.8}");

    Ok(())
}
