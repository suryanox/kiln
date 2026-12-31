// RoPE with SmolLM2-135M's settings, checked against a CPU version.
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;

const HEADS: usize = 9; // num_attention_heads
const DIM: usize = 64; // head_dim
const THETA: f32 = 100000.0; // rope_theta

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // made-up input: 128 tokens
    let tokens = 128;
    let len = tokens * HEADS * DIM;
    let x_cpu: Vec<f32> = (0..len).map(|i| (i as f32 * 0.7).sin()).collect();

    // the CPU version is the answer we compare against
    let half = DIM / 2;
    let mut expected = vec![0.0f32; len];
    for pos in 0..tokens {
        for head in 0..HEADS {
            let offset = (pos * HEADS + head) * DIM;
            for i in 0..half {
                let angle = pos as f32 * THETA.powf(-2.0 * i as f32 / DIM as f32);
                let (s, c) = angle.sin_cos();
                let a = x_cpu[offset + i];
                let b = x_cpu[offset + i + half];
                expected[offset + i] = a * c - b * s;
                expected[offset + i + half] = b * c + a * s;
            }
        }
    }

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = ctx.load_module(compile_ptx(include_str!("../rope.cu"))?)?;
    let kernel = module.load_function("rope")?;

    let x = stream.clone_htod(&x_cpu)?;
    let mut y = stream.alloc_zeros::<f32>(len)?;

    let heads = HEADS as i32;
    let dim = DIM as i32;
    let theta = THETA;
    let cfg = LaunchConfig {
        grid_dim: (HEADS as u32, tokens as u32, 1),
        block_dim: (32, 1, 1), // one worker per pair
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(&heads)
            .arg(&dim)
            .arg(&theta)
            .arg(&x)
            .arg(&mut y)
            .launch(cfg)?;
    }

    let out = stream.clone_dtoh(&y)?;
    let max_diff = out
        .iter()
        .zip(&expected)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    println!("RoPE: {tokens} tokens, {HEADS} heads, {DIM} numbers each");
    println!("biggest GPU vs CPU difference: {max_diff:.8}");

    Ok(())
}
