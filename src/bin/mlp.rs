// Feed-forward block with real SmolLM2-135M weights, checked against a CPU version.
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use safetensors::{Dtype, SafeTensors};

const HIDDEN: usize = 576; // hidden_size
const INNER: usize = 1536; // intermediate_size

fn load(model: &SafeTensors, name: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let tensor = model.tensor(name)?;
    let bytes = tensor.data();
    Ok(match tensor.dtype() {
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        // bfloat16 is the top half of an f32
        Dtype::BF16 => bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
            .collect(),
        other => return Err(format!("unsupported type {other:?}").into()),
    })
}

// CPU version of `linear`
fn linear(x: &[f32], w: &[f32], in_dim: usize) -> Vec<f32> {
    x.chunks(in_dim)
        .flat_map(|token| {
            w.chunks(in_dim)
                .map(move |row| token.iter().zip(row).map(|(a, b)| a * b).sum::<f32>())
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file = std::fs::read("model.safetensors")?;
    let model = SafeTensors::deserialize(&file)?;
    let gate_w = load(&model, "model.layers.0.mlp.gate_proj.weight")?;
    let up_w = load(&model, "model.layers.0.mlp.up_proj.weight")?;
    let down_w = load(&model, "model.layers.0.mlp.down_proj.weight")?;

    // made-up input: 8 tokens
    let tokens = 8;
    let x_cpu: Vec<f32> = (0..tokens * HIDDEN).map(|i| (i as f32 * 0.7).sin()).collect();

    // the CPU version is the answer we compare against
    let gate = linear(&x_cpu, &gate_w, HIDDEN);
    let up = linear(&x_cpu, &up_w, HIDDEN);
    let mixed: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    let expected = linear(&mixed, &down_w, INNER);

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = ctx.load_module(compile_ptx(include_str!("../mlp.cu"))?)?;
    let linear_kernel = module.load_function("linear")?;
    let silu_kernel = module.load_function("silu_mul")?;

    let x = stream.clone_htod(&x_cpu)?;
    let gate_w = stream.clone_htod(&gate_w)?;
    let up_w = stream.clone_htod(&up_w)?;
    let down_w = stream.clone_htod(&down_w)?;
    let mut gate = stream.alloc_zeros::<f32>(tokens * INNER)?;
    let mut up = stream.alloc_zeros::<f32>(tokens * INNER)?;
    let mut mixed = stream.alloc_zeros::<f32>(tokens * INNER)?;
    let mut out = stream.alloc_zeros::<f32>(tokens * HIDDEN)?;

    let hidden = HIDDEN as i32;
    let inner = INNER as i32;
    let n = (tokens * INNER) as i32;

    // one block per output number
    let widen = LaunchConfig {
        grid_dim: (INNER as u32, tokens as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let narrow = LaunchConfig {
        grid_dim: (HIDDEN as u32, tokens as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let each = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    unsafe {
        // 576 -> 1536, twice
        stream
            .launch_builder(&linear_kernel)
            .arg(&hidden)
            .arg(&inner)
            .arg(&x)
            .arg(&gate_w)
            .arg(&mut gate)
            .launch(widen.clone())?;
        stream
            .launch_builder(&linear_kernel)
            .arg(&hidden)
            .arg(&inner)
            .arg(&x)
            .arg(&up_w)
            .arg(&mut up)
            .launch(widen)?;
        // SiLU(gate) * up
        stream
            .launch_builder(&silu_kernel)
            .arg(&n)
            .arg(&gate)
            .arg(&up)
            .arg(&mut mixed)
            .launch(each)?;
        // 1536 -> 576
        stream
            .launch_builder(&linear_kernel)
            .arg(&inner)
            .arg(&hidden)
            .arg(&mixed)
            .arg(&down_w)
            .arg(&mut out)
            .launch(narrow)?;
    }

    let got = stream.clone_dtoh(&out)?;
    let max_diff = got
        .iter()
        .zip(&expected)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    let biggest = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!("feed-forward: {tokens} tokens, {HIDDEN} -> {INNER} -> {HIDDEN}");
    println!("biggest output: {biggest:.4}");
    println!("biggest GPU vs CPU difference: {max_diff:.8}");

    Ok(())
}
