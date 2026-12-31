// RMSNorm with a real SmolLM2-135M weight, checked against a CPU version.
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use safetensors::{Dtype, SafeTensors};

const TENSOR: &str = "model.layers.0.input_layernorm.weight";
const EPS: f32 = 1e-5; // rms_norm_eps from the model's config

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file = std::fs::read("model.safetensors")?;
    let model = SafeTensors::deserialize(&file)?;
    let tensor = model.tensor(TENSOR)?;
    let bytes = tensor.data();
    let w: Vec<f32> = match tensor.dtype() {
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
    };

    // made-up input: 4 tokens, each with `dim` numbers
    let dim = w.len();
    let rows = 4;
    let x_cpu: Vec<f32> = (0..rows * dim).map(|i| (i as f32 * 0.7).sin()).collect();

    // the CPU version is the answer we compare against
    let expected: Vec<f32> = x_cpu
        .chunks(dim)
        .flat_map(|row| {
            let mean = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
            let inv = 1.0 / (mean + EPS).sqrt();
            row.iter().zip(&w).map(move |(v, w)| v * inv * w)
        })
        .collect();

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = ctx.load_module(compile_ptx(include_str!("../rmsnorm.cu"))?)?;
    let kernel = module.load_function("rmsnorm")?;

    let x = stream.clone_htod(&x_cpu)?;
    let gpu_w = stream.clone_htod(&w)?;
    let mut y = stream.alloc_zeros::<f32>(rows * dim)?;

    let d = dim as i32;
    let eps = EPS;
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1), // one block per token
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(&d)
            .arg(&eps)
            .arg(&x)
            .arg(&gpu_w)
            .arg(&mut y)
            .launch(cfg)?;
    }

    let out = stream.clone_dtoh(&y)?;
    let max_diff = out
        .iter()
        .zip(&expected)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    let biggest = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!("{TENSOR}: {dim} numbers");
    println!("biggest output: {biggest:.4}");
    println!("biggest GPU vs CPU difference: {max_diff:.8}");

    Ok(())
}
