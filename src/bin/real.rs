// Run one real SmolLM2-135M weight matrix: f32 vs per-row int8.
use cudarc::driver::{CudaContext, CudaStream, DriverError, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use safetensors::{Dtype, SafeTensors};

const TENSOR: &str = "model.layers.0.mlp.gate_proj.weight";

// Run 25 times, skip 5 warm-ups, return the median time in seconds.
fn median(
    stream: &CudaStream,
    mut run: impl FnMut() -> Result<(), DriverError>,
) -> Result<f64, DriverError> {
    let mut times = Vec::new();
    for i in 0..25 {
        stream.synchronize()?;
        let start = std::time::Instant::now();
        run()?;
        stream.synchronize()?;
        if i >= 5 {
            times.push(start.elapsed().as_secs_f64());
        }
    }
    times.sort_by(f64::total_cmp);
    Ok(times[times.len() / 2])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // load the matrix from the model file
    let file = std::fs::read("model.safetensors")?;
    let model = SafeTensors::deserialize(&file)?;
    let tensor = model.tensor(TENSOR)?;
    let (rows, cols) = (tensor.shape()[0], tensor.shape()[1]);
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
    println!("{TENSOR}: {rows} x {cols}");

    // made-up input between -1 and 1
    let x_cpu: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.7).sin()).collect();

    // int8 with one scale per row
    let scales: Vec<f32> = w
        .chunks(cols)
        .map(|row| row.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0)
        .collect();
    let q: Vec<i8> = w
        .iter()
        .enumerate()
        .map(|(i, v)| (v / scales[i / cols]).round() as i8)
        .collect();

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = ctx.load_module(compile_ptx(include_str!("../matvec.cu"))?)?;
    let f32_kernel = module.load_function("matvec_f32")?;
    let i8_kernel = module.load_function("matvec_i8")?;

    let w_f32 = stream.clone_htod(&w)?;
    let w_i8 = stream.clone_htod(&q)?;
    let x = stream.clone_htod(&x_cpu)?;
    let s = stream.clone_htod(&scales)?;
    let ones = stream.clone_htod(&vec![1.0f32; rows])?;
    let mut y = stream.alloc_zeros::<f32>(rows)?;

    let n = cols as i32; // the kernel loops over columns
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1), // one block per row
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    let secs = median(&stream, || {
        unsafe {
            stream
                .launch_builder(&f32_kernel)
                .arg(&n)
                .arg(&ones)
                .arg(&w_f32)
                .arg(&x)
                .arg(&mut y)
                .launch(cfg.clone())?;
        }
        Ok(())
    })?;
    let y_f32 = stream.clone_dtoh(&y)?;
    println!("f32:  {:.3} ms", secs * 1000.0);

    let secs = median(&stream, || {
        unsafe {
            stream
                .launch_builder(&i8_kernel)
                .arg(&n)
                .arg(&s)
                .arg(&w_i8)
                .arg(&x)
                .arg(&mut y)
                .launch(cfg.clone())?;
        }
        Ok(())
    })?;
    let y_i8 = stream.clone_dtoh(&y)?;
    println!("int8: {:.3} ms", secs * 1000.0);

    let diff: f32 = y_f32.iter().zip(&y_i8).map(|(a, b)| (a - b).powi(2)).sum();
    let size: f32 = y_f32.iter().map(|a| a * a).sum();
    println!("error: {:.3}%", (diff / size).sqrt() * 100.0);

    Ok(())
}
