use cudarc::driver::{CudaContext, CudaStream, DriverError, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;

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
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = ctx.load_module(compile_ptx(include_str!("../matvec.cu"))?)?;
    let f32_kernel = module.load_function("matvec_f32")?;
    let i8_kernel = module.load_function("matvec_i8")?;

    let n: i32 = 8192;
    let len = (n * n) as usize;
    // random numbers between -1 and 1, with no extra crate
    let mut seed = 42u64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    let mut w: Vec<f32> = (0..len).map(|_| random()).collect();
    // experiment: one unusually large weight
    w[0] = 100.0;
    let x_cpu: Vec<f32> = (0..n).map(|_| random()).collect();

    // quantize: each row gets its own scale, so its biggest weight maps to 127
    let scales: Vec<f32> = w
        .chunks(n as usize)
        .map(|row| row.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0)
        .collect();
    let q: Vec<i8> = w
        .iter()
        .enumerate()
        .map(|(i, v)| (v / scales[i / n as usize]).round() as i8)
        .collect();
    let s = stream.clone_htod(&scales)?;
    let ones = stream.clone_htod(&vec![1.0f32; n as usize])?;

    let w_f32 = stream.clone_htod(&w)?;
    let w_i8 = stream.clone_htod(&q)?;
    let x = stream.clone_htod(&x_cpu)?;
    let mut y = stream.alloc_zeros::<f32>(n as usize)?;

    let cfg = LaunchConfig {
        grid_dim: (n as u32, 1, 1), // one block per row
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    // f32 weights need no scaling, so every row's scale is 1.0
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

    // int8 weights: multiply each row by its scale to get back real values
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

    // how far is int8 from f32, relative to the size of the answer?
    let diff: f32 = y_f32.iter().zip(&y_i8).map(|(a, b)| (a - b).powi(2)).sum();
    let size: f32 = y_f32.iter().map(|a| a * a).sum();
    println!("error: {:.3}%", (diff / size).sqrt() * 100.0);

    Ok(())
}
