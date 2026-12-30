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
    let w_f32 = stream.clone_htod(&vec![1.0f32; len])?;
    let w_i8 = stream.clone_htod(&vec![2i8; len])?;
    let x = stream.clone_htod(&vec![1.0f32; n as usize])?;
    let mut y = stream.alloc_zeros::<f32>(n as usize)?;

    let cfg = LaunchConfig {
        grid_dim: (n as u32, 1, 1), // one block per row
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    // f32 weights: 1.0, so scale is 1.0
    let one = 1.0f32;
    let secs = median(&stream, || {
        unsafe {
            stream
                .launch_builder(&f32_kernel)
                .arg(&n)
                .arg(&one)
                .arg(&w_f32)
                .arg(&x)
                .arg(&mut y)
                .launch(cfg.clone())?;
        }
        Ok(())
    })?;
    assert!(stream.clone_dtoh(&y)?.iter().all(|&v| v == n as f32), "f32 wrong");
    println!("f32:  {:.3} ms", secs * 1000.0);

    // int8 weights: 2, with scale 0.5, means 1.0
    let half = 0.5f32;
    let secs = median(&stream, || {
        unsafe {
            stream
                .launch_builder(&i8_kernel)
                .arg(&n)
                .arg(&half)
                .arg(&w_i8)
                .arg(&x)
                .arg(&mut y)
                .launch(cfg.clone())?;
        }
        Ok(())
    })?;
    assert!(stream.clone_dtoh(&y)?.iter().all(|&v| v == n as f32), "int8 wrong");
    println!("int8: {:.3} ms", secs * 1000.0);

    Ok(())
}
