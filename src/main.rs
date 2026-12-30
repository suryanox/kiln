use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = ctx.load_module(compile_ptx(include_str!("matmul.cu"))?)?;
    let kernel = module.load_function("matmul")?;

    let n: i32 = 2048;
    let len = (n * n) as usize;
    let a = stream.clone_htod(&vec![1.0f32; len])?;
    let b = stream.clone_htod(&vec![2.0f32; len])?;
    let mut c = stream.alloc_zeros::<f32>(len)?;

    let teams = (n as u32).div_ceil(32);
    let cfg = LaunchConfig {
        grid_dim: (teams, teams, 1),
        block_dim: (16, 16, 1),
        shared_mem_bytes: 0,
    };

    let mut times = Vec::new();
    for i in 0..25 {
        stream.synchronize()?;
        let start = std::time::Instant::now();
        unsafe {
            stream
                .launch_builder(&kernel)
                .arg(&n)
                .arg(&a)
                .arg(&b)
                .arg(&mut c)
                .launch(cfg.clone())?;
        }
        stream.synchronize()?;
        if i >= 5 {
            times.push(start.elapsed().as_secs_f64()); // skip 5 warm-up runs
        }
    }
    let out = stream.clone_dtoh(&c)?;
    assert!(out.iter().all(|&v| v == 4096.0), "wrong answer");

    times.sort_by(f64::total_cmp);
    let secs = times[times.len() / 2]; // median
    println!("median = {:.4} s", secs);
    println!(
        "speed = {:.1} GFLOPS",
        2.0 * (n as f64).powi(3) / secs / 1e9
    );
    Ok(())
}
