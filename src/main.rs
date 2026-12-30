use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = ctx.load_module(compile_ptx(include_str!("double.cu"))?)?;
    let kernel = module.load_function("double_it")?;

    let n: i32 = 1_000_000;
    let input: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let mut data = stream.clone_htod(&input)?;

    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(256), 1, 1),    // 4 blocks
        block_dim: (256, 1, 1), // 256 threads each
        shared_mem_bytes: 0,
    };
    unsafe {
        stream.launch_builder(&kernel).arg(&n).arg(&mut data).launch(cfg)?;
    }

    let out = stream.clone_dtoh(&data)?;
    println!("last = {}", out[n as usize - 1]);
    Ok(())
}