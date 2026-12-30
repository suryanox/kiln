use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = ctx.load_module(compile_ptx(include_str!("matmul.cu"))?)?;
    let kernel = module.load_function("matmul")?;

    let n: i32 = 2;
    let a = stream.clone_htod(&[1.0f32, 2.0, 3.0, 4.0])?;
    let b = stream.clone_htod(&[5.0f32, 6.0, 7.0, 8.0])?;
    let mut c = stream.alloc_zeros::<f32>((n * n) as usize)?;

    let teams = (n as u32).div_ceil(16);
    let cfg = LaunchConfig {
        grid_dim: (teams, teams, 1),
        block_dim: (16, 16, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream.launch_builder(&kernel).arg(&n).arg(&a).arg(&b).arg(&mut c).launch(cfg)?;
    }

    println!("{:?}", stream.clone_dtoh(&c)?);
    Ok(())
}