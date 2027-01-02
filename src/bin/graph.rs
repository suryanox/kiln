use std::time::Instant;

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg, sys};
use cudarc::nvrtc::compile_ptx;
use kiln::{HIDDEN, Res};

const LAUNCHES: usize = 270;
const RUNS: usize = 200;

fn main() -> Res<()> {
    let ctx = CudaContext::new(0)?;
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream()?;
    let add = ctx
        .load_module(compile_ptx(include_str!("../add.cu"))?)?
        .load_function("add")?;

    let a = stream.clone_htod(&vec![1.0f32; HIDDEN])?;
    let b = stream.clone_htod(&vec![2.0f32; HIDDEN])?;
    let mut out = stream.alloc_zeros::<f32>(HIDDEN)?;

    let n = HIDDEN as i32;
    let config = LaunchConfig {
        grid_dim: (HIDDEN.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launch_all = || -> Res<()> {
        for _ in 0..LAUNCHES {
            unsafe {
                stream
                    .launch_builder(&add)
                    .arg(&n)
                    .arg(&a)
                    .arg(&b)
                    .arg(&mut out)
                    .launch(config)?;
            }
        }
        Ok(())
    };

    stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    launch_all()?;
    let graph = stream
        .end_capture(sys::CUgraphInstantiate_flags(0))?
        .ok_or("nothing was captured")?;

    let measure = |name: &str, step: &mut dyn FnMut() -> Res<()>| -> Res<()> {
        for _ in 0..RUNS {
            step()?;
        }
        stream.synchronize()?;

        let (mut queue, mut total) = (0.0, 0.0);
        for _ in 0..RUNS {
            let start = Instant::now();
            step()?;
            queue += start.elapsed().as_secs_f64();
            stream.synchronize()?;
            total += start.elapsed().as_secs_f64();
        }
        let ms = 1000.0 / RUNS as f64;
        println!("{name:<8} queuing {:.3} ms, total {:.3} ms", queue * ms, total * ms);
        Ok(())
    };

    measure("launches", &mut launch_all)?;
    measure("graph", &mut || Ok(graph.launch()?))?;

    Ok(())
}
