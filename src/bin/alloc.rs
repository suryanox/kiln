// How much does allocating and freeing a GPU buffer cost?
// Every kernel in Kiln currently gets a fresh output buffer.
// Usage: cargo run --release --bin alloc
use kiln::{Gpu, Res};

fn main() -> Res<()> {
    let gpu = Gpu::new()?;
    let runs = 10_000;

    // the sizes used while generating one token: hidden and intermediate
    for len in [576usize, 1536] {
        gpu.stream.synchronize()?;
        let start = std::time::Instant::now();
        for _ in 0..runs {
            // safe here: the buffer is never read, only dropped
            let buf = unsafe { gpu.stream.alloc::<f32>(len) }?;
            drop(std::hint::black_box(buf));
        }
        gpu.stream.synchronize()?;
        let each = start.elapsed().as_secs_f64() * 1e6 / runs as f64;
        println!("{len:>5} floats: {each:.2} us per alloc + free");
    }

    Ok(())
}
