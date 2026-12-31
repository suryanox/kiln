// One full SmolLM2-135M layer (layer 0) with real weights.
// Writes layer_in.bin and layer_out.bin so check_layer.py can compare with PyTorch.
use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::compile_ptx;
use safetensors::{Dtype, SafeTensors};

const HIDDEN: usize = 576; // hidden_size
const INNER: usize = 1536; // intermediate_size
const HEADS: usize = 9; // num_attention_heads
const KV_HEADS: usize = 3; // num_key_value_heads
const DIM: usize = 64; // head_dim
const THETA: f32 = 100000.0; // rope_theta
const EPS: f32 = 1e-5; // rms_norm_eps

type Res<T> = Result<T, Box<dyn std::error::Error>>;
type Buf = CudaSlice<f32>;

fn grid(x: usize, y: usize, block: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    }
}

// the GPU side: a stream and the compiled kernels
struct Gpu {
    stream: Arc<CudaStream>,
    rmsnorm: CudaFunction,
    rope: CudaFunction,
    attention: CudaFunction,
    linear: CudaFunction,
    silu_mul: CudaFunction,
    add: CudaFunction,
}

impl Gpu {
    fn linear(&self, x: &Buf, w: &Buf, in_dim: usize, out_dim: usize, tokens: usize) -> Result<Buf, DriverError> {
        let mut y = self.stream.alloc_zeros::<f32>(tokens * out_dim)?;
        let (i, o) = (in_dim as i32, out_dim as i32);
        unsafe {
            self.stream.launch_builder(&self.linear)
                .arg(&i).arg(&o).arg(x).arg(w).arg(&mut y)
                .launch(grid(out_dim, tokens, 256))?;
        }
        Ok(y)
    }

    fn rmsnorm(&self, x: &Buf, w: &Buf, tokens: usize) -> Result<Buf, DriverError> {
        let mut y = self.stream.alloc_zeros::<f32>(tokens * HIDDEN)?;
        let (dim, eps) = (HIDDEN as i32, EPS);
        unsafe {
            self.stream.launch_builder(&self.rmsnorm)
                .arg(&dim).arg(&eps).arg(x).arg(w).arg(&mut y)
                .launch(grid(tokens, 1, 256))?;
        }
        Ok(y)
    }

    fn rope(&self, x: &Buf, heads: usize, tokens: usize) -> Result<Buf, DriverError> {
        let mut y = self.stream.alloc_zeros::<f32>(tokens * heads * DIM)?;
        let (h, dim, theta) = (heads as i32, DIM as i32, THETA);
        unsafe {
            self.stream.launch_builder(&self.rope)
                .arg(&h).arg(&dim).arg(&theta).arg(x).arg(&mut y)
                .launch(grid(heads, tokens, 32))?;
        }
        Ok(y)
    }

    fn attention(&self, q: &Buf, k: &Buf, v: &Buf, tokens: usize) -> Result<Buf, DriverError> {
        let mut out = self.stream.alloc_zeros::<f32>(tokens * HIDDEN)?;
        let (heads, kv_heads, dim) = (HEADS as i32, KV_HEADS as i32, DIM as i32);
        unsafe {
            self.stream.launch_builder(&self.attention)
                .arg(&heads).arg(&kv_heads).arg(&dim).arg(q).arg(k).arg(v).arg(&mut out)
                .launch(grid(HEADS, tokens, 256))?;
        }
        Ok(out)
    }

    fn silu_mul(&self, gate: &Buf, up: &Buf, len: usize) -> Result<Buf, DriverError> {
        let mut out = self.stream.alloc_zeros::<f32>(len)?;
        let n = len as i32;
        unsafe {
            self.stream.launch_builder(&self.silu_mul)
                .arg(&n).arg(gate).arg(up).arg(&mut out)
                .launch(grid(len.div_ceil(256), 1, 256))?;
        }
        Ok(out)
    }

    fn add(&self, a: &Buf, b: &Buf, len: usize) -> Result<Buf, DriverError> {
        let mut out = self.stream.alloc_zeros::<f32>(len)?;
        let n = len as i32;
        unsafe {
            self.stream.launch_builder(&self.add)
                .arg(&n).arg(a).arg(b).arg(&mut out)
                .launch(grid(len.div_ceil(256), 1, 256))?;
        }
        Ok(out)
    }
}

// read one weight of layer 0 and copy it to the GPU
fn weight(model: &SafeTensors, stream: &Arc<CudaStream>, name: &str) -> Res<Buf> {
    let tensor = model.tensor(&format!("model.layers.0.{name}.weight"))?;
    let bytes = tensor.data();
    let values: Vec<f32> = match tensor.dtype() {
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
    Ok(stream.clone_htod(&values)?)
}

fn save(path: &str, values: &[f32]) -> std::io::Result<()> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes)
}

fn main() -> Res<()> {
    let file = std::fs::read("model.safetensors")?;
    let model = SafeTensors::deserialize(&file)?;

    let ctx = CudaContext::new(0)?;
    let load = |source: &str, name: &str| -> Res<CudaFunction> {
        Ok(ctx.load_module(compile_ptx(source)?)?.load_function(name)?)
    };
    let mlp = include_str!("../mlp.cu");
    let gpu = Gpu {
        stream: ctx.default_stream(),
        rmsnorm: load(include_str!("../rmsnorm.cu"), "rmsnorm")?,
        rope: load(include_str!("../rope.cu"), "rope")?,
        attention: load(include_str!("../attention.cu"), "attention")?,
        linear: load(mlp, "linear")?,
        silu_mul: load(mlp, "silu_mul")?,
        add: load(include_str!("../add.cu"), "add")?,
    };
    let w = |name: &str| weight(&model, &gpu.stream, name);

    // made-up input: 16 tokens
    let tokens = 16;
    let len = tokens * HIDDEN;
    let x_cpu: Vec<f32> = (0..len).map(|i| (i as f32 * 0.7).sin() * 0.1).collect();
    let x = gpu.stream.clone_htod(&x_cpu)?;

    // 1. attention block
    let n1 = gpu.rmsnorm(&x, &w("input_layernorm")?, tokens)?;
    let q = gpu.linear(&n1, &w("self_attn.q_proj")?, HIDDEN, HEADS * DIM, tokens)?;
    let k = gpu.linear(&n1, &w("self_attn.k_proj")?, HIDDEN, KV_HEADS * DIM, tokens)?;
    let v = gpu.linear(&n1, &w("self_attn.v_proj")?, HIDDEN, KV_HEADS * DIM, tokens)?;
    let q = gpu.rope(&q, HEADS, tokens)?;
    let k = gpu.rope(&k, KV_HEADS, tokens)?;
    let a = gpu.attention(&q, &k, &v, tokens)?;
    let o = gpu.linear(&a, &w("self_attn.o_proj")?, HIDDEN, HIDDEN, tokens)?;
    let h = gpu.add(&x, &o, len)?; // add the input back

    // 2. feed-forward block
    let n2 = gpu.rmsnorm(&h, &w("post_attention_layernorm")?, tokens)?;
    let gate = gpu.linear(&n2, &w("mlp.gate_proj")?, HIDDEN, INNER, tokens)?;
    let up = gpu.linear(&n2, &w("mlp.up_proj")?, HIDDEN, INNER, tokens)?;
    let mixed = gpu.silu_mul(&gate, &up, tokens * INNER)?;
    let down = gpu.linear(&mixed, &w("mlp.down_proj")?, INNER, HIDDEN, tokens)?;
    let out = gpu.add(&h, &down, len)?; // add the input back again

    save("layer_in.bin", &x_cpu)?;
    save("layer_out.bin", &gpu.stream.clone_dtoh(&out)?)?;
    println!("layer 0 done: {tokens} tokens, wrote layer_in.bin and layer_out.bin");

    Ok(())
}
