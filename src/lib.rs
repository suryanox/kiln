use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig,
    PushKernelArg, sys,
};
use cudarc::nvrtc::compile_ptx;
use half::f16;
use safetensors::{Dtype, SafeTensors};

pub const HIDDEN: usize = 576;
pub const INNER: usize = 1536;
pub const HEADS: usize = 9;
pub const KV_HEADS: usize = 3;
pub const DIM: usize = 64;
pub const LAYERS: usize = 30;
const THETA: f32 = 100000.0;
const EPS: f32 = 1e-5;

pub type Res<T> = Result<T, Box<dyn std::error::Error>>;
pub type Buf = CudaSlice<f32>;
pub type Position = CudaSlice<i32>;
pub type Span = (&'static str, CudaEvent, CudaEvent);

pub const MAX_TOKENS: usize = 1024;

pub struct Cache {
    k: Buf,
    v: Buf,
}

pub fn values(model: &SafeTensors, name: &str) -> Res<Vec<f32>> {
    let tensor = model.tensor(name)?;
    let bytes = tensor.data();
    Ok(match tensor.dtype() {
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Dtype::BF16 => bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
            .collect(),
        other => return Err(format!("unsupported type {other:?}").into()),
    })
}

#[derive(Clone, Copy, PartialEq)]
pub enum Precision {
    F32,
    F16,
    Int8,
}

impl Precision {
    fn from_env() -> Self {
        let set = |name: &str| std::env::var(name).is_ok();
        if set("KILN_INT8") {
            Self::Int8
        } else if set("KILN_FP16") {
            Self::F16
        } else {
            Self::F32
        }
    }
}

pub enum Weights {
    F32(Buf),
    F16(CudaSlice<u16>),
    I8 { w: CudaSlice<i8>, scale: Buf },
}

pub struct Layer {
    input_norm: Buf,
    q: Weights,
    k: Weights,
    v: Weights,
    o: Weights,
    post_norm: Buf,
    gate: Weights,
    up: Weights,
    down: Weights,
}

fn grid(x: usize, y: usize, block: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    }
}

pub struct Gpu {
    ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    rmsnorm: CudaFunction,
    rope: CudaFunction,
    attention: CudaFunction,
    linear: CudaFunction,
    silu_mul: CudaFunction,
    add: CudaFunction,
    rope_cache: CudaFunction,
    attention_at: CudaFunction,
    gated: CudaFunction,
    add_rmsnorm: CudaFunction,
    linear_i8: CudaFunction,
    gated_i8: CudaFunction,
    qkv_f32: CudaFunction,
    qkv_i8: CudaFunction,
    linear_f16: CudaFunction,
    gated_f16: CudaFunction,
    qkv_f16: CudaFunction,
    pub precision: Precision,
    pool: RefCell<HashMap<usize, Vec<Buf>>>,
    reuse: bool,
    pub profile: RefCell<Option<Vec<Span>>>,
}

impl Gpu {
    pub fn new() -> Res<Self> {
        let ctx = CudaContext::new(0)?;
        unsafe { ctx.disable_event_tracking() };
        let load = |source: &str, name: &str| -> Res<CudaFunction> {
            Ok(ctx.load_module(compile_ptx(source)?)?.load_function(name)?)
        };
        let mlp = include_str!("mlp.cu");
        let kv = include_str!("kvcache.cu");
        Ok(Gpu {
            stream: ctx.new_stream()?,
            rmsnorm: load(include_str!("rmsnorm.cu"), "rmsnorm")?,
            rope: load(include_str!("rope.cu"), "rope")?,
            attention: load(include_str!("attention.cu"), "attention")?,
            linear: load(mlp, "linear_fast")?,
            silu_mul: load(mlp, "silu_mul")?,
            add: load(include_str!("add.cu"), "add")?,
            rope_cache: load(kv, "rope_cache")?,
            attention_at: load(kv, "attention_at")?,
            gated: load(mlp, "gated")?,
            add_rmsnorm: load(include_str!("rmsnorm.cu"), "add_rmsnorm")?,
            linear_i8: load(mlp, "linear_i8")?,
            gated_i8: load(mlp, "gated_i8")?,
            qkv_f32: load(mlp, "qkv_f32")?,
            qkv_i8: load(mlp, "qkv_i8")?,
            linear_f16: load(mlp, "linear_f16")?,
            gated_f16: load(mlp, "gated_f16")?,
            qkv_f16: load(mlp, "qkv_f16")?,
            precision: Precision::from_env(),
            pool: Default::default(),
            reuse: std::env::var("KILN_NO_POOL").is_err(),
            profile: RefCell::new(None),
            ctx,
        })
    }

    pub fn load_layer(&self, model: &SafeTensors, n: usize) -> Res<Layer> {
        let read = |name: &str| values(model, &format!("model.layers.{n}.{name}.weight"));
        let norm = |name: &str| -> Res<Buf> { Ok(self.stream.clone_htod(&read(name)?)?) };
        let w = |name: &str, in_dim: usize| -> Res<Weights> { self.weights(&read(name)?, in_dim) };
        Ok(Layer {
            input_norm: norm("input_layernorm")?,
            q: w("self_attn.q_proj", HIDDEN)?,
            k: w("self_attn.k_proj", HIDDEN)?,
            v: w("self_attn.v_proj", HIDDEN)?,
            o: w("self_attn.o_proj", HIDDEN)?,
            post_norm: norm("post_attention_layernorm")?,
            gate: w("mlp.gate_proj", HIDDEN)?,
            up: w("mlp.up_proj", HIDDEN)?,
            down: w("mlp.down_proj", INNER)?,
        })
    }

    pub fn weights(&self, data: &[f32], in_dim: usize) -> Res<Weights> {
        Ok(match self.precision {
            Precision::F32 => Weights::F32(self.stream.clone_htod(data)?),
            Precision::F16 => {
                let half: Vec<u16> = data.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
                Weights::F16(self.stream.clone_htod(&half)?)
            }
            Precision::Int8 => self.int8_weights(data, in_dim)?,
        })
    }

    fn int8_weights(&self, data: &[f32], in_dim: usize) -> Res<Weights> {
        let mut q = Vec::with_capacity(data.len());
        let mut scales = Vec::with_capacity(data.len() / in_dim);
        for row in data.chunks(in_dim) {
            let biggest = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let scale = if biggest == 0.0 { 1.0 } else { biggest / 127.0 };
            q.extend(row.iter().map(|v| (v / scale).round() as i8));
            scales.push(scale);
        }
        Ok(Weights::I8 {
            w: self.stream.clone_htod(&q)?,
            scale: self.stream.clone_htod(&scales)?,
        })
    }

    pub fn layer(&self, x: &Buf, w: &Layer, tokens: usize) -> Result<Buf, DriverError> {
        let len = tokens * HIDDEN;

        let n1 = self.rmsnorm(x, &w.input_norm, tokens)?;
        let q = self.linear(&n1, &w.q, HIDDEN, HEADS * DIM, tokens)?;
        let k = self.linear(&n1, &w.k, HIDDEN, KV_HEADS * DIM, tokens)?;
        let v = self.linear(&n1, &w.v, HIDDEN, KV_HEADS * DIM, tokens)?;
        let q = self.rope(&q, HEADS, tokens)?;
        let k = self.rope(&k, KV_HEADS, tokens)?;
        let a = self.attention(&q, &k, &v, tokens)?;
        let o = self.linear(&a, &w.o, HIDDEN, HIDDEN, tokens)?;
        let h = self.add(x, &o, len)?;

        let n2 = self.rmsnorm(&h, &w.post_norm, tokens)?;
        let gate = self.linear(&n2, &w.gate, HIDDEN, INNER, tokens)?;
        let up = self.linear(&n2, &w.up, HIDDEN, INNER, tokens)?;
        let mixed = self.silu_mul(&gate, &up, tokens * INNER)?;
        let down = self.linear(&mixed, &w.down, INNER, HIDDEN, tokens)?;
        self.add(&h, &down, len)
    }

    pub fn new_cache(&self) -> Res<Cache> {
        let len = MAX_TOKENS * KV_HEADS * DIM;
        Ok(Cache {
            k: self.stream.alloc_zeros::<f32>(len)?,
            v: self.stream.alloc_zeros::<f32>(len)?,
        })
    }

    pub fn timed<T>(&self, name: &'static str, step: impl FnOnce() -> Result<T, DriverError>) -> Result<T, DriverError> {
        if self.profile.borrow().is_none() {
            return step();
        }
        let start = self.mark()?;
        let result = step()?;
        let end = self.mark()?;
        if let Some(spans) = self.profile.borrow_mut().as_mut() {
            spans.push((name, start, end));
        }
        Ok(result)
    }

    fn mark(&self) -> Result<CudaEvent, DriverError> {
        let event = self.ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        event.record(&self.stream)?;
        Ok(event)
    }

    pub fn step_times(&self) -> Result<Option<BTreeMap<&'static str, f64>>, DriverError> {
        self.stream.synchronize()?;
        let profile = self.profile.borrow();
        let Some(spans) = profile.as_ref() else {
            return Ok(None);
        };
        let mut times = BTreeMap::new();
        for (name, start, end) in spans {
            *times.entry(*name).or_insert(0.0) += f64::from(start.elapsed_ms(end)?) / 1000.0;
        }
        Ok(Some(times))
    }

    pub fn layer_cached(&self, x: &Buf, w: &Layer, cache: &mut Cache, position: &Position, tokens: usize) -> Result<Buf, DriverError> {
        let len = tokens * HIDDEN;

        let n1 = self.timed("rmsnorm", || self.rmsnorm(x, &w.input_norm, tokens))?;
        let (q_raw, k_raw, v) = self.timed("q k v o projections", || self.qkv(&n1, w, tokens))?;
        self.recycle(n1);
        let q = self.timed("rope + cache", || self.rope_cache(&q_raw, &k_raw, &v, cache, position, tokens))?;
        self.recycle(q_raw);
        self.recycle(k_raw);
        self.recycle(v);
        let a = self.timed("attention", || self.attention_at(&q, cache, position, tokens))?;
        self.recycle(q);
        let o = self.timed("q k v o projections", || self.linear(&a, &w.o, HIDDEN, HIDDEN, tokens))?;
        self.recycle(a);
        let (h, n2) = self.timed("add + rmsnorm", || self.add_norm(x, &o, &w.post_norm, tokens))?;
        self.recycle(o);

        let mixed = self.timed("feed-forward", || self.gated(&n2, &w.gate, &w.up, tokens))?;
        self.recycle(n2);
        let down = self.timed("feed-forward", || self.linear(&mixed, &w.down, INNER, HIDDEN, tokens))?;
        self.recycle(mixed);
        let out = self.timed("add", || self.add(&h, &down, len))?;
        self.recycle(h);
        self.recycle(down);
        Ok(out)
    }

    pub fn recycle(&self, buf: Buf) {
        if self.reuse {
            self.pool.borrow_mut().entry(buf.len()).or_default().push(buf);
        }
    }

    fn add_norm(&self, a: &Buf, b: &Buf, w: &Buf, tokens: usize) -> Result<(Buf, Buf), DriverError> {
        let mut h = self.scratch(tokens * HIDDEN)?;
        let mut y = self.scratch(tokens * HIDDEN)?;
        let (dim, eps) = (HIDDEN as i32, EPS);
        unsafe {
            self.stream.launch_builder(&self.add_rmsnorm)
                .arg(&dim).arg(&eps).arg(a).arg(b).arg(w).arg(&mut h).arg(&mut y)
                .launch(grid(tokens, 1, 256))?;
        }
        Ok((h, y))
    }

    fn qkv(&self, x: &Buf, w: &Layer, tokens: usize) -> Result<(Buf, Buf, Buf), DriverError> {
        let (q_dim, kv_dim) = (HEADS * DIM, KV_HEADS * DIM);
        let mut q = self.scratch(tokens * q_dim)?;
        let mut k = self.scratch(tokens * kv_dim)?;
        let mut v = self.scratch(tokens * kv_dim)?;
        let (i, qd, kvd) = (HIDDEN as i32, q_dim as i32, kv_dim as i32);
        let cfg = grid(q_dim + 2 * kv_dim, tokens, 32);
        match (&w.q, &w.k, &w.v) {
            (Weights::F32(qw), Weights::F32(kw), Weights::F32(vw)) => unsafe {
                self.stream.launch_builder(&self.qkv_f32)
                    .arg(&i).arg(&qd).arg(&kvd).arg(x)
                    .arg(qw).arg(kw).arg(vw)
                    .arg(&mut q).arg(&mut k).arg(&mut v)
                    .launch(cfg)?;
            },
            (
                Weights::I8 { w: qw, scale: qs },
                Weights::I8 { w: kw, scale: ks },
                Weights::I8 { w: vw, scale: vs },
            ) => unsafe {
                self.stream.launch_builder(&self.qkv_i8)
                    .arg(&i).arg(&qd).arg(&kvd).arg(x)
                    .arg(qw).arg(kw).arg(vw)
                    .arg(qs).arg(ks).arg(vs)
                    .arg(&mut q).arg(&mut k).arg(&mut v)
                    .launch(cfg)?;
            },
            (Weights::F16(qw), Weights::F16(kw), Weights::F16(vw)) => unsafe {
                self.stream.launch_builder(&self.qkv_f16)
                    .arg(&i).arg(&qd).arg(&kvd).arg(x)
                    .arg(qw).arg(kw).arg(vw)
                    .arg(&mut q).arg(&mut k).arg(&mut v)
                    .launch(cfg)?;
            },
            _ => unreachable!("q, k and v are always loaded the same way"),
        }
        Ok((q, k, v))
    }

    fn rope_cache(&self, q: &Buf, k: &Buf, v: &Buf, cache: &mut Cache, position: &Position, tokens: usize) -> Result<Buf, DriverError> {
        let mut out = self.scratch(tokens * HEADS * DIM)?;
        let (heads, kv_heads, dim, theta) = (HEADS as i32, KV_HEADS as i32, DIM as i32, THETA);
        unsafe {
            self.stream.launch_builder(&self.rope_cache)
                .arg(position).arg(&heads).arg(&kv_heads).arg(&dim).arg(&theta)
                .arg(q).arg(k).arg(v)
                .arg(&mut out).arg(&mut cache.k).arg(&mut cache.v)
                .launch(grid(HEADS + 2 * KV_HEADS, tokens, 32))?;
        }
        Ok(out)
    }

    fn attention_at(&self, q: &Buf, cache: &Cache, position: &Position, tokens: usize) -> Result<Buf, DriverError> {
        let mut out = self.scratch(tokens * HIDDEN)?;
        let (heads, kv_heads, dim) = (HEADS as i32, KV_HEADS as i32, DIM as i32);
        unsafe {
            self.stream.launch_builder(&self.attention_at)
                .arg(position).arg(&heads).arg(&kv_heads).arg(&dim)
                .arg(q).arg(&cache.k).arg(&cache.v).arg(&mut out)
                .launch(grid(HEADS, tokens, 256))?;
        }
        Ok(out)
    }

    fn gated(&self, x: &Buf, gate_w: &Weights, up_w: &Weights, tokens: usize) -> Result<Buf, DriverError> {
        let mut out = self.scratch(tokens * INNER)?;
        let (i, o) = (HIDDEN as i32, INNER as i32);
        let cfg = grid(INNER, tokens, 32);
        match (gate_w, up_w) {
            (Weights::F32(g), Weights::F32(u)) => unsafe {
                self.stream.launch_builder(&self.gated)
                    .arg(&i).arg(&o).arg(x).arg(g).arg(u).arg(&mut out)
                    .launch(cfg)?;
            },
            (Weights::I8 { w: g, scale: gs }, Weights::I8 { w: u, scale: us }) => unsafe {
                self.stream.launch_builder(&self.gated_i8)
                    .arg(&i).arg(&o).arg(x).arg(g).arg(gs).arg(u).arg(us).arg(&mut out)
                    .launch(cfg)?;
            },
            (Weights::F16(g), Weights::F16(u)) => unsafe {
                self.stream.launch_builder(&self.gated_f16)
                    .arg(&i).arg(&o).arg(x).arg(g).arg(u).arg(&mut out)
                    .launch(cfg)?;
            },
            _ => unreachable!("gate and up are always loaded the same way"),
        }
        Ok(out)
    }

    fn scratch(&self, len: usize) -> Result<Buf, DriverError> {
        if let Some(buf) = self.pool.borrow_mut().get_mut(&len).and_then(Vec::pop) {
            return Ok(buf);
        }
        unsafe { self.stream.alloc::<f32>(len) }
    }

    pub fn linear(&self, x: &Buf, w: &Weights, in_dim: usize, out_dim: usize, tokens: usize) -> Result<Buf, DriverError> {
        let mut y = self.scratch(tokens * out_dim)?;
        let (i, o) = (in_dim as i32, out_dim as i32);
        let cfg = grid(out_dim, tokens, 32);
        match w {
            Weights::F32(w) => unsafe {
                self.stream.launch_builder(&self.linear)
                    .arg(&i).arg(&o).arg(x).arg(w).arg(&mut y)
                    .launch(cfg)?;
            },
            Weights::F16(w) => unsafe {
                self.stream.launch_builder(&self.linear_f16)
                    .arg(&i).arg(&o).arg(x).arg(w).arg(&mut y)
                    .launch(cfg)?;
            },
            Weights::I8 { w, scale } => unsafe {
                self.stream.launch_builder(&self.linear_i8)
                    .arg(&i).arg(&o).arg(x).arg(w).arg(scale).arg(&mut y)
                    .launch(cfg)?;
            },
        }
        Ok(y)
    }

    pub fn rmsnorm(&self, x: &Buf, w: &Buf, tokens: usize) -> Result<Buf, DriverError> {
        let mut y = self.scratch(tokens * HIDDEN)?;
        let (dim, eps) = (HIDDEN as i32, EPS);
        unsafe {
            self.stream.launch_builder(&self.rmsnorm)
                .arg(&dim).arg(&eps).arg(x).arg(w).arg(&mut y)
                .launch(grid(tokens, 1, 256))?;
        }
        Ok(y)
    }

    fn rope(&self, x: &Buf, heads: usize, tokens: usize) -> Result<Buf, DriverError> {
        let mut y = self.scratch(tokens * heads * DIM)?;
        let (h, dim, theta) = (heads as i32, DIM as i32, THETA);
        unsafe {
            self.stream.launch_builder(&self.rope)
                .arg(&h).arg(&dim).arg(&theta).arg(x).arg(&mut y)
                .launch(grid(heads, tokens, 32))?;
        }
        Ok(y)
    }

    fn attention(&self, q: &Buf, k: &Buf, v: &Buf, tokens: usize) -> Result<Buf, DriverError> {
        let mut out = self.scratch(tokens * HIDDEN)?;
        let (heads, kv_heads, dim) = (HEADS as i32, KV_HEADS as i32, DIM as i32);
        unsafe {
            self.stream.launch_builder(&self.attention)
                .arg(&heads).arg(&kv_heads).arg(&dim).arg(q).arg(k).arg(v).arg(&mut out)
                .launch(grid(HEADS, tokens, 256))?;
        }
        Ok(out)
    }

    fn silu_mul(&self, gate: &Buf, up: &Buf, len: usize) -> Result<Buf, DriverError> {
        let mut out = self.scratch(len)?;
        let n = len as i32;
        unsafe {
            self.stream.launch_builder(&self.silu_mul)
                .arg(&n).arg(gate).arg(up).arg(&mut out)
                .launch(grid(len.div_ceil(256), 1, 256))?;
        }
        Ok(out)
    }

    fn add(&self, a: &Buf, b: &Buf, len: usize) -> Result<Buf, DriverError> {
        let mut out = self.scratch(len)?;
        let n = len as i32;
        unsafe {
            self.stream.launch_builder(&self.add)
                .arg(&n).arg(a).arg(b).arg(&mut out)
                .launch(grid(len.div_ceil(256), 1, 256))?;
        }
        Ok(out)
    }
}
