//! Experimental direct FlashAttention. No quadratic score allocation or autotune fallback.
use burn::tensor::{Tensor as BurnTensor, TensorCreationOptions};
use burn_backend::{ExecutionError, ops::AttentionModuleOptions};
use burn_cubecl::{
    CubeBackend,
    fusion::{CubeFusionHandle, FusionCubeRuntime},
    kernel::attention::flash_attention,
};
use burn_fusion::{
    Fusion,
    custom::{
        CustomOpIr, HandleContainer, Operation, OperationIr, OperationOutput, ScalarIr, StreamId,
        TensorIr,
    },
};
use cubek::attention::forward::{
    launch::{BlueprintStrategy, Strategy},
    routines::blackbox_accelerated::BlackboxAcceleratedStrategy,
};
use std::{
    collections::{HashMap, HashSet},
    sync::atomic::{AtomicU64, Ordering},
    sync::{Mutex, OnceLock},
};
type Gpu = Fusion<CubeBackend>;
static ACCELERATED: AtomicU64 = AtomicU64::new(0);
static UNIT: AtomicU64 = AtomicU64::new(0);
static FAST_TILE_HITS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn get_contig(
    handles: &mut HandleContainer<CubeFusionHandle>,
    ir: &TensorIr,
) -> burn_cubecl::tensor::CubeTensor {
    let t = handles.get_float_tensor::<CubeBackend>(ir);
    if t.is_contiguous() {
        t
    } else {
        burn_cubecl::kernel::into_contiguous(t)
    }
}

fn failures() -> &'static Mutex<HashSet<String>> {
    static SET: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    SET.get_or_init(|| Mutex::new(HashSet::new()))
}

fn chosen_tile() -> &'static Mutex<HashMap<String, usize>> {
    static MAP: OnceLock<Mutex<HashMap<String, usize>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

const FAST_STRATEGIES: [BlackboxAcceleratedStrategy; 6] = [
    BlackboxAcceleratedStrategy {
        num_planes: 4,
        seq_q: 2,
        seq_kv: 4,
    },
    BlackboxAcceleratedStrategy {
        num_planes: 4,
        seq_q: 2,
        seq_kv: 2,
    },
    BlackboxAcceleratedStrategy {
        num_planes: 4,
        seq_q: 1,
        seq_kv: 4,
    },
    BlackboxAcceleratedStrategy {
        num_planes: 4,
        seq_q: 1,
        seq_kv: 2,
    },
    BlackboxAcceleratedStrategy {
        num_planes: 4,
        seq_q: 1,
        seq_kv: 1,
    },
    BlackboxAcceleratedStrategy {
        num_planes: 2,
        seq_q: 1,
        seq_kv: 1,
    },
];

const BASE_STRATEGIES: [BlackboxAcceleratedStrategy; 2] = [
    BlackboxAcceleratedStrategy {
        num_planes: 4,
        seq_q: 1,
        seq_kv: 1,
    },
    BlackboxAcceleratedStrategy {
        num_planes: 2,
        seq_q: 1,
        seq_kv: 1,
    },
];

#[derive(Debug)]
struct FlashOp {
    desc: CustomOpIr,
    key: String,
    long_kv: bool,
}
impl Operation<FusionCubeRuntime> for FlashOp {
    fn execute(
        &self,
        handles: &mut HandleContainer<CubeFusionHandle>,
    ) -> Result<(), ExecutionError> {
        let ([q, k, v], [out]) = self.desc.as_fixed();
        let [q, k, v] = [q, k, v].map(|ir| get_contig(handles, ir));
        let options = AttentionModuleOptions {
            scale: None,
            softcap: None,
            is_causal: false,
        };
        let use_fast = self.long_kv && q.client.properties().hardware.max_shared_memory_size >= 65536;
        let strategies: &[BlackboxAcceleratedStrategy] = if use_fast {
            &FAST_STRATEGIES
        } else {
            &BASE_STRATEGIES
        };
        let accelerated = if failures().lock().unwrap().contains(&self.key) {
            None
        } else if let Some(&idx) = chosen_tile().lock().unwrap().get(&self.key) {
            let s = strategies[idx].clone();
            if use_fast && idx < 4 {
                FAST_TILE_HITS.fetch_add(1, Ordering::Relaxed);
            }
            Some(flash_attention(
                q.clone(),
                k.clone(),
                v.clone(),
                None,
                None,
                options,
                Strategy::BlackboxAccelerated(BlueprintStrategy::Inferred(s)),
            ))
        } else {
            let mut last_err = None;
            let mut winner = None;
            for (idx, s) in strategies.iter().enumerate() {
                match flash_attention(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    None,
                    None,
                    options,
                    Strategy::BlackboxAccelerated(BlueprintStrategy::Inferred(s.clone())),
                ) {
                    Ok(res) => {
                        chosen_tile().lock().unwrap().insert(self.key.clone(), idx);
                        if use_fast && idx < 4 {
                            FAST_TILE_HITS.fetch_add(1, Ordering::Relaxed);
                        }
                        winner = Some(Ok(res));
                        break;
                    }
                    Err(e) => {
                        last_err = Some(e);
                    }
                }
            }
            Some(winner.unwrap_or_else(|| Err(last_err.unwrap())))
        };
        let result = match accelerated {
            Some(Ok(result)) => {
                ACCELERATED.fetch_add(1, Ordering::Relaxed);
                result
            }
            error => {
                if let Some(Err(e)) = error {
                    failures().lock().unwrap().insert(self.key.clone());
                    crate::progress::message(format!(
                        "Experimental flash: unit fallback for {} ({e:?})",
                        self.key
                    ));
                }
                UNIT.fetch_add(1, Ordering::Relaxed);
                flash_attention(q, k, v, None, None, options, Strategy::Unit(BlueprintStrategy::Inferred(())))
                    .map_err(|e| ExecutionError::generic(format!("Experimental flash unsupported for {}: {e:?}; rerun without --flash-attention (or with --no-experimental-flash)", self.key)))?
            }
        };
        handles.register_float_tensor::<CubeBackend>(&out.id, result);
        Ok(())
    }
}
pub fn forward(
    q: BurnTensor<4>,
    k: BurnTensor<4>,
    v: BurnTensor<4>,
    scale: f64,
    valid_m: usize,
    fast_tiles: bool,
) -> Option<BurnTensor<3>> {
    let [b, h, n, d] = q.dims();
    let m = k.dims()[2];
    if valid_m == 0 || valid_m > m || d % 16 != 0 {
        return None;
    }
    // Check before constructing GPU-only work, preserving CPU/reference fallback.
    q.clone().inner().try_into_primitive::<Gpu>().ok()?;
    let factor = scale * (d as f64).sqrt();
    // CubeK 0.3 applies 1/sqrt(D), ignoring AttentionModuleOptions.scale.
    let q = if factor == 1.0 { q } else { q * factor };
    let long_kv = fast_tiles && m >= 4096 && n >= 256;
    let align = if long_kv { 128 } else { 64 };
    let pad = n.div_ceil(align) * align;
    let q = if pad > n {
        let zero = BurnTensor::<4>::zeros(
            [b, h, pad - n, d],
            TensorCreationOptions::new(q.device()).with_dtype(q.dtype()),
        );
        BurnTensor::cat(vec![q, zero], 2)
    } else {
        q
    };
    // Never pad keys: dummy keys would corrupt the normalization denominator.
    let k = if valid_m < m {
        k.slice([0..b, 0..h, 0..valid_m, 0..d])
    } else {
        k
    };
    let v = if valid_m < m {
        v.slice([0..b, 0..h, 0..valid_m, 0..d])
    } else {
        v
    };
    let key = format!(
        "{:?}/{:?}/{:?}/{:?}/ft{}",
        q.device().identity(),
        q.dtype(),
        q.dims(),
        k.dims(),
        u8::from(long_kv)
    );
    let q = q.inner().try_into_primitive::<Gpu>().ok()?;
    let k = k.inner().try_into_primitive::<Gpu>().ok()?;
    let v = v.inner().try_into_primitive::<Gpu>().ok()?;
    let client = q.client.clone();
    let output = TensorIr::uninit(client.create_empty_handle(), q.shape.clone(), q.dtype);
    let desc = CustomOpIr::with_scalars(
        "lino_experimental_flash_v1",
        &[q.into_ir(), k.into_ir(), v.into_ir()],
        &[output],
        vec![ScalarIr::UInt(u64::from(long_kv))],
    );
    let [out] = client
        .register(
            StreamId::current(),
            OperationIr::Custom(desc.clone()),
            FlashOp { desc, key, long_kv },
        )
        .outputs();
    let out = BurnTensor::<4>::from_primitive::<Gpu>(out);
    let out = if pad > n {
        out.slice([0..b, 0..h, 0..n, 0..d])
    } else {
        out
    };
    Some(out.swap_dims(1, 2).reshape([b, n, h * d]))
}
pub fn stats() -> serde_json::Value {
    serde_json::json!({"accelerated":ACCELERATED.load(Ordering::Relaxed),"unit":UNIT.load(Ordering::Relaxed),"fast_tile_hits":FAST_TILE_HITS.load(Ordering::Relaxed)})
}
