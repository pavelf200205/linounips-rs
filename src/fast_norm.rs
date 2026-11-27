//! Subgroup LayerNorm, FP32 register statistics and FP32 affine parameters.
use burn::tensor::Tensor as BurnTensor;
use burn_backend::{DType, ExecutionError, Shape};
use burn_cubecl::{
    CubeBackend,
    fusion::{CubeFusionHandle, FusionCubeRuntime},
    ops::numeric::empty_device_contiguous_dtype,
};
use burn_fusion::{
    Fusion,
    custom::{
        CustomOpIr, HandleContainer, Operation, OperationIr, OperationOutput, ScalarIr, StreamId,
        TensorIr,
    },
};
use cubecl::prelude::*;

type Gpu = Fusion<CubeBackend>;

#[cube(launch)]
fn normalize_3d<F: Float>(
    x: &Tensor<F>,
    gamma: &Tensor<f32>,
    beta: &Tensor<f32>,
    out: &mut Tensor<F>,
    inv_c: f32,
    epsilon: f32,
    #[comptime] channels: usize,
    #[comptime] slots: usize,
    #[comptime] rows_per_group: usize,
) {
    let plane = usize::cast_from(PLANE_DIM);
    let lane = usize::cast_from(UNIT_POS_PLANE);
    let planes = usize::cast_from(CUBE_DIM) / plane;
    let group = usize::cast_from(CUBE_POS_X + CUBE_POS_Y * CUBE_COUNT_X);
    let d0 = x.shape(0);
    let d1 = x.shape(1);
    let total_rows = d0 * d1;
    let s0 = x.stride(0);
    let s1 = x.stride(1);
    let s2 = x.stride(2);
    for tile in 0..rows_per_group / planes {
        let row = group * rows_per_group + tile * planes + usize::cast_from(PLANE_POS);
        let valid = row < total_rows;
        let batch = row / d1;
        let seq = row % d1;
        let base = batch * s0 + seq * s1;
        let out_base = row * channels;
        let mut values = Array::<f32>::new(slots);
        let mut sum = f32::new(0.0_f32);
        #[unroll]
        for j in 0..slots {
            let channel = lane + j * plane;
            values[j] = 0.0_f32;
            if valid && channel < channels {
                let value = f32::cast_from(x[base + channel * s2]);
                values[j] = value;
                sum += value;
            }
        }
        let mean = plane_sum(sum) * inv_c;
        let mut variance = f32::new(0.0_f32);
        #[unroll]
        for j in 0..slots {
            let channel = lane + j * plane;
            if valid && channel < channels {
                let delta = values[j] - mean;
                variance += delta * delta;
            }
        }
        let inverse = 1.0_f32 / f32::sqrt(plane_sum(variance) * inv_c + epsilon);
        #[unroll]
        for j in 0..slots {
            let channel = lane + j * plane;
            if valid && channel < channels {
                out[out_base + channel] =
                    F::cast_from((values[j] - mean) * inverse * gamma[channel] + beta[channel]);
            }
        }
    }
}

#[cube(launch)]
fn normalize_4d<F: Float>(
    x: &Tensor<F>,
    gamma: &Tensor<f32>,
    beta: &Tensor<f32>,
    out: &mut Tensor<F>,
    inv_c: f32,
    epsilon: f32,
    #[comptime] channels: usize,
    #[comptime] slots: usize,
    #[comptime] rows_per_group: usize,
) {
    let plane = usize::cast_from(PLANE_DIM);
    let lane = usize::cast_from(UNIT_POS_PLANE);
    let planes = usize::cast_from(CUBE_DIM) / plane;
    let group = usize::cast_from(CUBE_POS_X + CUBE_POS_Y * CUBE_COUNT_X);
    let d0 = x.shape(0);
    let d1 = x.shape(1);
    let d2 = x.shape(2);
    let d12 = d1 * d2;
    let total_rows = d0 * d12;
    let s0 = x.stride(0);
    let s1 = x.stride(1);
    let s2 = x.stride(2);
    let s3 = x.stride(3);
    for tile in 0..rows_per_group / planes {
        let row = group * rows_per_group + tile * planes + usize::cast_from(PLANE_POS);
        let valid = row < total_rows;
        let i0 = row / d12;
        let rem = row % d12;
        let i1 = rem / d2;
        let i2 = rem % d2;
        let base = i0 * s0 + i1 * s1 + i2 * s2;
        let out_base = row * channels;
        let mut values = Array::<f32>::new(slots);
        let mut sum = f32::new(0.0_f32);
        #[unroll]
        for j in 0..slots {
            let channel = lane + j * plane;
            values[j] = 0.0_f32;
            if valid && channel < channels {
                let value = f32::cast_from(x[base + channel * s3]);
                values[j] = value;
                sum += value;
            }
        }
        let mean = plane_sum(sum) * inv_c;
        let mut variance = f32::new(0.0_f32);
        #[unroll]
        for j in 0..slots {
            let channel = lane + j * plane;
            if valid && channel < channels {
                let delta = values[j] - mean;
                variance += delta * delta;
            }
        }
        let inverse = 1.0_f32 / f32::sqrt(plane_sum(variance) * inv_c + epsilon);
        #[unroll]
        for j in 0..slots {
            let channel = lane + j * plane;
            if valid && channel < channels {
                out[out_base + channel] =
                    F::cast_from((values[j] - mean) * inverse * gamma[channel] + beta[channel]);
            }
        }
    }
}

#[derive(Debug)]
struct NormOp {
    desc: CustomOpIr,
    epsilon: f32,
    ndims: usize,
    reuse: bool,
}
impl Operation<FusionCubeRuntime> for NormOp {
    fn execute(
        &self,
        handles: &mut HandleContainer<CubeFusionHandle>,
    ) -> Result<(), ExecutionError> {
        let ([x, gamma, beta], [out]) = self.desc.as_fixed();
        let [x, gamma, beta] =
            [x, gamma, beta].map(|ir| handles.get_float_tensor::<CubeBackend>(ir));
        let (rows, c) = if self.ndims == 4 {
            let [d0, d1, d2, c] = x.meta.shape().dims::<4>();
            (d0 * d1 * d2, c)
        } else {
            let [b, n, c] = x.meta.shape().dims::<3>();
            (b * n, c)
        };
        let client = x.client.clone();
        let hw = &client.properties().hardware;
        let rows_per_group = 128 / hw.plane_size_min as usize;
        let slots = c.div_ceil(hw.plane_size_min as usize);
        let groups = rows.div_ceil(rows_per_group);
        let gx = groups.min(hw.max_cube_count.0 as usize).max(1);
        let gy = groups.div_ceil(gx);
        if gy > hw.max_cube_count.1 as usize {
            return Err(ExecutionError::generic("Norm dispatch exceeds GPU limits"));
        }
        let count = CubeCount::Static(gx as u32, gy as u32, 1);
        let dim = CubeDim::new_1d(128);
        let contiguous = if self.ndims == 4 {
            let [_, b, n, c] = x.meta.shape().dims::<4>();
            **x.meta.strides() == [b * n * c, n * c, c, 1]
        } else {
            let [_, n, c] = x.meta.shape().dims::<3>();
            **x.meta.strides() == [n * c, c, 1]
        };
        // Both kernels load their complete row into registers before writing.
        // Ownership is essential: residual tensors must never be overwritten.
        let result = if self.reuse && contiguous && x.can_mut() {
            x.clone()
        } else {
            empty_device_contiguous_dtype(
                client.clone(),
                x.device.clone(),
                x.meta.shape().clone(),
                x.dtype,
            )
        };
        macro_rules! launch {
            ($ty:ty) => {
                if self.ndims == 4 {
                    normalize_4d::launch::<$ty>(
                        &client,
                        count,
                        dim,
                        x.into_tensor_arg(),
                        gamma.into_tensor_arg(),
                        beta.into_tensor_arg(),
                        result.clone().into_tensor_arg(),
                        1.0f32 / c as f32,
                        self.epsilon,
                        c,
                        slots,
                        rows_per_group,
                    )
                } else {
                    normalize_3d::launch::<$ty>(
                        &client,
                        count,
                        dim,
                        x.into_tensor_arg(),
                        gamma.into_tensor_arg(),
                        beta.into_tensor_arg(),
                        result.clone().into_tensor_arg(),
                        1.0f32 / c as f32,
                        self.epsilon,
                        c,
                        slots,
                        rows_per_group,
                    )
                }
            };
        }
        match x.dtype {
            DType::F16 => launch!(half::f16),
            DType::BF16 => launch!(half::bf16),
            DType::F32 => launch!(f32),
            _ => return Err(ExecutionError::generic("Unsupported norm dtype")),
        };
        handles.register_float_tensor::<CubeBackend>(&out.id, result);
        Ok(())
    }
}

pub fn forward<const D: usize>(
    x: BurnTensor<D>,
    gamma: BurnTensor<1>,
    beta: BurnTensor<1>,
    epsilon: f64,
    reuse: bool,
) -> Option<BurnTensor<D>> {
    let shape = x.dims();
    let c = shape[D - 1];
    if c > 1536 {
        return None;
    }
    let reshaped = D != 3 && D != 4;
    let ndims = if reshaped { 3 } else { D };
    let x_prim = if reshaped {
        let rows = shape.iter().product::<usize>() / c;
        x.reshape([1, rows, c])
            .inner()
            .try_into_primitive::<Gpu>()
            .ok()?
    } else {
        x.inner().try_into_primitive::<Gpu>().ok()?
    };
    let gamma = gamma.inner().try_into_primitive::<Gpu>().ok()?;
    let beta = beta.inner().try_into_primitive::<Gpu>().ok()?;
    let client = x_prim.client.clone();
    let compute_client = client.device().client();
    let props = compute_client.properties();
    let hw = &props.hardware;
    if !props
        .features
        .plane
        .contains(cubecl::ir::features::Plane::Ops)
        || hw.plane_size_min < 2
        || hw.plane_size_max > 128
        || hw.max_units_per_cube < 128
        || c.div_ceil(hw.plane_size_min as usize) > 64
    {
        return None;
    }
    let out = TensorIr::uninit(
        client.create_empty_handle(),
        x_prim.shape.clone(),
        x_prim.dtype,
    );
    let desc = CustomOpIr::with_scalars(
        "lino_subgroup_norm_v1",
        &[x_prim.into_ir(), gamma.into_ir(), beta.into_ir()],
        &[out],
        vec![
            ScalarIr::UInt((epsilon as f32).to_bits() as u64),
            ScalarIr::UInt(reuse as u64),
        ],
    );
    let [out] = client
        .register(
            StreamId::current(),
            OperationIr::Custom(desc.clone()),
            NormOp {
                desc,
                epsilon: epsilon as f32,
                ndims,
                reuse,
            },
        )
        .outputs();
    if reshaped {
        Some(BurnTensor::<3>::from_primitive::<Gpu>(out).reshape(shape))
    } else {
        Some(BurnTensor::<D>::from_primitive::<Gpu>(out))
    }
}

/// Fused QKV split + optional Q/K LayerNorm + 2D RoPE.
/// Reads `[B, N, 3 * H * 64]` once and writes contiguous `Q, K, V` each `[B, H, N, 64]`.
/// Bit-exact with `reshape -> swap_dims -> slice -> norm -> rotary`.
#[cube(launch)]
fn qkv_split_norm_rope_kernel<F: Float>(
    qkv: &Tensor<F>,
    q_gamma: &Tensor<f32>,
    q_beta: &Tensor<f32>,
    k_gamma: &Tensor<f32>,
    k_beta: &Tensor<f32>,
    lut: &Tensor<f32>,
    pos: &Tensor<f32>,
    q_out: &mut Tensor<F>,
    k_out: &mut Tensor<F>,
    v_out: &mut Tensor<F>,
    epsilon: f32,
    #[comptime] heads: usize,
    #[comptime] slots: usize,
    #[comptime] rows_per_group: usize,
    #[comptime] apply_norm_rope: bool,
) {
    let plane = usize::cast_from(PLANE_DIM);
    let lane = usize::cast_from(UNIT_POS_PLANE);
    let planes = usize::cast_from(CUBE_DIM) / plane;
    let plane_pos = usize::cast_from(PLANE_POS);
    let group = usize::cast_from(CUBE_POS_X + CUBE_POS_Y * CUBE_COUNT_X);
    let b_dim = qkv.shape(0);
    let n_dim = qkv.shape(1);
    let total_rows = b_dim * n_dim * heads;
    let s0 = qkv.stride(0);
    let s1 = qkv.stride(1);
    let s2 = qkv.stride(2);
    let mut smem = Shared::<[f32]>::new_slice(rows_per_group * 64usize);
    let smem_base = plane_pos * 64usize;
    let inv_64 = f32::new(1.0_f32 / 64.0_f32);
    for tile in 0..rows_per_group / planes {
        let row = group * rows_per_group + tile * planes + plane_pos;
        let valid = row < total_rows;
        let head = row % heads;
        let rem = row / heads;
        let tok = rem % n_dim;
        let batch = rem / n_dim;
        let in_base = batch * s0 + tok * s1;
        let out_base = ((batch * heads + head) * n_dim + tok) * 64usize;
        let q_off = head * 64usize;
        let k_off = (heads + head) * 64usize;
        let v_off = (2usize * heads + head) * 64usize;

        if apply_norm_rope {
            let mut pos_y = 0usize;
            let mut pos_x = 0usize;
            if valid {
                let p_base = (batch * n_dim + tok) * 2usize;
                pos_y = usize::cast_from(pos[p_base]);
                pos_x = usize::cast_from(pos[p_base + 1usize]);
            }

            // --- Q: LayerNorm + 2D RoPE ---
            let mut vals = Array::<f32>::new(slots);
            let mut sum = f32::new(0.0_f32);
            #[unroll]
            for j in 0..slots {
                let ch = lane + j * plane;
                vals[j] = 0.0_f32;
                if valid && ch < 64usize {
                    let v = f32::cast_from(qkv[in_base + (q_off + ch) * s2]);
                    vals[j] = v;
                    sum += v;
                }
            }
            let mean = plane_sum(sum) * inv_64;
            let mut var = f32::new(0.0_f32);
            #[unroll]
            for j in 0..slots {
                let ch = lane + j * plane;
                if valid && ch < 64usize {
                    let d = vals[j] - mean;
                    var += d * d;
                }
            }
            let inv = 1.0_f32 / f32::sqrt(plane_sum(var) * inv_64 + epsilon);
            #[unroll]
            for j in 0..slots {
                let ch = lane + j * plane;
                if valid && ch < 64usize {
                    let normed = F::cast_from((vals[j] - mean) * inv * q_gamma[ch] + q_beta[ch]);
                    smem[smem_base + ch] = f32::cast_from(normed);
                }
            }
            sync_cube();
            #[unroll]
            for j in 0..slots {
                let ch = lane + j * plane;
                if valid && ch < 64usize {
                    let axis = ch / 32usize;
                    let local = ch % 32usize;
                    let mut coord = pos_y;
                    if axis != 0usize {
                        coord = pos_x;
                    }
                    let lut_i = (coord * 32usize + local) * 2usize;
                    let mut paired = ch - 16usize;
                    let mut sign = f32::new(1.0_f32);
                    if local < 16usize {
                        paired = ch + 16usize;
                        sign = -1.0_f32;
                    }
                    let val = smem[smem_base + ch];
                    let rotated = smem[smem_base + paired] * sign;
                    q_out[out_base + ch] =
                        F::cast_from(val * lut[lut_i]) + F::cast_from(rotated * lut[lut_i + 1usize]);
                }
            }
            sync_cube();

            // --- K: LayerNorm + 2D RoPE ---
            let mut sum_k = f32::new(0.0_f32);
            #[unroll]
            for j in 0..slots {
                let ch = lane + j * plane;
                vals[j] = 0.0_f32;
                if valid && ch < 64usize {
                    let v = f32::cast_from(qkv[in_base + (k_off + ch) * s2]);
                    vals[j] = v;
                    sum_k += v;
                }
            }
            let mean_k = plane_sum(sum_k) * inv_64;
            let mut var_k = f32::new(0.0_f32);
            #[unroll]
            for j in 0..slots {
                let ch = lane + j * plane;
                if valid && ch < 64usize {
                    let d = vals[j] - mean_k;
                    var_k += d * d;
                }
            }
            let inv_k = 1.0_f32 / f32::sqrt(plane_sum(var_k) * inv_64 + epsilon);
            #[unroll]
            for j in 0..slots {
                let ch = lane + j * plane;
                if valid && ch < 64usize {
                    let normed = F::cast_from((vals[j] - mean_k) * inv_k * k_gamma[ch] + k_beta[ch]);
                    smem[smem_base + ch] = f32::cast_from(normed);
                }
            }
            sync_cube();
            #[unroll]
            for j in 0..slots {
                let ch = lane + j * plane;
                if valid && ch < 64usize {
                    let axis = ch / 32usize;
                    let local = ch % 32usize;
                    let mut coord = pos_y;
                    if axis != 0usize {
                        coord = pos_x;
                    }
                    let lut_i = (coord * 32usize + local) * 2usize;
                    let mut paired = ch - 16usize;
                    let mut sign = f32::new(1.0_f32);
                    if local < 16usize {
                        paired = ch + 16usize;
                        sign = -1.0_f32;
                    }
                    let val = smem[smem_base + ch];
                    let rotated = smem[smem_base + paired] * sign;
                    k_out[out_base + ch] =
                        F::cast_from(val * lut[lut_i]) + F::cast_from(rotated * lut[lut_i + 1usize]);
                }
            }
            sync_cube();

            // --- V: contiguous copy ---
            #[unroll]
            for j in 0..slots {
                let ch = lane + j * plane;
                if valid && ch < 64usize {
                    v_out[out_base + ch] = qkv[in_base + (v_off + ch) * s2];
                }
            }
        } else {
            #[unroll]
            for j in 0..slots {
                let ch = lane + j * plane;
                if valid && ch < 64usize {
                    q_out[out_base + ch] = qkv[in_base + (q_off + ch) * s2];
                    k_out[out_base + ch] = qkv[in_base + (k_off + ch) * s2];
                    v_out[out_base + ch] = qkv[in_base + (v_off + ch) * s2];
                }
            }
        }
    }
}

#[derive(Debug)]
struct QkvNormRopeOp {
    desc: CustomOpIr,
    epsilon: f32,
    heads: usize,
    apply_norm_rope: bool,
}
impl Operation<FusionCubeRuntime> for QkvNormRopeOp {
    fn execute(
        &self,
        handles: &mut HandleContainer<CubeFusionHandle>,
    ) -> Result<(), ExecutionError> {
        let qkv = handles.get_float_tensor::<CubeBackend>(&self.desc.inputs[0]);
        let [b, n, _] = qkv.meta.shape().dims::<3>();
        let client = qkv.client.clone();
        let (q_gamma, q_beta, k_gamma, k_beta, lut, pos) = if self.apply_norm_rope {
            (
                handles.get_float_tensor::<CubeBackend>(&self.desc.inputs[1]),
                handles.get_float_tensor::<CubeBackend>(&self.desc.inputs[2]),
                handles.get_float_tensor::<CubeBackend>(&self.desc.inputs[3]),
                handles.get_float_tensor::<CubeBackend>(&self.desc.inputs[4]),
                handles.get_float_tensor::<CubeBackend>(&self.desc.inputs[5]),
                handles.get_float_tensor::<CubeBackend>(&self.desc.inputs[6]),
            )
        } else {
            let dummy = empty_device_contiguous_dtype(
                client.clone(),
                qkv.device.clone(),
                Shape::new([1]),
                DType::F32,
            );
            (
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy,
            )
        };
        let hw = &client.properties().hardware;
        let rows_per_group = 128 / hw.plane_size_min as usize;
        let slots = 64usize.div_ceil(hw.plane_size_min as usize);
        let rows = b * n * self.heads;
        let groups = rows.div_ceil(rows_per_group);
        let gx = groups.min(hw.max_cube_count.0 as usize).max(1);
        let gy = groups.div_ceil(gx);
        if gy > hw.max_cube_count.1 as usize {
            return Err(ExecutionError::generic(
                "QKV split+norm+rope dispatch exceeds GPU limits",
            ));
        }
        let count = CubeCount::Static(gx as u32, gy as u32, 1);
        let dim = CubeDim::new_1d(128);
        let out_shape = Shape::new([b, self.heads, n, 64]);
        let q_out = empty_device_contiguous_dtype(
            client.clone(),
            qkv.device.clone(),
            out_shape.clone(),
            qkv.dtype,
        );
        let k_out = empty_device_contiguous_dtype(
            client.clone(),
            qkv.device.clone(),
            out_shape.clone(),
            qkv.dtype,
        );
        let v_out =
            empty_device_contiguous_dtype(client.clone(), qkv.device.clone(), out_shape, qkv.dtype);
        macro_rules! launch {
            ($ty:ty) => {
                qkv_split_norm_rope_kernel::launch::<$ty>(
                    &client,
                    count,
                    dim,
                    qkv.into_tensor_arg(),
                    q_gamma.into_tensor_arg(),
                    q_beta.into_tensor_arg(),
                    k_gamma.into_tensor_arg(),
                    k_beta.into_tensor_arg(),
                    lut.into_tensor_arg(),
                    pos.into_tensor_arg(),
                    q_out.clone().into_tensor_arg(),
                    k_out.clone().into_tensor_arg(),
                    v_out.clone().into_tensor_arg(),
                    self.epsilon,
                    self.heads,
                    slots,
                    rows_per_group,
                    self.apply_norm_rope,
                )
            };
        }
        match qkv.dtype {
            DType::F16 => launch!(half::f16),
            DType::BF16 => launch!(half::bf16),
            DType::F32 => launch!(f32),
            _ => return Err(ExecutionError::generic("Unsupported QKV norm+rope dtype")),
        };
        handles.register_float_tensor::<CubeBackend>(&self.desc.outputs[0].id, q_out);
        handles.register_float_tensor::<CubeBackend>(&self.desc.outputs[1].id, k_out);
        handles.register_float_tensor::<CubeBackend>(&self.desc.outputs[2].id, v_out);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub fn qkv_split_norm_rope(
    qkv: BurnTensor<3>,
    heads: usize,
    norm_rope: Option<(
        BurnTensor<1>,
        BurnTensor<1>,
        BurnTensor<1>,
        BurnTensor<1>,
        BurnTensor<1>,
        BurnTensor<1>,
        f64,
    )>,
) -> Option<(BurnTensor<4>, BurnTensor<4>, BurnTensor<4>)> {
    let [b, n, c] = qkv.dims();
    if c != 3 * heads * 64 {
        return None;
    }
    let qkv_prim = qkv.inner().try_into_primitive::<Gpu>().ok()?;
    let client = qkv_prim.client.clone();
    let compute_client = client.device().client();
    let props = compute_client.properties();
    let hw = &props.hardware;
    if !props
        .features
        .plane
        .contains(cubecl::ir::features::Plane::Ops)
        || hw.plane_size_min < 2
        || hw.plane_size_max > 128
        || hw.max_units_per_cube < 128
        || 64usize.div_ceil(hw.plane_size_min as usize) > 32
    {
        return None;
    }
    let dtype = qkv_prim.dtype;
    let mut inputs = vec![qkv_prim.into_ir()];
    let (apply_norm_rope, eps_f32) = if let Some((qg, qb, kg, kb, lut, pos, eps)) = norm_rope {
        inputs.push(qg.inner().try_into_primitive::<Gpu>().ok()?.into_ir());
        inputs.push(qb.inner().try_into_primitive::<Gpu>().ok()?.into_ir());
        inputs.push(kg.inner().try_into_primitive::<Gpu>().ok()?.into_ir());
        inputs.push(kb.inner().try_into_primitive::<Gpu>().ok()?.into_ir());
        inputs.push(lut.inner().try_into_primitive::<Gpu>().ok()?.into_ir());
        inputs.push(pos.inner().try_into_primitive::<Gpu>().ok()?.into_ir());
        (true, eps as f32)
    } else {
        (false, 1e-5_f32)
    };
    let out_shape = Shape::new([b, heads, n, 64]);
    let q_ir = TensorIr::uninit(client.create_empty_handle(), out_shape.clone(), dtype);
    let k_ir = TensorIr::uninit(client.create_empty_handle(), out_shape.clone(), dtype);
    let v_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, dtype);
    let desc = CustomOpIr::with_scalars(
        "lino_qkv_split_norm_rope_v1",
        &inputs,
        &[q_ir, k_ir, v_ir],
        vec![
            ScalarIr::UInt(heads as u64),
            ScalarIr::UInt(apply_norm_rope as u64),
            ScalarIr::UInt(eps_f32.to_bits() as u64),
        ],
    );
    let [q_out, k_out, v_out] = client
        .register(
            StreamId::current(),
            OperationIr::Custom(desc.clone()),
            QkvNormRopeOp {
                desc,
                epsilon: eps_f32,
                heads,
                apply_norm_rope,
            },
        )
        .outputs();
    Some((
        BurnTensor::<4>::from_primitive::<Gpu>(q_out),
        BurnTensor::<4>::from_primitive::<Gpu>(k_out),
        BurnTensor::<4>::from_primitive::<Gpu>(v_out),
    ))
}

/// Fused stage `slice(7..1031) + cat(4x384 -> 1536) + LayerNorm(1536) + NCHW [B, 384, 64, 64]` scatter.
/// Bit-exact with `cat -> norm -> reshape([b, 32, 32, 384, 2, 2]).permute([0, 3, 1, 4, 2, 5]).reshape([b, 384, 64, 64])`.
#[cube(launch)]
fn stage_cat_norm_nchw_kernel<F: Float>(
    t0: &Tensor<F>,
    t1: &Tensor<F>,
    t2: &Tensor<F>,
    t3: &Tensor<F>,
    gamma: &Tensor<f32>,
    beta: &Tensor<f32>,
    out: &mut Tensor<F>,
    start_stream: usize,
    count_streams: usize,
    epsilon: f32,
    #[comptime] slots: usize,
    #[comptime] rows_per_group: usize,
) {
    let plane = usize::cast_from(PLANE_DIM);
    let lane = usize::cast_from(UNIT_POS_PLANE);
    let planes = usize::cast_from(CUBE_DIM) / plane;
    let group = usize::cast_from(CUBE_POS_X + CUBE_POS_Y * CUBE_COUNT_X);
    let total_rows = count_streams * 1024usize;
    let inv_c = f32::new(1.0_f32 / 1536.0_f32);
    let t0_s0 = t0.stride(0);
    let t0_s1 = t0.stride(1);
    let t0_s2 = t0.stride(2);
    let t1_s0 = t1.stride(0);
    let t1_s1 = t1.stride(1);
    let t1_s2 = t1.stride(2);
    let t2_s0 = t2.stride(0);
    let t2_s1 = t2.stride(1);
    let t2_s2 = t2.stride(2);
    let t3_s0 = t3.stride(0);
    let t3_s1 = t3.stride(1);
    let t3_s2 = t3.stride(2);
    for tile in 0..rows_per_group / planes {
        let row = group * rows_per_group + tile * planes + usize::cast_from(PLANE_POS);
        let valid = row < total_rows;
        let local_f = row / 1024usize;
        let patch = row % 1024usize;
        let f = start_stream + local_f;
        let tok = patch + 7usize;
        let b0 = f * t0_s0 + tok * t0_s1;
        let b1 = f * t1_s0 + tok * t1_s1;
        let b2 = f * t2_s0 + tok * t2_s1;
        let b3 = f * t3_s0 + tok * t3_s1;
        let mut values = Array::<f32>::new(slots);
        let mut sum = f32::new(0.0_f32);
        #[unroll]
        for j in 0..slots {
            let ch = lane + j * plane;
            values[j] = 0.0_f32;
            if valid && ch < 1536usize {
                let value = if ch < 384usize {
                    f32::cast_from(t0[b0 + ch * t0_s2])
                } else if ch < 768usize {
                    f32::cast_from(t1[b1 + (ch - 384usize) * t1_s2])
                } else if ch < 1152usize {
                    f32::cast_from(t2[b2 + (ch - 768usize) * t2_s2])
                } else {
                    f32::cast_from(t3[b3 + (ch - 1152usize) * t3_s2])
                };
                values[j] = value;
                sum += value;
            }
        }
        let mean = plane_sum(sum) * inv_c;
        let mut variance = f32::new(0.0_f32);
        #[unroll]
        for j in 0..slots {
            let ch = lane + j * plane;
            if valid && ch < 1536usize {
                let delta = values[j] - mean;
                variance += delta * delta;
            }
        }
        let inverse = 1.0_f32 / f32::sqrt(plane_sum(variance) * inv_c + epsilon);
        let py = patch / 32usize;
        let px = patch % 32usize;
        let f_out = local_f * 384usize;
        #[unroll]
        for j in 0..slots {
            let ch = lane + j * plane;
            if valid && ch < 1536usize {
                let normed = F::cast_from((values[j] - mean) * inverse * gamma[ch] + beta[ch]);
                let oc = ch / 4usize;
                let dy = (ch / 2usize) % 2usize;
                let dx = ch % 2usize;
                let oy = py * 2usize + dy;
                let ox = px * 2usize + dx;
                out[((f_out + oc) * 64usize + oy) * 64usize + ox] = normed;
            }
        }
    }
}

#[derive(Debug)]
struct StageCatNormNchwOp {
    desc: CustomOpIr,
    start_stream: usize,
    count_streams: usize,
    epsilon: f32,
}
impl Operation<FusionCubeRuntime> for StageCatNormNchwOp {
    fn execute(
        &self,
        handles: &mut HandleContainer<CubeFusionHandle>,
    ) -> Result<(), ExecutionError> {
        let ([t0, t1, t2, t3, gamma, beta], [out]) = self.desc.as_fixed();
        let [t0, t1, t2, t3, gamma, beta] =
            [t0, t1, t2, t3, gamma, beta].map(|ir| handles.get_float_tensor::<CubeBackend>(ir));
        let client = t0.client.clone();
        let hw = &client.properties().hardware;
        let rows_per_group = 128 / hw.plane_size_min as usize;
        let slots = 1536usize.div_ceil(hw.plane_size_min as usize);
        let rows = self.count_streams * 1024;
        let groups = rows.div_ceil(rows_per_group);
        let gx = groups.min(hw.max_cube_count.0 as usize).max(1);
        let gy = groups.div_ceil(gx);
        if gy > hw.max_cube_count.1 as usize {
            return Err(ExecutionError::generic(
                "Stage cat+norm+nchw dispatch exceeds GPU limits",
            ));
        }
        let count = CubeCount::Static(gx as u32, gy as u32, 1);
        let dim = CubeDim::new_1d(128);
        let result = empty_device_contiguous_dtype(
            client.clone(),
            t0.device.clone(),
            Shape::new([self.count_streams, 384, 64, 64]),
            t0.dtype,
        );
        macro_rules! launch {
            ($ty:ty) => {
                stage_cat_norm_nchw_kernel::launch::<$ty>(
                    &client,
                    count,
                    dim,
                    t0.into_tensor_arg(),
                    t1.into_tensor_arg(),
                    t2.into_tensor_arg(),
                    t3.into_tensor_arg(),
                    gamma.into_tensor_arg(),
                    beta.into_tensor_arg(),
                    result.clone().into_tensor_arg(),
                    self.start_stream,
                    self.count_streams,
                    self.epsilon,
                    slots,
                    rows_per_group,
                )
            };
        }
        match t0.dtype {
            DType::F16 => launch!(half::f16),
            DType::BF16 => launch!(half::bf16),
            DType::F32 => launch!(f32),
            _ => return Err(ExecutionError::generic("Unsupported stage norm dtype")),
        };
        handles.register_float_tensor::<CubeBackend>(&out.id, result);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub fn stage_cat_norm_nchw(
    t0: BurnTensor<3>,
    t1: BurnTensor<3>,
    t2: BurnTensor<3>,
    t3: BurnTensor<3>,
    gamma: BurnTensor<1>,
    beta: BurnTensor<1>,
    start_stream: usize,
    count_streams: usize,
    epsilon: f64,
) -> Option<BurnTensor<4>> {
    let [n, seq, c] = t0.dims();
    if seq < 1031 || c != 384 || start_stream + count_streams > n || count_streams == 0 {
        return None;
    }
    let t0_prim = t0.inner().try_into_primitive::<Gpu>().ok()?;
    let t1_prim = t1.inner().try_into_primitive::<Gpu>().ok()?;
    let t2_prim = t2.inner().try_into_primitive::<Gpu>().ok()?;
    let t3_prim = t3.inner().try_into_primitive::<Gpu>().ok()?;
    let gamma_prim = gamma.inner().try_into_primitive::<Gpu>().ok()?;
    let beta_prim = beta.inner().try_into_primitive::<Gpu>().ok()?;
    let client = t0_prim.client.clone();
    let compute_client = client.device().client();
    let props = compute_client.properties();
    let hw = &props.hardware;
    if !props
        .features
        .plane
        .contains(cubecl::ir::features::Plane::Ops)
        || hw.plane_size_min < 2
        || hw.plane_size_max > 128
        || hw.max_units_per_cube < 128
        || 1536usize.div_ceil(hw.plane_size_min as usize) > 64
    {
        return None;
    }
    let out = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::new([count_streams, 384, 64, 64]),
        t0_prim.dtype,
    );
    let desc = CustomOpIr::with_scalars(
        "lino_stage_cat_norm_nchw_v1",
        &[
            t0_prim.into_ir(),
            t1_prim.into_ir(),
            t2_prim.into_ir(),
            t3_prim.into_ir(),
            gamma_prim.into_ir(),
            beta_prim.into_ir(),
        ],
        &[out],
        vec![
            ScalarIr::UInt(start_stream as u64),
            ScalarIr::UInt(count_streams as u64),
            ScalarIr::UInt((epsilon as f32).to_bits() as u64),
        ],
    );
    let [out] = client
        .register(
            StreamId::current(),
            OperationIr::Custom(desc.clone()),
            StageCatNormNchwOp {
                desc,
                start_stream,
                count_streams,
                epsilon: epsilon as f32,
            },
        )
        .outputs();
    Some(BurnTensor::<4>::from_primitive::<Gpu>(out))
}
