use crate::host::upload;
use anyhow::{Context, Result, ensure};
use burn::tensor::{
    Device, FloatDType, Int, Tensor, TensorCreationOptions, TensorData, activation, module,
    ops::{ConvOptions, ConvTransposeOptions},
};
use safetensors::{Dtype, SafeTensors};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, HashMap},
    path::Path,
};

pub struct Ops {
    pub gemm_convolutions: bool,
    pub fused_resize_conv: bool,
    pub flash_attention: bool,
    pub wide_wavelet_fusion: bool,
    pub conv_workspace_mib: usize,
    pub conv_queue_depth: usize,
    pub attention_query_chunk: usize,
    pub mlp_chunk_tokens: usize,
    pub pool_cache_mib: usize,
    pub direct_convolutions: bool,
    pub fused_conv_activation: bool,
    pub conv_layer_window: usize,
    pub winograd_convolutions: bool,
    pub native_linears: bool,
    pub packed_attention: bool,
    pub packed_pbr_heads: bool,
    pub fused_pbr_projection: bool,
    pub fast_flash_tiles: bool,
    pub device_resident: bool,
    pub fusion_batch: usize,
    pub decoder_group_batch: usize,
    /// Global attention background compaction mode: 0 = off (exact), 1 = asymmetric (compact Q/MLP, exact KV), 2 = symmetric (compact QKV/MLP).
    pub global_bg_mode: u8,
    pub global_bg_halo: usize,
    winograd_weights: RefCell<HashMap<String, Tensor<3>>>,
    winograd_weight_bytes: Cell<usize>,
    sparse_tiles: RefCell<HashMap<usize, Tensor<1>>>,
    sparse_output_pixels: RefCell<Option<Tensor<1>>>,
    direct_pending_layers: Cell<usize>,
    direct_pending_bytes: Cell<usize>,
    routes: RefCell<BTreeMap<&'static str, u64>>,
    pub device: Device,
    pub dtype: FloatDType,
    pub score_mib: usize,
    pub reference_kernels: bool,
    pub inflight_mib: usize,
    pub memory_optimizations: bool,
    pub profile_sync: bool,
    readback_bytes: Cell<u64>,
    readback_calls: Cell<u64>,
    pool_peak: Cell<(u64, u64)>,
    pending_bytes: Cell<usize>,
    pending_ops: Cell<usize>,
    constants: RefCell<HashMap<String, Tensor<1>>>,
    constant_bytes: Cell<usize>,
    timings: RefCell<BTreeMap<String, (u64, f64)>>,
    weights: HashMap<String, (Vec<usize>, Tensor<1>)>,
}

impl Ops {
    pub fn load(
        path: &Path,
        device: Device,
        dtype: FloatDType,
        score_mib: usize,
        pbr: bool,
        pack_pbr: bool,
    ) -> Result<Self> {
        ensure!(
            device.supports_dtype(dtype),
            "Device does not support {dtype:?}"
        );
        let bytes = std::fs::read(path)?;
        let archive = SafeTensors::deserialize(&bytes)?;
        let material_checkpoint = archive
            .tensor("regressor.prediction_base.out_layer.weight")
            .is_ok();
        ensure!(
            material_checkpoint == pbr,
            "Checkpoint mode mismatch: select --mode {} for this checkpoint",
            if material_checkpoint {
                "pbr"
            } else {
                "standard"
            }
        );
        let expected = crate::schema::expected(pbr);
        let mut raw_linear: HashMap<String, (usize, usize, Vec<f32>)> = HashMap::new();
        let mut weights = HashMap::with_capacity(expected.len() + 24);
        for (name, mut shape) in expected {
            let t = archive.tensor(&name).with_context(|| {
                format!("Missing required tensor {name}; wrong checkpoint mode or architecture")
            })?;
            ensure!(
                t.shape() == shape,
                "{name}: expected {shape:?}, got {:?}",
                t.shape()
            );
            let mut v: Vec<f32> = match t.dtype() {
                Dtype::F32 => t
                    .data()
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect(),
                Dtype::F16 => t
                    .data()
                    .chunks_exact(2)
                    .map(|b| {
                        half::f16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32()
                    })
                    .collect(),
                Dtype::BF16 => t
                    .data()
                    .chunks_exact(2)
                    .map(|b| {
                        half::bf16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32()
                    })
                    .collect(),
                _ => anyhow::bail!("Unsupported dtype for {name}"),
            };
            ensure!(v.iter().all(|v| v.is_finite()), "Nonfinite tensor {name}");
            // Pre-pack 2x2 stride-2 ConvTranspose2d weights [c_in, c_out, 2, 2] into [c_out * 4, c_in]
            // so deconv executes as a fast NCHW GEMM + 2x2 PixelShuffle.
            if shape.len() == 4
                && (name == "image_encoder.fusion.resize_layers.0.0.weight"
                    || name == "image_encoder.fusion.resize_layers.0.2.weight"
                    || name == "image_encoder.fusion.resize_layers.1.0.weight")
            {
                let (c_in, c_out) = (shape[0], shape[1]);
                let mut gemm_w = vec![0.0f32; c_out * 4 * c_in];
                for ic in 0..c_in {
                    for oc in 0..c_out {
                        for ky in 0..2 {
                            for kx in 0..2 {
                                let src_idx = ((ic * c_out + oc) * 2 + ky) * 2 + kx;
                                let dst_row = (oc * 2 + ky) * 2 + kx;
                                gemm_w[dst_row * c_in + ic] = v[src_idx];
                            }
                        }
                    }
                }
                let n_gemm = gemm_w.len();
                let gemm_t = upload(gemm_w, [n_gemm], &device, dtype);
                let prefix = name.strip_suffix(".weight").unwrap();
                weights.insert(
                    format!("{prefix}.deconv_gemm"),
                    (vec![1, c_out * 4, c_in], gemm_t),
                );
            }
            // Store linear weights in GEMM layout once, without a duplicate GPU copy.
            if shape.len() == 2 {
                let (o, i) = (shape[0], shape[1]);
                let mut transposed = vec![0.; v.len()];
                for row in 0..o {
                    let row_off = row * i;
                    for col in 0..i {
                        transposed[col * o + row] = v[row_off + col];
                    }
                }
                if name.ends_with(".fc_k.weight")
                    || name.ends_with(".fc_v.weight")
                    || name.ends_with(".fc_q.weight")
                {
                    raw_linear.insert(name, (i, o, transposed));
                    continue;
                }
                v = transposed;
                shape = vec![i, o];
            }
            let n = v.len();
            let mut tensor = upload(v, [n], &device, dtype);
            // Match only LayerNorm parameters (.norm, _norm., .ln0., .ln1.), never `prediction_normal`!
            if shape.len() == 1
                && (name.contains(".norm")
                    || name.contains("_norm.")
                    || name.contains(".ln0.")
                    || name.contains(".ln1."))
            {
                tensor = tensor.cast(FloatDType::F32);
            }
            weights.insert(name, (shape, tensor));
        }

        // Pack paired MAB (fc_q, fc_k, fc_v) weights:
        // - For self-attention MABs without ln0/bias, fuse [fc_q | fc_k | fc_v] into [i, 3 * o]
        //   for a single QKV GEMM.
        // - Otherwise fuse [fc_k | fc_v] into [i, 2 * o] and keep fc_q separate.
        let k_keys: Vec<String> = raw_linear
            .keys()
            .filter(|k| k.ends_with(".fc_k.weight"))
            .cloned()
            .collect();
        for k_name in k_keys {
            let prefix = k_name.strip_suffix(".fc_k.weight").unwrap();
            let v_name = format!("{prefix}.fc_v.weight");
            let q_name = format!("{prefix}.fc_q.weight");
            let (i, o, vk) = raw_linear.remove(&k_name).unwrap();
            let (iv, ov, vv) = raw_linear.remove(&v_name).unwrap();
            debug_assert_eq!((i, o), (iv, ov));
            let can_fuse_qkv = prefix != "glc_aggregation.aggregation.dec.0.mab"
                && !weights.contains_key(&format!("{prefix}.ln0.weight"))
                && !weights.contains_key(&format!("{prefix}.fc_q.bias"))
                && !weights.contains_key(&format!("{prefix}.fc_k.bias"))
                && !weights.contains_key(&format!("{prefix}.fc_v.bias"))
                && raw_linear
                    .get(&q_name)
                    .is_some_and(|&(iq, oq, _)| iq == i && oq == o);
            if can_fuse_qkv {
                let (_, _, vq) = raw_linear.remove(&q_name).unwrap();
                let mut fused = Vec::with_capacity(i * 3 * o);
                for row in 0..i {
                    fused.extend_from_slice(&vq[row * o..(row + 1) * o]);
                    fused.extend_from_slice(&vk[row * o..(row + 1) * o]);
                    fused.extend_from_slice(&vv[row * o..(row + 1) * o]);
                }
                let n = fused.len();
                let tensor = upload(fused, [n], &device, dtype);
                weights.insert(format!("{prefix}.fc_qkv.weight"), (vec![i, 3 * o], tensor));
            } else {
                let mut fused = Vec::with_capacity(i * 2 * o);
                for row in 0..i {
                    fused.extend_from_slice(&vk[row * o..(row + 1) * o]);
                    fused.extend_from_slice(&vv[row * o..(row + 1) * o]);
                }
                let n = fused.len();
                let tensor = upload(fused, [n], &device, dtype);
                weights.insert(format!("{prefix}.fc_kv.weight"), (vec![i, 2 * o], tensor));
            }
        }
        // Upload any remaining fc_q weights (e.g. dec.0.mab or MABs with ln0).
        for (name, (i, o, vq)) in raw_linear {
            let n = vq.len();
            let tensor = upload(vq, [n], &device, dtype);
            weights.insert(name, (vec![i, o], tensor));
        }

        // Precompute static DINO prefix tokens ([cls + pos[0], reg]) and patch pos_embed
        // to eliminate redundant slicing and concatenation on every encoder batch.
        let d_prefix = "image_encoder.backbone.aggregator.patch_embed";
        if let (Some((_, cls_t)), Some((_, pos_t)), Some((_, reg_t))) = (
            weights.remove(&format!("{d_prefix}.cls_token")),
            weights.remove(&format!("{d_prefix}.pos_embed")),
            weights.remove(&format!("{d_prefix}.register_tokens")),
        ) {
            let cls = cls_t.reshape([1, 1, 384]);
            let pos = pos_t.reshape([1, 1025, 384]);
            let reg = reg_t.reshape([1, 4, 384]);
            let cls_pos = cls + pos.clone().slice([0..1, 0..1, 0..384]);
            let prefix_tokens = Tensor::cat(vec![cls_pos, reg], 1).reshape([5 * 384]);
            let patch_pos = pos.slice([0..1, 1..1025, 0..384]).reshape([1024 * 384]);
            weights.insert(
                format!("{d_prefix}.prefix_tokens"),
                (vec![1, 5, 384], prefix_tokens),
            );
            weights.insert(
                format!("{d_prefix}.patch_pos"),
                (vec![1, 1024, 384], patch_pos),
            );
        }

        // Pre-project the constant decoder aggregation seed `S` by `dec.0.mab.fc_q` once at load
        // time instead of projecting `[2048, 1, 384]` on every pixel group.
        let seed_key = "glc_aggregation.aggregation.dec.0.S";
        let fc_q_key = "glc_aggregation.aggregation.dec.0.mab.fc_q.weight";
        if let (Some((_, s_t)), Some((_, w_t))) =
            (weights.get(seed_key).cloned(), weights.remove(fc_q_key))
        {
            let q_seed =
                module::linear(s_t.reshape([1, 384]), w_t.reshape([384, 384]), None).reshape([384]);
            weights.insert(
                "glc_aggregation.aggregation.dec.0.S_q".into(),
                (vec![1, 1, 384], q_seed),
            );
        }

        if pbr && pack_pbr {
            let heads = ["normal", "base", "rough", "metal"];
            let hidden_w: Vec<Tensor<2>> = heads
                .iter()
                .map(|h| {
                    weights[&format!("regressor.prediction_{h}.regression.0.weight")]
                        .1
                        .clone()
                        .reshape([384, 192])
                })
                .collect();
            let hidden_b: Vec<Tensor<1>> = heads
                .iter()
                .map(|h| {
                    weights[&format!("regressor.prediction_{h}.regression.0.bias")]
                        .1
                        .clone()
                })
                .collect();
            let final_w: Vec<Tensor<2>> = heads
                .iter()
                .map(|h| {
                    let (shape, t) =
                        &weights[&format!("regressor.prediction_{h}.out_layer.weight")];
                    t.clone().reshape([shape[0], shape[1]])
                })
                .collect();
            let final_b: Vec<Tensor<1>> = heads
                .iter()
                .map(|h| {
                    weights[&format!("regressor.prediction_{h}.out_layer.bias")]
                        .1
                        .clone()
                })
                .collect();
            weights.insert(
                "regressor.prediction_packed.weight".into(),
                (
                    vec![384, 768],
                    Tensor::cat(hidden_w, 1).reshape([384 * 768]),
                ),
            );
            weights.insert(
                "regressor.prediction_packed.bias".into(),
                (vec![768], Tensor::cat(hidden_b, 0)),
            );
            weights.insert(
                "regressor.prediction_packed.output_weight".into(),
                (vec![192, 8], Tensor::cat(final_w, 1).reshape([192 * 8])),
            );
            weights.insert(
                "regressor.prediction_packed.output_bias".into(),
                (vec![8], Tensor::cat(final_b, 0)),
            );
        }

        Ok(Self {
            gemm_convolutions: true,
            fused_resize_conv: true,
            flash_attention: true,
            direct_convolutions: true,
            fused_conv_activation: true,
            conv_layer_window: 2,
            winograd_convolutions: true,
            native_linears: true,
            packed_attention: true,
            packed_pbr_heads: pack_pbr,
            fused_pbr_projection: true,
            fast_flash_tiles: true,
            device_resident: true,
            fusion_batch: 9,
            decoder_group_batch: 8,
            global_bg_mode: 1,
            global_bg_halo: 1,
            winograd_weights: RefCell::new(HashMap::new()),
            winograd_weight_bytes: Cell::new(0),
            sparse_tiles: RefCell::new(HashMap::new()),
            sparse_output_pixels: RefCell::new(None),
            direct_pending_layers: Cell::new(0),
            direct_pending_bytes: Cell::new(0),
            wide_wavelet_fusion: false,
            conv_workspace_mib: 16,
            conv_queue_depth: 2,
            attention_query_chunk: 512,
            mlp_chunk_tokens: 0,
            pool_cache_mib: 256,
            routes: RefCell::new(BTreeMap::new()),
            device,
            dtype,
            score_mib,
            weights,
            reference_kernels: false,
            inflight_mib: 64,
            memory_optimizations: true,
            profile_sync: false,
            readback_bytes: Cell::new(0),
            readback_calls: Cell::new(0),
            pool_peak: Cell::new((0, 0)),
            pending_bytes: Cell::new(0),
            pending_ops: Cell::new(0),
            constants: RefCell::new(HashMap::new()),
            constant_bytes: Cell::new(0),
            timings: RefCell::new(BTreeMap::new()),
        })
    }

    pub fn options(&self) -> TensorCreationOptions {
        TensorCreationOptions::new(self.device.clone()).with_dtype(self.dtype.into())
    }

    pub fn w<const D: usize>(&self, key: &str) -> Tensor<D> {
        let (s, t) = &self.weights[key];
        let shape: [usize; D] = s.as_slice().try_into().expect("validated weight rank");
        t.clone().reshape(shape)
    }

    pub fn has(&self, key: &str) -> bool {
        self.weights.contains_key(key)
    }

    pub fn set_sparse_tiles(
        &self,
        tiles: HashMap<usize, Tensor<1>>,
        output_pixels: Option<Tensor<1>>,
    ) {
        *self.sparse_tiles.borrow_mut() = tiles;
        *self.sparse_output_pixels.borrow_mut() = output_pixels;
    }

    pub fn clear_sparse_tiles(&self) {
        self.sparse_tiles.borrow_mut().clear();
        *self.sparse_output_pixels.borrow_mut() = None;
    }

    pub fn linear(&self, x: Tensor<3>, p: &str) -> Tensor<3> {
        self.linear_activated(x, p, 0)
    }

    pub fn linear_gelu(&self, x: Tensor<3>, p: &str) -> Tensor<3> {
        self.linear_activated(x, p, 1)
    }
    pub fn linear_relu(&self, x: Tensor<3>, p: &str) -> Tensor<3> {
        self.linear_activated(x, p, 2)
    }
    pub fn linear_leaky(&self, x: Tensor<3>, p: &str) -> Tensor<3> {
        self.linear_activated(x, p, 3)
    }

    fn linear_activated(&self, x: Tensor<3>, p: &str, act: usize) -> Tensor<3> {
        let _timer = self.span("linear");
        let [b, n, c] = x.dims();
        let w: Tensor<2> = self.w(&format!("{p}.weight"));
        let o = w.dims()[1];
        let _detail = self
            .profile_sync
            .then(|| self.span(&format!("linear/{p}/{b}x{n}x{c}x{o}")));
        let bias_key = format!("{p}.bias");
        let bias = self.has(&bias_key).then(|| self.w::<1>(&bias_key));
        if self.native_linears && !self.reference_kernels {
            if let Some(out) =
                crate::native_linear::forward(x.clone(), w.clone(), bias.clone(), act)
            {
                *self.routes.borrow_mut().entry("native_linear").or_default() += 1;
                return out;
            }
        }
        let y = module::linear(x.reshape([b * n, c]), w, bias).reshape([b, n, o]);
        match act {
            1 => activation::gelu(y),
            2 => activation::relu(y),
            3 => activation::leaky_relu(y, 0.01),
            _ => y,
        }
    }

    pub fn linear_residual(
        &self,
        x: Tensor<3>,
        p: &str,
        residual: Tensor<3>,
        scale_key: Option<&str>,
    ) -> Tensor<3> {
        let _timer = self.span("linear");
        let [b, n, c] = x.dims();
        let w: Tensor<2> = self.w(&format!("{p}.weight"));
        let o = w.dims()[1];
        let _detail = self
            .profile_sync
            .then(|| self.span(&format!("linear/{p}/{b}x{n}x{c}x{o}")));
        let bias_key = format!("{p}.bias");
        let bias = self.has(&bias_key).then(|| self.w::<1>(&bias_key));
        let scale = scale_key.map(|k| self.w::<1>(k));
        if self.native_linears && !self.reference_kernels {
            if let Some(out) = crate::native_linear::forward_residual(
                x.clone(),
                w.clone(),
                bias.clone(),
                scale.clone(),
                residual.clone(),
            ) {
                *self.routes.borrow_mut().entry("native_linear").or_default() += 1;
                return out;
            }
        }
        let mut y = module::linear(x.reshape([b * n, c]), w, bias).reshape([b, n, o]);
        if let Some(s) = scale {
            y = y * s.reshape([1, 1, o]);
        }
        residual + y
    }

    pub fn mab_attention(
        &self,
        q: Tensor<3>,
        kv: Tensor<3>,
        heads: usize,
        scale: f64,
        valid_m: usize,
    ) -> Tensor<3> {
        let [b, n, c] = q.dims();
        let m = kv.dims()[1];
        let d = c / heads;
        if self.packed_attention && !self.reference_kernels {
            if let Some(out) =
                crate::packed_attention::forward(q.clone(), kv.clone(), heads, scale, valid_m)
            {
                *self.routes.borrow_mut().entry("packed_mab").or_default() += 1;
                return out;
            }
        }
        let kv = kv.reshape([b, m, 2 * heads, d]).swap_dims(1, 2);
        let k = kv.clone().slice([0..b, 0..heads, 0..m, 0..d]);
        let v = kv.slice([0..b, heads..2 * heads, 0..m, 0..d]);
        let qh = q.clone().reshape([b, n, heads, d]).swap_dims(1, 2);
        q + self.attention_masked(qh, k, v, scale, valid_m)
    }

    pub fn norm<const D: usize>(&self, x: Tensor<D>, p: &str, eps: f64) -> Tensor<D> {
        let _timer = self.span("layer_norm");
        let weight_key = format!("{p}.weight");
        let bias_key = format!("{p}.bias");
        if !self.reference_kernels {
            if let Some(out) = crate::fast_norm::forward(
                x.clone(),
                self.w::<1>(&weight_key),
                self.w::<1>(&bias_key),
                eps,
                self.memory_optimizations,
            ) {
                return out;
            }
        }
        module::layer_norm(
            x.cast(FloatDType::F32),
            self.w::<1>(&weight_key),
            Some(self.w::<1>(&bias_key)),
            eps,
        )
        .cast(self.dtype)
    }

    /// Execute a 1x1 pointwise convolution directly in NCHW layout via GEMM without
    /// NCHW <-> NHWC transpose copies.
    pub fn conv1x1(&self, x: Tensor<4>, p: &str) -> Tensor<4> {
        if self.reference_kernels {
            return self.conv(x, p, 1, 0);
        }
        let _timer = self.span("conv");
        let [b, c, h, w] = x.dims();
        let weight: Tensor<4> = self.w(&format!("{p}.weight"));
        let o = weight.dims()[0];
        let out = weight.reshape([1, o, c]).matmul(x.reshape([b, c, h * w]));
        let bias_key = format!("{p}.bias");
        let out = if self.has(&bias_key) {
            out + self.w::<1>(&bias_key).reshape([1, o, 1])
        } else {
            out
        };
        out.reshape([b, o, h, w])
    }

    /// Execute a 2x2 stride-2 pad-0 convolution (`resize_layers.3.0`) via disjoint 2x2 patch
    /// gather + NCHW GEMM without `conv2d` overhead.
    pub fn conv2x2s2(&self, x: Tensor<4>, p: &str) -> Tensor<4> {
        if self.reference_kernels {
            return self.conv(x, p, 2, 0);
        }
        let _timer = self.span("conv");
        let [b, c, h, w] = x.dims();
        let oh = h / 2;
        let ow = w / 2;
        let weight: Tensor<4> = self.w(&format!("{p}.weight"));
        let o = weight.dims()[0];
        let patches = x
            .reshape([b, c, oh, 2, ow, 2])
            .permute([0, 1, 3, 5, 2, 4])
            .reshape([b, c * 4, oh * ow]);
        let out = weight.reshape([1, o, c * 4]).matmul(patches);
        let bias_key = format!("{p}.bias");
        let out = if self.has(&bias_key) {
            out + self.w::<1>(&bias_key).reshape([1, o, 1])
        } else {
            out
        };
        out.reshape([b, o, oh, ow])
    }

    pub fn conv(&self, x: Tensor<4>, p: &str, stride: usize, pad: usize) -> Tensor<4> {
        let _timer = self.span("conv");
        let _detail = self
            .profile_sync
            .then(|| self.span(&format!("conv/{p}/{:?}/s{stride}", x.dims())));
        if self.gemm_convolutions && !self.reference_kernels && crate::conv_gemm::supported(&x) {
            let [_, _, h, w] = x.dims();
            return self.conv_gemm(x, p, stride, pad, h, w, false, false, false, None);
        }
        let bias_key = format!("{p}.bias");
        let bias = self.has(&bias_key).then(|| self.w::<1>(&bias_key));
        module::conv2d(
            x,
            self.w(&format!("{p}.weight")),
            bias,
            ConvOptions::new([stride; 2], [pad; 2], [1; 2], 1),
        )
    }

    pub fn conv_leaky(&self, x: Tensor<4>, p: &str, stride: usize, pad: usize) -> Tensor<4> {
        if self.gemm_convolutions
            && self.direct_convolutions
            && self.fused_conv_activation
            && !self.reference_kernels
            && crate::conv_gemm::supported(&x)
        {
            let [_, _, h, w] = x.dims();
            return self.conv_gemm(x, p, stride, pad, h, w, false, false, true, None);
        }
        self.leaky(self.conv(x, p, stride, pad))
    }

    pub fn conv_leaky_in_out(&self, x: Tensor<4>, p: &str, stride: usize, pad: usize) -> Tensor<4> {
        if self.gemm_convolutions
            && self.winograd_convolutions
            && self.direct_convolutions
            && self.fused_conv_activation
            && !self.reference_kernels
            && stride == 1
            && pad == 1
            && crate::conv_gemm::supported(&x)
        {
            let [_, _, h, w] = x.dims();
            return self.conv_gemm(x, p, stride, pad, h, w, false, true, true, None);
        }
        self.conv_leaky(self.leaky(x), p, stride, pad)
    }

    pub fn conv_residual(
        &self,
        x: Tensor<4>,
        p: &str,
        stride: usize,
        pad: usize,
        residual: Tensor<4>,
    ) -> Tensor<4> {
        if self.gemm_convolutions
            && self.winograd_convolutions
            && self.direct_convolutions
            && self.fused_conv_activation
            && !self.reference_kernels
            && stride == 1
            && pad == 1
            && crate::conv_gemm::supported(&x)
        {
            let [_, _, h, w] = x.dims();
            return self.conv_gemm(x, p, stride, pad, h, w, false, false, false, Some(residual));
        }
        residual + self.conv(x, p, stride, pad)
    }

    fn submit_direct_workspace(&self, bytes: usize) {
        let layers = self.direct_pending_layers.get() + 1;
        let pending = self.direct_pending_bytes.get().saturating_add(bytes);
        if self.conv_layer_window > 0
            && (layers >= self.conv_layer_window || pending >= self.inflight_mib * 1024 * 1024)
        {
            let _timer = self.span("conv/direct_window_wait");
            self.device
                .sync()
                .expect("bounded direct convolution window");
            self.direct_pending_layers.set(0);
            self.direct_pending_bytes.set(0);
        } else if self.conv_layer_window == 0 && pending >= self.inflight_mib * 1024 * 1024 {
            self.device
                .flush()
                .expect("direct convolution stream flush");
            self.direct_pending_layers.set(0);
            self.direct_pending_bytes.set(0);
        } else {
            self.direct_pending_layers.set(layers);
            self.direct_pending_bytes.set(pending);
        }
    }

    fn conv_gemm(
        &self,
        x: Tensor<4>,
        p: &str,
        stride: usize,
        pad: usize,
        h: usize,
        w: usize,
        upsample: bool,
        in_leaky: bool,
        leaky: bool,
        residual: Option<Tensor<4>>,
    ) -> Tensor<4> {
        let _timer = self.span("experimental/conv_gemm");
        *self
            .routes
            .borrow_mut()
            .entry(if upsample {
                "resize_conv_gemm"
            } else {
                "conv_gemm"
            })
            .or_default() += 1;
        let [b, c, _, _] = x.dims();
        let weight: Tensor<4> = self.w(&format!("{p}.weight"));
        let [o, _, kh, kw] = weight.dims();
        assert_eq!(kh, kw);
        if self.winograd_convolutions && !upsample && kh == 3 && stride == 1 && pad == 1 {
            let _timer = self.span("conv/winograd");
            let cached = self.winograd_weights.borrow().get(p).cloned();
            let transformed = cached.or_else(|| crate::winograd::weights(weight.clone()));
            if let Some(transformed) = transformed {
                let bytes = if self.dtype == FloatDType::F32 { 4 } else { 2 };
                let weight_bytes = 16 * o * c * bytes;
                if !self.winograd_weights.borrow().contains_key(p)
                    && self.winograd_weight_bytes.get() + weight_bytes <= 128 * 1024 * 1024
                {
                    self.winograd_weights
                        .borrow_mut()
                        .insert(p.to_owned(), transformed.clone());
                    self.winograd_weight_bytes
                        .set(self.winograd_weight_bytes.get() + weight_bytes);
                }
                let active = if h == w {
                    self.sparse_tiles.borrow().get(&h).cloned()
                } else {
                    None
                };
                let total_tiles = if let Some(ref a) = active {
                    b * a.dims()[0]
                } else {
                    b * h.div_ceil(2) * w.div_ceil(2)
                };
                let limit = (self.conv_workspace_mib * 1024 * 1024 / (16 * c * bytes))
                    .max(1)
                    .min(total_tiles.next_power_of_two());
                let rows = 1usize << limit.ilog2();
                let bias_key = format!("{p}.bias");
                let bias = self.has(&bias_key).then(|| self.w::<1>(&bias_key));
                let is_sparse = active.is_some();
                if let Some(out) = crate::winograd::forward(
                    x.clone(),
                    transformed,
                    bias,
                    rows,
                    in_leaky,
                    leaky,
                    residual.clone(),
                    active,
                ) {
                    *self
                        .routes
                        .borrow_mut()
                        .entry("winograd_layers")
                        .or_default() += 1;
                    if is_sparse {
                        *self
                            .routes
                            .borrow_mut()
                            .entry("sparse_winograd_layers")
                            .or_default() += 1;
                    }
                    self.submit_direct_workspace(rows * 16 * (c + o) * bytes);
                    return out;
                }
            }
        }
        let x = if in_leaky { self.leaky(x) } else { x };
        let reduction = c * kh * kw;
        let oh = (h + 2 * pad - kh) / stride + 1;
        let ow = (w + 2 * pad - kw) / stride + 1;
        let hw = oh * ow;
        let active_pixels = if self.direct_convolutions && upsample && oh == 256 && ow == 256 {
            self.sparse_output_pixels.borrow().clone()
        } else {
            None
        };
        let bytes = if self.dtype == FloatDType::F32 { 4 } else { 2 };
        let total_rows = if self.direct_convolutions {
            if let Some(ref a) = active_pixels {
                b * a.dims()[0]
            } else {
                b * hw
            }
        } else {
            hw
        };
        let limit = (self.conv_workspace_mib * 1024 * 1024 / (reduction * bytes))
            .max(1)
            .min(total_rows.next_power_of_two());
        let rows = 1usize << limit.ilog2();
        if self.direct_convolutions {
            let bias_key = format!("{p}.bias");
            let bias = self.has(&bias_key).then(|| self.w::<1>(&bias_key));
            let is_sparse = active_pixels.is_some();
            if let Some(out) = crate::conv_gemm::direct(
                x.clone(),
                weight.clone(),
                bias,
                h,
                w,
                stride,
                pad,
                rows,
                upsample,
                leaky,
                active_pixels,
            ) {
                *self
                    .routes
                    .borrow_mut()
                    .entry("direct_conv_layers")
                    .or_default() += 1;
                if is_sparse {
                    *self
                        .routes
                        .borrow_mut()
                        .entry("sparse_direct_conv_layers")
                        .or_default() += 1;
                }
                self.submit_direct_workspace(rows * (reduction + o) * bytes);
                return if let Some(res) = residual {
                    res + out
                } else {
                    out
                };
            }
        }
        let weight = weight.reshape([1, o, reduction]);
        let bias_key = format!("{p}.bias");
        let bias = self
            .has(&bias_key)
            .then(|| self.w::<1>(&bias_key).reshape([1, o, 1]));
        let mut output = Tensor::<3>::empty([b, o, hw], self.options());
        let mut pending = 0;
        for bi in 0..b {
            for start in (0..hw).step_by(rows) {
                let end = (start + rows).min(hw);
                let packed = {
                    let _timer = self.span("experimental/conv_pack");
                    crate::conv_gemm::patches(
                        x.clone(),
                        h,
                        w,
                        kh,
                        stride,
                        pad,
                        bi * hw + start,
                        rows,
                        upsample,
                    )
                };
                let value = {
                    let _timer = self.span("experimental/conv_matmul");
                    let y = weight.clone().matmul(packed);
                    if let Some(bias) = &bias {
                        y + bias.clone()
                    } else {
                        y
                    }
                };
                output = output.slice_assign(
                    [bi..bi + 1, 0..o, start..end],
                    value.slice([0..1, 0..o, 0..end - start]),
                );
                *self
                    .routes
                    .borrow_mut()
                    .entry("conv_gemm_chunks")
                    .or_default() += 1;
                pending += 1;
                if self.conv_queue_depth > 0 && pending >= self.conv_queue_depth {
                    let _timer = self.span("experimental/conv_queue_wait");
                    self.device.sync().expect("bounded convolution workspaces");
                    pending = 0;
                }
            }
        }
        if self.conv_queue_depth > 0 && pending > 0 {
            let _timer = self.span("experimental/conv_queue_wait");
            self.device.sync().expect("convolution tail completion");
        } else {
            self.boundary();
        }
        let out = output.reshape([b, o, oh, ow]);
        let out = if leaky { self.leaky(out) } else { out };
        if let Some(res) = residual {
            res + out
        } else {
            out
        }
    }

    pub fn conv_upsampled(
        &self,
        x: Tensor<4>,
        p: &str,
        size: usize,
        stride: usize,
        pad: usize,
    ) -> Tensor<4> {
        if self.fused_resize_conv && !self.reference_kernels && crate::conv_gemm::supported(&x) {
            return self.conv_gemm(x, p, stride, pad, size, size, true, false, false, None);
        }
        self.conv(self.resize(x, size, true), p, stride, pad)
    }

    pub fn deconv(&self, x: Tensor<4>, p: &str) -> Tensor<4> {
        let _timer = self.span("transpose_conv");
        let gemm_key = format!("{p}.deconv_gemm");
        if !self.reference_kernels && self.has(&gemm_key) {
            let [b, c_in, h, w] = x.dims();
            let weight: Tensor<3> = self.w(&gemm_key);
            let c_out = weight.dims()[1] / 4;
            let bias: Tensor<1> = self.w(&format!("{p}.bias"));
            let y = weight
                .matmul(x.reshape([b, c_in, h * w]))
                .reshape([b, c_out, 4, h * w])
                + bias.reshape([1, c_out, 1, 1]);
            return y
                .reshape([b, c_out, 2, 2, h, w])
                .permute([0, 1, 4, 2, 5, 3])
                .reshape([b, c_out, h * 2, w * 2]);
        }
        module::conv_transpose2d(
            x,
            self.w(&format!("{p}.weight")),
            Some(self.w(&format!("{p}.bias"))),
            ConvTransposeOptions::new([2; 2], [0; 2], [0; 2], [1; 2], 1),
        )
    }

    pub fn indices(&self, v: Vec<i64>) -> Tensor<1, Int> {
        let n = v.len();
        Tensor::from_data(TensorData::new(v, [n]), &self.device)
    }

    pub fn attention(&self, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, scale: f64) -> Tensor<3> {
        let m = k.dims()[2];
        self.attention_masked(q, k, v, scale, m)
    }

    // Exact attention over `valid_m` keys. For `m > 64`, pads sequence lengths to multiples of 32
    // so CubeK `matmul` uses vectorized `vec4` / Tensor Core tiles on every GEMM while
    // `scale_softmax` masks out padded keys (`col >= valid_m`) with zero effect on outputs.
    pub fn attention_masked(
        &self,
        q: Tensor<4>,
        k: Tensor<4>,
        v: Tensor<4>,
        scale: f64,
        valid_m: usize,
    ) -> Tensor<3> {
        let _timer = self.span("attention");
        let [b, h, n, d] = q.dims();
        let m = k.dims()[2];
        let _detail = self
            .profile_sync
            .then(|| self.span(&format!("attention/{b}x{h}x{n}x{m}x{d}/valid{valid_m}")));
        if self.flash_attention && !self.reference_kernels && m > 64 {
            if let Some(out) = crate::flash_attention::forward(
                q.clone(),
                k.clone(),
                v.clone(),
                scale,
                valid_m,
                self.fast_flash_tiles,
            ) {
                *self
                    .routes
                    .borrow_mut()
                    .entry("flash_attention")
                    .or_default() += 1;
                return out;
            }
            *self
                .routes
                .borrow_mut()
                .entry("flash_backend_fallback")
                .or_default() += 1;
        }
        if !self.reference_kernels && m <= 64 && valid_m == m {
            if let Some(out) =
                crate::fast_attention::forward(q.clone(), k.clone(), v.clone(), scale)
            {
                return out;
            }
        }
        let bh = b * h;
        let q = q.reshape([bh, n, d]);
        let k = k.reshape([bh, m, d]);
        let v = v.reshape([bh, m, d]);
        let elem_bytes = if self.dtype == FloatDType::F32 { 4 } else { 2 };
        let budget_bytes = self.score_mib.max(16) * 1024 * 1024;
        if !self.reference_kernels {
            let pad_m = m.div_ceil(32) * 32;
            let (k_pad, v_pad) = if pad_m > m {
                let z = Tensor::<3>::zeros([bh, pad_m - m, d], self.options());
                (
                    Tensor::cat(vec![k.clone(), z.clone()], 1),
                    Tensor::cat(vec![v.clone(), z], 1),
                )
            } else {
                (k.clone(), v.clone())
            };
            let kt_pad = k_pad.swap_dims(1, 2);
            // Fast path 1: Full [bh, pad_n, pad_m] score matrix fits within `score_mib`
            // (covers DINO 1029->1056, frame_blocks 1031->1056, and regressor.comm.enc 2048).
            let pad_n_32 = n.div_ceil(32) * 32;
            if bh * pad_n_32 * pad_m * elem_bytes <= budget_bytes {
                let q_pad = if pad_n_32 > n {
                    let z = Tensor::<3>::zeros([bh, pad_n_32 - n, d], self.options());
                    Tensor::cat(vec![q.clone(), z], 1)
                } else {
                    q.clone()
                };
                let scores = q_pad.matmul(kt_pad.clone());
                if let Some(probs) = crate::fast_attention::scale_softmax(
                    scores,
                    scale,
                    valid_m,
                    self.memory_optimizations,
                ) {
                    let out = probs.matmul(v_pad.clone());
                    let out = if pad_n_32 > n {
                        out.slice([0..bh, 0..n, 0..d])
                    } else {
                        out
                    };
                    return out
                        .reshape([b, h, n, d])
                        .permute([0, 2, 1, 3])
                        .reshape([b, n, h * d]);
                }
            }
            // Fast path 2: Power-of-2 query-chunked GEMM + fused subgroup softmax
            // (covers global_blocks while keeping temporary score buffer <= `score_mib`).
            let bs = if (budget_bytes / (bh * pad_m * elem_bytes)) >= 256 {
                bh
            } else if bh % 3 == 0 && (budget_bytes / (3 * pad_m * elem_bytes)) >= 256 {
                3
            } else if bh % 2 == 0 && (budget_bytes / (2 * pad_m * elem_bytes)) >= 256 {
                2
            } else {
                1
            };
            let raw_qs = budget_bytes / (bs * pad_m.max(1) * elem_bytes);
            if raw_qs >= 64 {
                let limit = raw_qs.min(self.attention_query_chunk).max(64);
                let qs = 1usize << limit.ilog2();
                let pad_n = n.div_ceil(qs) * qs;
                let q_pad = if pad_n > n {
                    let z = Tensor::<3>::zeros([bh, pad_n - n, d], self.options());
                    Tensor::cat(vec![q.clone(), z], 1)
                } else {
                    q.clone()
                };
                let mut head_groups = Vec::with_capacity(bh.div_ceil(bs));
                let mut output = self
                    .memory_optimizations
                    .then(|| Tensor::<3>::empty([bh, n, d], self.options()));
                let mut ok = true;
                for bi in (0..bh).step_by(bs) {
                    let be = (bi + bs).min(bh);
                    let kt_b = kt_pad.clone().slice([bi..be, 0..d, 0..pad_m]);
                    let v_b = v_pad.clone().slice([bi..be, 0..pad_m, 0..d]);
                    let mut q_chunks = Vec::with_capacity(pad_n / qs);
                    for qi in (0..pad_n).step_by(qs) {
                        let qe = qi + qs;
                        let qq = q_pad.clone().slice([bi..be, qi..qe, 0..d]);
                        let scores = qq.matmul(kt_b.clone());
                        if let Some(probs) = crate::fast_attention::scale_softmax(
                            scores,
                            scale,
                            valid_m,
                            self.memory_optimizations,
                        ) {
                            let chunk = probs.matmul(v_b.clone());
                            if let Some(out) = output.take() {
                                let end = qe.min(n);
                                let chunk = if end < qe {
                                    chunk.slice([0..(be - bi), 0..(end - qi), 0..d])
                                } else {
                                    chunk
                                };
                                output = Some(out.slice_assign([bi..be, qi..end, 0..d], chunk));
                            } else {
                                q_chunks.push(chunk);
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                    if !self.memory_optimizations {
                        let head_out = Tensor::cat(q_chunks, 1);
                        head_groups.push(if pad_n > n {
                            head_out.slice([0..(be - bi), 0..n, 0..d])
                        } else {
                            head_out
                        });
                    }
                    self.boundary();
                }
                if ok {
                    let out = if let Some(out) = output {
                        out
                    } else if head_groups.len() == 1 {
                        head_groups.pop().unwrap()
                    } else {
                        Tensor::cat(head_groups, 0)
                    };
                    return out
                        .reshape([b, h, n, d])
                        .permute([0, 2, 1, 3])
                        .reshape([b, n, h * d]);
                }
            }
        }
        let m = valid_m.min(m);
        let qs = n.min(256);
        let ks = m.min(1024);
        let bs = (self.score_mib * 1024 * 1024 / (16 * qs * ks))
            .max(1)
            .min(bh);
        let mut output = Tensor::<3>::empty([bh, n, d], self.options());
        for bi in (0..bh).step_by(bs) {
            let be = (bi + bs).min(bh);
            let batch = be - bi;
            for qi in (0..n).step_by(qs) {
                let qe = (qi + qs).min(n);
                let count = qe - qi;
                let qq = q.clone().slice([bi..be, qi..qe, 0..d]);
                let fp = TensorCreationOptions::new(self.device.clone())
                    .with_dtype(FloatDType::F32.into());
                let mut max = Tensor::<3>::full([batch, count, 1], f32::NEG_INFINITY, fp.clone());
                let mut sum = Tensor::<3>::zeros([batch, count, 1], fp.clone());
                let mut acc = Tensor::<3>::zeros([batch, count, d], fp);
                for ki in (0..m).step_by(ks) {
                    let ke = (ki + ks).min(m);
                    let kk = k.clone().slice([bi..be, ki..ke, 0..d]);
                    let vv = v
                        .clone()
                        .slice([bi..be, ki..ke, 0..d])
                        .cast(FloatDType::F32);
                    let scores =
                        qq.clone().matmul(kk.swap_dims(1, 2)).cast(FloatDType::F32) * scale;
                    let next = max.clone().max_pair(scores.clone().max_dim(2));
                    let factor = (max - next.clone()).exp();
                    let prob = (scores - next.clone()).exp();
                    acc = acc * factor.clone() + prob.clone().matmul(vv);
                    sum = sum * factor + prob.sum_dim(2);
                    max = next;
                }
                output = output.slice_assign(
                    [bi..be, qi..qe, 0..d],
                    (acc / sum.clamp_min(1e-20)).cast(self.dtype),
                );
                // Prevent asynchronous queues from retaining unbounded tile intermediates.
                self.schedule(batch * count * (ks * 24 + d * 16));
            }
        }
        output
            .reshape([b, h, n, d])
            .permute([0, 2, 1, 3])
            .reshape([b, n, h * d])
    }

    // FP32 bilinear interpolation in bounded channel slices, then cast immediately.
    pub fn resize(&self, x: Tensor<4>, size: usize, align: bool) -> Tensor<4> {
        let _timer = self.span("resize");
        let [b, c, h, w] = x.dims();
        if h == size && w == size {
            return x;
        }
        if !self.reference_kernels {
            if let Some(out) = crate::geometry::resize(x.clone(), size, align) {
                return out;
            }
        }
        let axis = |n: usize| {
            let mut lo = vec![];
            let mut hi = vec![];
            let mut a = vec![];
            for j in 0..size {
                let f = if align {
                    if size == 1 {
                        0.
                    } else {
                        j as f32 * (n - 1) as f32 / (size - 1) as f32
                    }
                } else {
                    ((j as f32 + 0.5) * n as f32 / size as f32 - 0.5).max(0.)
                };
                let l = (f.floor() as usize).min(n - 1);
                lo.push(l as i64);
                hi.push((l + 1).min(n - 1) as i64);
                a.push(f - l as f32);
            }
            (self.indices(lo), self.indices(hi), a)
        };
        let (yl, yh, ya) = axis(h);
        let (xl, xh, xa) = axis(w);
        let wy = upload(ya, [1, 1, size, 1], &self.device, FloatDType::F32);
        let wx = upload(xa, [1, 1, 1, size], &self.device, FloatDType::F32);
        let mut out = Tensor::<4>::empty([b, c, size, size], self.options());
        for i in (0..c).step_by(16) {
            let e = (i + 16).min(c);
            let z = x
                .clone()
                .slice([0..b, i..e, 0..h, 0..w])
                .cast(FloatDType::F32);
            let a = z.clone().select(3, xl.clone());
            let z = a.clone() + (z.select(3, xh.clone()) - a) * wx.clone();
            let a = z.clone().select(2, yl.clone());
            let z = a.clone() + (z.select(2, yh.clone()) - a) * wy.clone();
            out = out.slice_assign([0..b, i..e, 0..size, 0..size], z.cast(self.dtype));
            self.schedule(b * (e - i) * size * size * 20);
        }
        out
    }

    pub fn leaky(&self, x: Tensor<4>) -> Tensor<4> {
        activation::leaky_relu(x, 0.01)
    }

    // Budget queued temporary work; live model/output tensors are separate.
    pub fn schedule(&self, bytes: usize) {
        let pending = self.pending_bytes.get().saturating_add(bytes);
        let ops = self.pending_ops.get() + 1;
        self.pending_bytes.set(pending);
        self.pending_ops.set(ops);
        if pending >= self.inflight_mib * 1024 * 1024 || ops >= 256 {
            let _wait = self.span("queue_wait");
            self.device.sync().expect("bounded queue completion");
            self.pending_bytes.set(0);
            self.pending_ops.set(0);
        } else if ops % 64 == 0 {
            self.device.flush().expect("GPU submission");
        }
    }

    pub fn boundary(&self) {
        self.device.flush().expect("GPU submission");
    }

    pub fn trim_after_readback(&self) {
        self.pending_bytes.set(0);
        self.pending_ops.set(0);
        if let Some(u) = self.device.memory_pool_usage() {
            let unused = u
                .bytes_reserved
                .saturating_sub(u.bytes_in_use)
                .saturating_sub(u.bytes_padding);
            let cache_limit_bytes = (self.pool_cache_mib as u64).saturating_mul(1024 * 1024);
            if self.pool_cache_mib > 0 && unused > cache_limit_bytes {
                self.device.sync().expect("allocator boundary");
                self.device.memory_cleanup();
            }
        }
    }

    pub fn constant(&self, key: String, values: impl FnOnce() -> Vec<f32>) -> Tensor<1> {
        self.constant_as(key, FloatDType::F32, values)
    }

    pub fn constant_as(
        &self,
        key: String,
        dtype: FloatDType,
        values: impl FnOnce() -> Vec<f32>,
    ) -> Tensor<1> {
        if let Some(t) = self.constants.borrow().get(&key) {
            return t.clone();
        }
        let v = values();
        let bytes = v.len() * if dtype == FloatDType::F32 { 4 } else { 2 };
        let n = v.len();
        let t = upload(v, [n], &self.device, dtype);
        if bytes <= 16 * 1024 * 1024 {
            if self.constant_bytes.get() + bytes > 16 * 1024 * 1024 {
                self.constants.borrow_mut().clear();
                self.constant_bytes.set(0);
            }
            self.constants.borrow_mut().insert(key, t.clone());
            self.constant_bytes.set(self.constant_bytes.get() + bytes);
        }
        t
    }

    pub fn position(&self, x: Tensor<4>) -> Tensor<4> {
        let _timer = self.span("position_embedding");
        let [b, c, h, w] = x.dims();
        let length = h.max(w);
        let lut = self.constant(format!("position/{c}/{h}/{w}"), || {
            let mut lut = Vec::with_capacity(c * length);
            for ch in 0..c {
                let quarter = c / 4;
                let axis = ch / (c / 2);
                let cosine = ch % (c / 2) >= quarter;
                let n = if axis == 0 { w } else { h };
                let frequency = 100f64.powf(-((ch % quarter) as f64) / quarter as f64);
                for j in 0..length {
                    let coordinate = (2. * j as f64 + 1. - n as f64) / (n as f64 * 2f64.sqrt());
                    let coordinate = match self.dtype {
                        FloatDType::BF16 => half::bf16::from_f32(coordinate as f32).to_f32() as f64,
                        FloatDType::F16 => half::f16::from_f32(coordinate as f32).to_f32() as f64,
                        _ => coordinate,
                    };
                    let angle = coordinate * frequency;
                    lut.push(0.1 * (if cosine { angle.cos() } else { angle.sin() }) as f32);
                }
            }
            lut
        });
        if !self.reference_kernels {
            if let Some(out) =
                crate::geometry::add_position(x.clone(), lut.clone(), self.memory_optimizations)
            {
                return out;
            }
        }
        let mut out = Tensor::<4>::empty([b, c, h, w], self.options());
        for ch in (0..c).step_by(16) {
            let end = (ch + 16).min(c);
            let axis = if ch < c / 2 { w } else { h };
            let values =
                lut.clone()
                    .slice([ch * length..end * length])
                    .reshape([1, end - ch, 1, axis]);
            let values = if ch < c / 2 {
                values
            } else {
                values.swap_dims(2, 3)
            };
            let part = x
                .clone()
                .slice([0..b, ch..end, 0..h, 0..w])
                .cast(FloatDType::F32)
                + values;
            out = out.slice_assign([0..b, ch..end, 0..h, 0..w], part.cast(self.dtype));
            self.schedule(b * (end - ch) * h * w * 8);
        }
        out
    }

    pub fn rope_tables(
        &self,
        b: usize,
        n: usize,
        d: usize,
        pos_key: Option<&str>,
        max_hint: Option<usize>,
        positions: &[[usize; 2]],
    ) -> (Tensor<1>, Tensor<1>) {
        let half = d / 2;
        let quarter = d / 4;
        let maximum =
            max_hint.unwrap_or_else(|| positions.iter().flatten().copied().max().unwrap_or(0));
        let lut = self.constant(format!("rope/lut/{d}/{maximum}"), || {
            let mut v = Vec::with_capacity((maximum + 1) * d);
            for p in 0..=maximum {
                for j in 0..half {
                    let angle = p as f32 / 100f32.powf(2. * (j % quarter) as f32 / half as f32);
                    let angle = match self.dtype {
                        FloatDType::BF16 => half::bf16::from_f32(angle).to_f32(),
                        FloatDType::F16 => half::f16::from_f32(angle).to_f32(),
                        _ => angle,
                    };
                    let round = |v: f32| match self.dtype {
                        FloatDType::BF16 => half::bf16::from_f32(v).to_f32(),
                        FloatDType::F16 => half::f16::from_f32(v).to_f32(),
                        _ => v,
                    };
                    v.extend([round(angle.cos()), round(angle.sin())]);
                }
            }
            v
        });
        let key = if let Some(k) = pos_key {
            format!("rope/positions/{b}/{n}/{k}")
        } else {
            let mut hash = 0xcbf29ce484222325u64;
            for p in positions {
                for v in p {
                    hash = (hash ^ (*v as u64)).wrapping_mul(0x100000001b3);
                }
            }
            format!("rope/positions/{b}/{n}/{hash}")
        };
        let pos = self.constant(key, || {
            positions.iter().flat_map(|p| p.map(|x| x as f32)).collect()
        });
        (lut, pos)
    }

    pub fn qkv_split_norm_rope(
        &self,
        qkv: Tensor<3>,
        p: &str,
        pos: Option<(&str, &[[usize; 2]])>,
    ) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        let [b, n, _] = qkv.dims();
        if !self.reference_kernels {
            let _timer = self.span("qkv_prep");
            let norm_rope = pos.map(|(pos_key, pos_slice)| {
                let (lut, pos_t) = self.rope_tables(b, n, 64, Some(pos_key), Some(32), pos_slice);
                (
                    self.w::<1>(&format!("{p}.attn.q_norm.weight")),
                    self.w::<1>(&format!("{p}.attn.q_norm.bias")),
                    self.w::<1>(&format!("{p}.attn.k_norm.weight")),
                    self.w::<1>(&format!("{p}.attn.k_norm.bias")),
                    lut,
                    pos_t,
                    1e-5,
                )
            });
            if let Some(out) = crate::fast_norm::qkv_split_norm_rope(qkv.clone(), 6, norm_rope) {
                *self
                    .routes
                    .borrow_mut()
                    .entry("fused_qkv_prep")
                    .or_default() += 1;
                return out;
            }
        }
        let qkv = qkv.reshape([b, n, 18, 64]).swap_dims(1, 2);
        let mut q = qkv.clone().slice([0..b, 0..6, 0..n, 0..64]);
        let mut k = qkv.clone().slice([0..b, 6..12, 0..n, 0..64]);
        let v = qkv.slice([0..b, 12..18, 0..n, 0..64]);
        if let Some((pos_key, pos_slice)) = pos {
            q = self.norm(q, &format!("{p}.attn.q_norm"), 1e-5);
            k = self.norm(k, &format!("{p}.attn.k_norm"), 1e-5);
            q = self.rotary_cached(q, Some(pos_key), Some(32), pos_slice);
            k = self.rotary_cached(k, Some(pos_key), Some(32), pos_slice);
        }
        (q, k, v)
    }

    pub fn stage_cat_norm_nchw(
        &self,
        t0: &Tensor<3>,
        t1: &Tensor<3>,
        t2: &Tensor<3>,
        t3: &Tensor<3>,
        norm_prefix: &str,
        start_stream: usize,
        count_streams: usize,
    ) -> Tensor<4> {
        if !self.reference_kernels {
            let _timer = self.span("stage_norm_nchw");
            if let Some(out) = crate::fast_norm::stage_cat_norm_nchw(
                t0.clone(),
                t1.clone(),
                t2.clone(),
                t3.clone(),
                self.w::<1>(&format!("{norm_prefix}.weight")),
                self.w::<1>(&format!("{norm_prefix}.bias")),
                start_stream,
                count_streams,
                1e-5,
            ) {
                *self
                    .routes
                    .borrow_mut()
                    .entry("fused_stage_norm_nchw")
                    .or_default() += 1;
                return out;
            }
        }
        let end = start_stream + count_streams;
        let cat = Tensor::cat(
            [t0, t1, t2, t3]
                .iter()
                .map(|z| (*z).clone().slice([start_stream..end, 7..1031, 0..384]))
                .collect(),
            2,
        );
        self.norm(cat, norm_prefix, 1e-5)
            .reshape([count_streams, 32, 32, 384, 2, 2])
            .permute([0, 3, 1, 4, 2, 5])
            .reshape([count_streams, 384, 64, 64])
    }

    pub fn rotary_cached(
        &self,
        x: Tensor<4>,
        pos_key: Option<&str>,
        max_hint: Option<usize>,
        positions: &[[usize; 2]],
    ) -> Tensor<4> {
        let _timer = self.span("rotary");
        let [b, _, n, d] = x.dims();
        let half = d / 2;
        let quarter = d / 4;
        let (lut, pos) = self.rope_tables(b, n, d, pos_key, max_hint, positions);
        if !self.reference_kernels {
            if let Some(out) = crate::geometry::rope(x.clone(), lut.clone(), pos) {
                return out;
            }
        }
        let lookup = lut.into_data().try_into_vec::<f32>().expect("rope LUT");
        let mut cos = Vec::with_capacity(positions.len() * d);
        let mut sin = Vec::with_capacity(positions.len() * d);
        for p in positions {
            for axis in 0..2 {
                for j in 0..half {
                    let at = (p[axis] * half + j) * 2;
                    cos.push(lookup[at]);
                    sin.push(lookup[at + 1]);
                }
            }
        }
        let cos = upload(cos, [b, 1, n, d], &self.device, self.dtype);
        let sin = upload(sin, [b, 1, n, d], &self.device, self.dtype);
        let heads = x.dims()[1];
        let mut parts = Vec::new();
        for axis in 0..2 {
            let start = axis * half;
            parts.push(
                -x.clone()
                    .slice([0..b, 0..heads, 0..n, start + quarter..start + half]),
            );
            parts.push(
                x.clone()
                    .slice([0..b, 0..heads, 0..n, start..start + quarter]),
            );
        }
        x * cos + Tensor::cat(parts, 3) * sin
    }

    pub fn capture<const D: usize>(&self, x: Tensor<D>) -> crate::host::Packed {
        let _timer = self.span("feature_readback");
        let bytes =
            x.dims().iter().product::<usize>() * if self.dtype == FloatDType::F32 { 4 } else { 2 };
        self.readback_bytes
            .set(self.readback_bytes.get() + bytes as u64);
        self.readback_calls.set(self.readback_calls.get() + 1);
        self.sample_pool();
        let data = crate::host::Packed::capture(x, self.dtype);
        self.direct_pending_layers.set(0);
        self.direct_pending_bytes.set(0);
        self.pending_bytes.set(0);
        self.pending_ops.set(0);
        data
    }

    pub fn span(&self, label: &str) -> Timer<'_> {
        if self.profile_sync {
            self.device.sync().expect("profiling start completion");
            self.sample_pool();
        }
        Timer {
            ops: self,
            label: label.to_owned(),
            start: std::time::Instant::now(),
        }
    }

    pub fn reset_timings(&self) {
        self.timings.borrow_mut().clear();
        self.readback_bytes.set(0);
        self.readback_calls.set(0);
        self.pool_peak.set((0, 0));
        self.routes.borrow_mut().clear();
    }

    fn sample_pool(&self) {
        if let Some(u) = self.device.memory_pool_usage() {
            let (reserved, used) = self.pool_peak.get();
            self.pool_peak.set((
                reserved.max(u.bytes_reserved as u64),
                used.max(u.bytes_in_use as u64),
            ));
        }
    }

    pub fn memory_report(&self) -> serde_json::Value {
        let (reserved, used) = self.pool_peak.get();
        serde_json::json!({"feature_readback_bytes": self.readback_bytes.get(), "feature_readback_calls": self.readback_calls.get(), "sampled_pool_reserved_peak_bytes": reserved, "sampled_pool_in_use_peak_bytes": used, "sampling": "readback boundaries; also span boundaries with --profile-sync; not a device VRAM high-water mark"})
    }

    pub fn experiment_report(&self) -> serde_json::Value {
        serde_json::json!({"gemm_convolutions":self.gemm_convolutions,"fused_resize_conv":self.fused_resize_conv,"flash_attention":self.flash_attention,"fast_flash_tiles":self.fast_flash_tiles,"device_resident":self.device_resident,"fusion_batch":self.fusion_batch,"decoder_group_batch":self.decoder_group_batch,"global_bg_mode":self.global_bg_mode,"global_bg_halo":self.global_bg_halo,"wide_wavelet_fusion":self.wide_wavelet_fusion,"conv_workspace_mib":self.conv_workspace_mib,"conv_queue_depth":self.conv_queue_depth,"attention_query_chunk":self.attention_query_chunk,"mlp_chunk_tokens":self.mlp_chunk_tokens,"pool_cache_mib":self.pool_cache_mib,"direct_convolutions":self.direct_convolutions,"fused_conv_activation":self.fused_conv_activation,"conv_layer_window":self.conv_layer_window,"winograd_convolutions":self.winograd_convolutions,"winograd_cached_weight_bytes":self.winograd_weight_bytes.get(),"native_linears":self.native_linears,"packed_attention":self.packed_attention,"packed_pbr_heads":self.packed_pbr_heads,"fused_pbr_projection":self.fused_pbr_projection,"routes":*self.routes.borrow()})
    }

    pub fn timing_summary(&self) -> String {
        let timings = self.timings.borrow();
        let mut list: Vec<(&str, u64, f64)> = timings
            .iter()
            .map(|(k, &(c, s))| (k.as_str(), c, s))
            .collect();
        list.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        list.into_iter()
            .map(|(k, c, s)| format!("{k}={s:.2}s({c})"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub fn timing_report(&self) -> serde_json::Value {
        let entries = self
            .timings
            .borrow()
            .iter()
            .map(|(name, (calls, seconds))| {
                (
                    (*name).to_owned(),
                    serde_json::json!({"calls":calls,"inclusive_wall_seconds":seconds}),
                )
            })
            .collect::<serde_json::Map<_, _>>();
        serde_json::Value::Object(entries)
    }
}

pub struct Timer<'a> {
    ops: &'a Ops,
    label: String,
    start: std::time::Instant,
}
impl Drop for Timer<'_> {
    fn drop(&mut self) {
        if self.ops.profile_sync {
            self.ops.device.sync().expect("profiling end completion");
            self.ops.sample_pool();
        }
        let mut timings = self.ops.timings.borrow_mut();
        let entry = timings.entry(self.label.clone()).or_insert((0, 0.));
        entry.0 += 1;
        entry.1 += self.start.elapsed().as_secs_f64();
    }
}
