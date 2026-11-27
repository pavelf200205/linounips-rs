//! Released LINO graph, with CPU-backed stage features and batched per-light fusion.
use crate::{host::Packed, ops::Ops};
use burn::tensor::{
    FloatDType, Tensor, module,
    ops::{ConvOptions, ConvTransposeOptions},
};

const A: &str = "image_encoder.backbone.aggregator";
const F: &str = "image_encoder.fusion";

pub struct Network {
    pub ops: Ops,
    pub pbr: bool,
    pub encoder_batch: usize,
    pub verbose: bool,
}

pub struct Predictions {
    pub tensor: Tensor<3>,
    pub maps: Vec<(String, usize)>,
}

pub enum EncodedFeatures {
    Host(Vec<Packed>),
    Device(Tensor<3>),
}

enum StageStore {
    Host(Vec<Packed>),
    Device(Vec<Tensor<4>>),
}

impl Network {
    fn block_mlp(&self, x: Tensor<3>, p: &str, eps: f64) -> Tensor<3> {
        let [b, n, c] = x.dims();
        let step = ((self.ops.inflight_mib * 1024 * 1024 / (b.max(1) * c * 16)) / 512 * 512)
            .clamp(512, 4096);
        let step = if self.ops.mlp_chunk_tokens > 0 {
            (self.ops.mlp_chunk_tokens / 512 * 512).max(512)
        } else {
            step
        };
        if n <= step {
            let y = self.ops.norm(x.clone(), &format!("{p}.norm2"), eps);
            let y = self.ops.linear_gelu(y, &format!("{p}.mlp.fc1"));
            return self.ops.linear_residual(
                y,
                &format!("{p}.mlp.fc2"),
                x,
                Some(&format!("{p}.ls2.gamma")),
            );
        }
        // Pad `n` to a multiple of `step` so every MLP chunk uses the exact same aligned GEMM shape.
        let pad_n = n.div_ceil(step) * step;
        let x_pad = if pad_n > n {
            let z = Tensor::<3>::zeros([b, pad_n - n, c], self.ops.options());
            Tensor::cat(vec![x, z], 1)
        } else {
            x
        };
        let mut chunks = Vec::with_capacity(pad_n / step);
        let mut output = self
            .ops
            .memory_optimizations
            .then(|| Tensor::<3>::empty([b, pad_n, c], self.ops.options()));
        for start in (0..pad_n).step_by(step) {
            let end = start + step;
            let orig = x_pad.clone().slice([0..b, start..end, 0..c]);
            let y = self.ops.norm(orig.clone(), &format!("{p}.norm2"), eps);
            let y = self.ops.linear_gelu(y, &format!("{p}.mlp.fc1"));
            let chunk = self.ops.linear_residual(
                y,
                &format!("{p}.mlp.fc2"),
                orig,
                Some(&format!("{p}.ls2.gamma")),
            );
            if let Some(out) = output.take() {
                output = Some(out.slice_assign([0..b, start..end, 0..c], chunk));
                self.ops.boundary();
            } else {
                chunks.push(chunk);
            }
        }
        let out = output.unwrap_or_else(|| Tensor::cat(chunks, 1));
        if pad_n > n {
            out.slice([0..b, 0..n, 0..c])
        } else {
            out
        }
    }

    fn block(
        &self,
        x: Tensor<3>,
        p: &str,
        pos: Option<(&str, &[[usize; 2]])>,
        eps: f64,
    ) -> Tensor<3> {
        let z = self.ops.norm(x.clone(), &format!("{p}.norm1"), eps);
        let qkv = self.ops.linear(z, &format!("{p}.attn.qkv"));
        let (q, k, v) = self.ops.qkv_split_norm_rope(qkv, p, pos);
        let attn = self.ops.attention(q, k, v, 1.0 / 8.0);
        let x = self.ops.linear_residual(
            attn,
            &format!("{p}.attn.proj"),
            x,
            Some(&format!("{p}.ls1.gamma")),
        );
        self.block_mlp(x, p, eps)
    }

    /// Global attention block with asymmetric Q/MLP compaction (exact full KV) or symmetric QKV/MLP compaction.
    fn block_global_compact(
        &self,
        x: Tensor<3>,
        p: &str,
        pos_key: &str,
        frame_pos: &[[usize; 2]],
        plan: &GlobalBgPlan,
        symmetric: bool,
    ) -> Tensor<3> {
        let [n, _, c] = x.dims();
        let bucket = plan.bucket;
        if symmetric {
            let x_c = x
                .select(1, plan.keep_idx.clone())
                .reshape([1, n * bucket, c]);
            let compact_pos = plan.one_pos.repeat(n);
            let out_c = self
                .block(
                    x_c,
                    p,
                    Some((&format!("{pos_key}/sym/{bucket}"), &compact_pos)),
                    1e-5,
                )
                .reshape([n, bucket, c]);
            return out_c.select(1, plan.restore_idx.clone());
        }
        // Asymmetric mode: full exact K/V over all n*1031 tokens; compact Q, attn.proj, and MLP to n*bucket.
        let x_flat = x.clone().reshape([1, n * 1031, c]);
        let z = self.ops.norm(x_flat, &format!("{p}.norm1"), 1e-5);
        let qkv = self.ops.linear(z, &format!("{p}.attn.qkv"));
        let (q_all, k_all, v_all) =
            self.ops
                .qkv_split_norm_rope(qkv, p, Some((pos_key, frame_pos)));
        let q_c = q_all
            .reshape([6, n, 1031, 64])
            .select(2, plan.keep_idx.clone())
            .reshape([1, 6, n * bucket, 64]);
        let attn = self.ops.attention(q_c, k_all, v_all, 1.0 / 8.0);
        let x_c = x
            .select(1, plan.keep_idx.clone())
            .reshape([1, n * bucket, c]);
        let x_c = self.ops.linear_residual(
            attn,
            &format!("{p}.attn.proj"),
            x_c,
            Some(&format!("{p}.ls1.gamma")),
        );
        let out_c = self.block_mlp(x_c, p, 1e-5).reshape([n, bucket, c]);
        out_c.select(1, plan.restore_idx.clone())
    }

    fn blocks_batched(
        &self,
        x: Tensor<3>,
        p: &str,
        key_prefix: &str,
        pos: &[[usize; 2]],
        batch: usize,
    ) -> Tensor<3> {
        let [b, n, c] = x.dims();
        if b <= batch {
            return self.block(
                x,
                p,
                Some((&format!("{key_prefix}/0/{b}"), &pos[0..b * n])),
                1e-5,
            );
        }
        let mut chunks = Vec::with_capacity(b.div_ceil(batch));
        let mut output = self
            .ops
            .memory_optimizations
            .then(|| Tensor::<3>::empty([b, n, c], self.ops.options()));
        for start in (0..b).step_by(batch) {
            let end = (start + batch).min(b);
            let count = end - start;
            let (slice_x, pos_vec, key) = if count < batch {
                // Pad tail batch to `batch` so CubeCL reuses the already-tuned batch kernel.
                let pad = batch - count;
                let z = Tensor::<3>::zeros([pad, n, c], self.ops.options());
                let mut padded_pos = Vec::with_capacity(batch * n);
                padded_pos.extend_from_slice(&pos[start * n..end * n]);
                padded_pos.resize(batch * n, [0, 0]);
                (
                    Tensor::cat(vec![x.clone().slice([start..end, 0..n, 0..c]), z], 0),
                    padded_pos,
                    format!("{key_prefix}/tail/{start}/{batch}"),
                )
            } else {
                (
                    x.clone().slice([start..end, 0..n, 0..c]),
                    pos[start * n..end * n].to_vec(),
                    format!("{key_prefix}/{start}/{end}"),
                )
            };
            let y = self.block(slice_x, p, Some((&key, &pos_vec)), 1e-5);
            let chunk = if count < batch {
                y.slice([0..count, 0..n, 0..c])
            } else {
                y
            };
            if let Some(out) = output.take() {
                output = Some(out.slice_assign([start..end, 0..n, 0..c], chunk));
            } else {
                chunks.push(chunk);
            }
            self.ops.boundary();
        }
        output.unwrap_or_else(|| Tensor::cat(chunks, 0))
    }

    fn dino(&self, input: Tensor<4>) -> Tensor<3> {
        let p = format!("{A}.patch_embed");
        let b = input.dims()[0];
        let patches = self
            .ops
            .conv(input, &format!("{p}.patch_embed.proj"), 8, 0)
            .reshape([b, 384, 1024])
            .swap_dims(1, 2)
            + self.ops.w::<3>(&format!("{p}.patch_pos"));
        let prefix = self
            .ops
            .w::<3>(&format!("{p}.prefix_tokens"))
            .expand([b, 5, 384]);
        let mut x = Tensor::cat(vec![prefix, patches], 1);
        for i in 0..12 {
            x = self.block(x, &format!("{p}.blocks.{i}"), None, 1e-6);
        }
        let x = self.ops.norm(x, &format!("{p}.norm"), 1e-6);
        Tensor::cat(
            vec![
                x.clone().slice([0..b, 1..4, 0..384]),
                x.slice([0..b, 1..1029, 0..384]),
            ],
            1,
        )
    }

    // Return four [stream, 384, 64, 64] pre-normalized spatial feature stages (on GPU or CPU).
    fn backbone(
        &self,
        streams: &[Packed],
        branch: &str,
        keep_on_device: bool,
        global_bg: Option<&GlobalBgPlan>,
    ) -> StageStore {
        let _timer = self.ops.span("backbone");
        let _branch_timer = self.ops.span(&format!("backbone/{branch}"));
        let n = streams.len();
        crate::progress::message(format!(
            "  [{branch}] running DINO backbone on {n} streams..."
        ));
        let needs_resize = streams.first().is_some_and(|s| s.len() == 3 * 512 * 512);
        let batch_size = self.encoder_batch.max(1);
        let mut dino_chunks = Vec::with_capacity(n.div_ceil(batch_size));
        let mut dino_output = (self.ops.memory_optimizations && n > batch_size)
            .then(|| Tensor::<3>::empty([n, 1031, 384], self.ops.options()));
        for start in (0..n).step_by(batch_size) {
            let end = (start + batch_size).min(n);
            let count = end - start;
            let batch_input = if needs_resize {
                let mut data = Packed::empty(self.ops.dtype, batch_size * 3 * 512 * 512);
                for image in &streams[start..end] {
                    data.extend_range(image, 0..image.len());
                }
                for _ in count..batch_size {
                    data.extend_range(&streams[end - 1], 0..streams[end - 1].len());
                }
                let full = data.into_tensor([batch_size, 3, 512, 512], &self.ops.device);
                self.ops.resize(full, 256, true)
            } else {
                let mut data = Packed::empty(self.ops.dtype, batch_size * 3 * 256 * 256);
                for image in &streams[start..end] {
                    data.extend_range(image, 0..image.len());
                }
                for _ in count..batch_size {
                    data.extend_range(&streams[end - 1], 0..streams[end - 1].len());
                }
                data.into_tensor([batch_size, 3, 256, 256], &self.ops.device)
            };
            let y = self.dino(batch_input);
            let chunk = if count < batch_size {
                y.slice([0..count, 0..1031, 0..384])
            } else {
                y
            };
            if let Some(out) = dino_output.take() {
                dino_output = Some(out.slice_assign([start..end, 0..1031, 0..384], chunk));
            } else {
                dino_chunks.push(chunk);
            }
            self.ops.boundary();
        }
        let mut x = if let Some(out) = dino_output {
            out
        } else if dino_chunks.len() == 1 {
            dino_chunks.pop().unwrap()
        } else {
            Tensor::cat(dino_chunks, 0)
        };
        let one: Vec<[usize; 2]> = (0..1031)
            .map(|i| {
                if i < 7 {
                    [0, 0]
                } else {
                    [(i - 7) / 32 + 1, (i - 7) % 32 + 1]
                }
            })
            .collect();
        let frame_pos = one.repeat(n);
        let light_pos: Vec<_> = one
            .iter()
            .flat_map(|p| std::iter::repeat_n(*p, n))
            .collect();
        let light_batch = if n <= 18 { 1031 } else { 516 };
        let capture_batch = (self.ops.inflight_mib / 4).clamp(1, 18);
        let mut stages = Vec::with_capacity(4);
        for i in 0..4 {
            if self.verbose {
                crate::progress::message(format!(
                    "  [{branch}] alternating-attention stage {}/4 ({n} streams)...",
                    i + 1
                ));
            }
            let frame = self.blocks_batched(
                x,
                &format!("{A}.frame_blocks.{i}"),
                &format!("frame/{n}"),
                &frame_pos,
                batch_size,
            );
            let y = frame.clone().swap_dims(0, 1);
            let y = self.blocks_batched(
                y,
                &format!("{A}.light_axis_1_blocks.{i}"),
                &format!("light/{n}"),
                &light_pos,
                light_batch,
            );
            let light1 = y.swap_dims(0, 1);
            let global = if let Some(plan) = global_bg {
                self.block_global_compact(
                    light1.clone(),
                    &format!("{A}.global_blocks.{i}"),
                    &format!("global/{n}"),
                    &frame_pos,
                    plan,
                    self.ops.global_bg_mode == 2,
                )
            } else {
                self.block(
                    light1.clone().reshape([1, n * 1031, 384]),
                    &format!("{A}.global_blocks.{i}"),
                    Some((&format!("global/{n}"), &frame_pos)),
                    1e-5,
                )
                .reshape([n, 1031, 384])
            };
            let y = global.clone().swap_dims(0, 1);
            let y = self.blocks_batched(
                y,
                &format!("{A}.light_axis_2_blocks.{i}"),
                &format!("light/{n}"),
                &light_pos,
                light_batch,
            );
            x = y.swap_dims(0, 1);
            // Pre-normalize with fusion.norm and reshape to [stream, 384, 64, 64]
            // before capturing to CPU (or retaining on GPU) so fusion receives ready-to-convolve maps.
            let norm_name = format!("{F}.norm");
            if keep_on_device {
                let stage_t = if !self.ops.reference_kernels {
                    self.ops
                        .stage_cat_norm_nchw(&frame, &light1, &global, &x, &norm_name, 0, n)
                } else {
                    let mut spatial_chunks = Vec::with_capacity(n.div_ceil(capture_batch));
                    for f in (0..n).step_by(capture_batch) {
                        let end = (f + capture_batch).min(n);
                        spatial_chunks.push(self.ops.stage_cat_norm_nchw(
                            &frame,
                            &light1,
                            &global,
                            &x,
                            &norm_name,
                            f,
                            end - f,
                        ));
                    }
                    if spatial_chunks.len() == 1 {
                        spatial_chunks.pop().unwrap()
                    } else {
                        Tensor::cat(spatial_chunks, 0)
                    }
                };
                self.ops.boundary();
                stages.push(EitherStage::Device(stage_t));
            } else {
                let mut packed = Packed::empty(self.ops.dtype, n * 384 * 64 * 64);
                for f in (0..n).step_by(capture_batch) {
                    let end = (f + capture_batch).min(n);
                    let spatial = self.ops.stage_cat_norm_nchw(
                        &frame,
                        &light1,
                        &global,
                        &x,
                        &norm_name,
                        f,
                        end - f,
                    );
                    packed.append(self.ops.capture(spatial));
                }
                stages.push(EitherStage::Host(packed));
            }
        }
        if keep_on_device {
            StageStore::Device(
                stages
                    .into_iter()
                    .map(|s| match s {
                        EitherStage::Device(t) => t,
                        EitherStage::Host(_) => unreachable!(),
                    })
                    .collect(),
            )
        } else {
            StageStore::Host(
                stages
                    .into_iter()
                    .map(|s| match s {
                        EitherStage::Host(p) => p,
                        EitherStage::Device(_) => unreachable!(),
                    })
                    .collect(),
            )
        }
    }

    fn residual(&self, x: Tensor<4>, p: &str) -> Tensor<4> {
        let y = self
            .ops
            .conv_leaky_in_out(x.clone(), &format!("{p}.conv1"), 1, 1);
        self.ops.conv_residual(y, &format!("{p}.conv2"), 1, 1, x)
    }

    fn refine(
        &self,
        x: Tensor<4>,
        skip: Option<Tensor<4>>,
        level: usize,
        size: usize,
    ) -> Tensor<4> {
        let p = format!("{F}.scratch.refinenet{level}");
        let x = if let Some(skip) = skip {
            x + self.residual(skip, &format!("{p}.resConfUnit1"))
        } else {
            x
        };
        let x = self.residual(x, &format!("{p}.resConfUnit2"));
        // Commute 1x1 `out_conv` before bilinear `resize` (mathematically identical since
        // bilinear weights sum to 1.0) to execute `out_conv` on 4x fewer pixels in NCHW GEMM.
        let x = self.ops.conv1x1(x, &format!("{p}.out_conv"));
        self.ops.resize(x, size, true)
    }

    fn fusion_streams(&self, stages: &StageStore, streams: &[usize]) -> Tensor<4> {
        let _timer = self.ops.span("fusion");
        let batch = streams.len();
        let stride = 384 * 64 * 64;
        let contiguous = streams.windows(2).all(|s| s[1] == s[0] + 1);
        let indices = (!contiguous && matches!(stages, StageStore::Device(_))).then(|| {
            self.ops
                .indices(streams.iter().map(|&s| s as i64).collect())
        });
        let mut features = Vec::with_capacity(4);
        for layer in 0..4 {
            let x = match stages {
                StageStore::Host(host_stages) => {
                    let data = &host_stages[layer];
                    if contiguous {
                        let off = streams[0] * stride;
                        data.upload_range(
                            off..off + batch * stride,
                            [batch, 384, 64, 64],
                            &self.ops.device,
                        )
                    } else {
                        let mut packed = Packed::empty(self.ops.dtype, batch * stride);
                        for &stream in streams {
                            packed.extend_range(data, stream * stride..(stream + 1) * stride);
                        }
                        packed.into_tensor([batch, 384, 64, 64], &self.ops.device)
                    }
                }
                StageStore::Device(dev_stages) => {
                    let data = &dev_stages[layer];
                    if contiguous {
                        let s0 = streams[0];
                        data.clone().slice([s0..s0 + batch, 0..384, 0..64, 0..64])
                    } else {
                        data.clone().select(0, indices.clone().unwrap())
                    }
                }
            };
            let x = self
                .ops
                .leaky(self.ops.conv1x1(x, &format!("{F}.projects.{layer}.0")));
            let x = self.ops.position(x);
            let x = if layer < 2 {
                let x = self
                    .ops
                    .leaky(self.ops.deconv(x, &format!("{F}.resize_layers.{layer}.0")));
                if layer == 0 {
                    self.ops
                        .leaky(self.ops.deconv(x, &format!("{F}.resize_layers.0.2")))
                } else {
                    x
                }
            } else if layer == 2 {
                self.ops
                    .leaky(self.ops.conv1x1(x, &format!("{F}.resize_layers.2.0")))
            } else {
                self.ops
                    .leaky(self.ops.conv2x2s2(x, &format!("{F}.resize_layers.3.0")))
            };
            features.push(self.ops.conv_leaky(
                x,
                &format!("{F}.scratch.layer{}_rn.0", layer + 1),
                1,
                1,
            ));
        }
        let l4 = features.pop().unwrap();
        let l3 = features.pop().unwrap();
        let l2 = features.pop().unwrap();
        let l1 = features.pop().unwrap();
        let x = self.refine(l4, None, 4, 64);
        let x = self.refine(x, Some(l3), 3, 128);
        let x = self.refine(x, Some(l2), 2, 256);
        let x = if self.ops.fused_resize_conv {
            let x = self.refine(x, Some(l1), 1, 256);
            self.ops
                .conv_upsampled(x, &format!("{F}.scratch.output_conv1"), 512, 2, 1)
        } else {
            let x = self.refine(x, Some(l1), 1, 512);
            self.ops.conv(x, &format!("{F}.scratch.output_conv1"), 2, 1)
        };
        self.ops.position(x)
    }

    fn inverse(&self, bands: Vec<Tensor<4>>) -> Tensor<4> {
        let weight = self
            .ops
            .constant_as("haar/inverse".into(), self.ops.dtype, || {
                (0..256)
                    .flat_map(|_| {
                        [
                            0.5, 0.5, 0.5, 0.5, 0.5, 0.5, -0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5,
                            -0.5, -0.5, 0.5,
                        ]
                    })
                    .collect()
            });
        let x = Tensor::stack::<5>(bands, 2).reshape([1, 1024, 256, 256]);
        module::conv_transpose2d(
            x,
            weight.reshape([1024, 1, 2, 2]),
            None,
            ConvTransposeOptions::new([2; 2], [0; 2], [0; 2], [1; 2], 256),
        )
    }

    fn smooth(&self, x: Tensor<4>) -> Tensor<4> {
        let weight = self
            .ops
            .constant_as("gaussian/21".into(), self.ops.dtype, || {
                let mut g = Vec::new();
                for y in -10..=10 {
                    for x in -10..=10 {
                        g.push((-0.5 * ((y * y + x * x) as f32)).exp());
                    }
                }
                let sum: f32 = g.iter().sum();
                for v in &mut g {
                    *v /= sum;
                }
                g.repeat(256)
            })
            .reshape([256, 1, 21, 21]);
        module::conv2d(
            x,
            weight,
            None,
            ConvOptions::new([1; 2], [10; 2], [1; 2], 256),
        )
    }

    fn smooth_nhwc_fast(
        &self,
        b01: Tensor<4>,
        b23: Tensor<4>,
        canonical_small: Tensor<4>,
        foreground: Option<Tensor<1>>,
    ) -> (Tensor<4>, bool) {
        let _timer = self.ops.span("smooth");
        if !self.ops.reference_kernels {
            let weights_1d = self.ops.constant("gaussian/1d/21".into(), || {
                let mut g = Vec::with_capacity(21);
                for d in -10..=10 {
                    g.push((-0.5 * ((d * d) as f32)).exp());
                }
                let sum: f32 = g.iter().sum();
                for v in &mut g {
                    *v /= sum;
                }
                g
            });
            if let Some(combined) = crate::geometry::inverse_haar_add_pair(
                b01.clone(),
                b23.clone(),
                canonical_small.clone(),
            ) {
                let compact = foreground.is_some();
                if let Some(nhwc) = crate::geometry::smooth_nhwc(
                    combined,
                    weights_1d,
                    self.ops.memory_optimizations,
                    foreground,
                ) {
                    return (nhwc, compact);
                }
            }
        }
        let bands = vec![
            b01.clone().slice([0..1, 0..256, 0..256, 0..256]),
            b01.slice([1..2, 0..256, 0..256, 0..256]),
            b23.clone().slice([0..1, 0..256, 0..256, 0..256]),
            b23.slice([1..2, 0..256, 0..256, 0..256]),
        ];
        let canonical = self.ops.resize(canonical_small, 512, true);
        let x = self.inverse(bands);
        let x = self.smooth(x + canonical);
        (x.permute([0, 2, 3, 1]), false)
    }

    pub fn encode(&self, images: &[Packed], foreground: &[usize]) -> EncodedFeatures {
        let _timer = self.ops.span("encoder");
        let n_lights = images.len();
        let elem_bytes = if self.ops.dtype == FloatDType::F32 { 4 } else { 2 };
        let fg_feature_bytes = foreground.len() * n_lights * 256 * elem_bytes;
        let can_resident = self.ops.device_resident
            && n_lights <= 32
            && fg_feature_bytes <= 1600 * 1024 * 1024
            && foreground.len() < 512 * 512
            && !self.ops.reference_kernels;
        let (sparse_map, sparse_output_pixels) = if !self.ops.reference_kernels
            && self.ops.memory_optimizations
            && !foreground.is_empty()
            && foreground.len() < 512 * 512
        {
            let tiles = if self.ops.winograd_convolutions {
                build_sparse_tile_map(foreground, &self.ops.device)
            } else {
                std::collections::HashMap::new()
            };
            let out_px = if self.ops.direct_convolutions && self.ops.fused_resize_conv {
                build_sparse_output_pixels(foreground, &self.ops.device)
            } else {
                None
            };
            (tiles, out_px)
        } else {
            (std::collections::HashMap::new(), None)
        };
        let global_bg = if self.ops.global_bg_mode != 0
            && !self.ops.reference_kernels
            && !foreground.is_empty()
            && foreground.len() < 512 * 512
        {
            build_global_bg_plan(foreground, self.ops.global_bg_halo, &self.ops)
        } else {
            None
        };
        let stages = self.backbone(images, "canonical", can_resident, global_bg.as_ref());
        self.ops.set_sparse_tiles(sparse_map, sparse_output_pixels);
        crate::progress::message(format!(
            "  [canonical] running multi-scale fusion ({n_lights} lights)..."
        ));
        let f_batch = self.ops.fusion_batch.max(1);
        let c_stride = 256 * 256 * 256;
        let mut canonical_gpu_chunks: Vec<Tensor<4>> = Vec::new();
        let mut canonical_256 = if can_resident {
            Packed::empty(self.ops.dtype, 0)
        } else {
            Packed::empty(self.ops.dtype, n_lights * c_stride)
        };
        for start in (0..n_lights).step_by(f_batch) {
            let _light_timer = self.ops.span("canonical/fusion_and_readback");
            let end = (start + f_batch).min(n_lights);
            let streams: Vec<usize> = (start..end).collect();
            let fused = self.fusion_streams(&stages, &streams);
            if can_resident {
                self.ops.boundary();
                canonical_gpu_chunks.push(fused);
            } else {
                canonical_256.append(self.ops.capture(fused));
            }
        }
        let canonical_gpu = if can_resident {
            Some(if canonical_gpu_chunks.len() == 1 {
                canonical_gpu_chunks.pop().unwrap()
            } else {
                Tensor::cat(canonical_gpu_chunks, 0)
            })
        } else {
            None
        };
        drop(stages);
        let wavelet_timer = self.ops.span("wavelet/cpu_transform");
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(n_lights.max(1));
        let chunk_size = n_lights.div_ceil(workers);
        let mut wavelets = Vec::with_capacity(n_lights * 4);
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk in images.chunks(chunk_size) {
                handles.push(s.spawn(move || chunk.iter().flat_map(wavelet).collect::<Vec<_>>()));
            }
            for h in handles {
                wavelets.extend(h.join().expect("wavelet worker panicked"));
            }
        });
        drop(wavelet_timer);
        let stages = self.backbone(
            &wavelets,
            "wavelet",
            can_resident && n_lights <= 12,
            global_bg.as_ref(),
        );
        drop(wavelets);
        crate::progress::message(format!(
            "  [wavelet] running fusion, inverse Haar & Gaussian smoothing ({n_lights} lights)..."
        ));
        let compact = self.ops.memory_optimizations && foreground.len() < 512 * 512;
        let indices = compact.then(|| {
            self.ops
                .indices(foreground.iter().map(|&i| i as i64).collect())
        });
        let gaussian_indices = (compact && !self.ops.reference_kernels).then(|| {
            crate::host::upload(
                foreground.iter().map(|&i| i as f32).collect(),
                [foreground.len()],
                &self.ops.device,
                FloatDType::F32,
            )
        });
        let lights_per_fusion = if self.ops.fusion_batch >= 8 {
            (self.ops.fusion_batch / 4).max(1)
        } else {
            1
        };
        let mut device_lights: Vec<Tensor<3>> = if can_resident {
            Vec::with_capacity(n_lights)
        } else {
            Vec::new()
        };
        let mut result = if can_resident {
            Vec::new()
        } else {
            Vec::with_capacity(n_lights)
        };
        for start_l in (0..n_lights).step_by(lights_per_fusion) {
            let end_l = (start_l + lights_per_fusion).min(n_lights);
            let group_lights = end_l - start_l;
            let fused_group = if group_lights > 1 || self.ops.wide_wavelet_fusion {
                let band_streams: Vec<usize> = (start_l * 4..end_l * 4).collect();
                Some(self.fusion_streams(&stages, &band_streams))
            } else {
                None
            };
            for (local_l, f) in (start_l..end_l).enumerate() {
                let _light_timer = self.ops.span("wavelet/fusion_smooth_and_readback");
                let (b01, b23) = if let Some(all) = &fused_group {
                    let base = local_l * 4;
                    (
                        all.clone().slice([base..base + 2, 0..256, 0..256, 0..256]),
                        all.clone().slice([base + 2..base + 4, 0..256, 0..256, 0..256]),
                    )
                } else {
                    (
                        self.fusion_streams(&stages, &[f * 4, f * 4 + 1]),
                        self.fusion_streams(&stages, &[f * 4 + 2, f * 4 + 3]),
                    )
                };
                let canonical_small = if let Some(can_all) = &canonical_gpu {
                    can_all.clone().slice([f..f + 1, 0..256, 0..256, 0..256])
                } else {
                    let can_off = f * c_stride;
                    canonical_256.upload_range(
                        can_off..can_off + c_stride,
                        [1, 256, 256, 256],
                        &self.ops.device,
                    )
                };
                let (nhwc, already_compact) =
                    self.smooth_nhwc_fast(b01, b23, canonical_small, gaussian_indices.clone());
                if can_resident && already_compact {
                    device_lights.push(nhwc.reshape([foreground.len(), 1, 256]));
                    self.ops.boundary();
                } else if already_compact {
                    result.push(self.ops.capture(nhwc));
                } else if let Some(indices) = &indices {
                    let _gather_timer = self.ops.span("foreground/gather_and_readback");
                    let dense = nhwc.reshape([512 * 512, 256]);
                    let mut packed = Packed::empty(self.ops.dtype, foreground.len() * 256);
                    let chunk = 8 * 1024 * 1024 / (256 * elem_bytes);
                    for start in (0..foreground.len()).step_by(chunk) {
                        let end = (start + chunk).min(foreground.len());
                        let selected = dense.clone().select(0, indices.clone().slice([start..end]));
                        packed.append(self.ops.capture(selected));
                    }
                    result.push(packed);
                } else {
                    result.push(self.ops.capture(nhwc));
                }
            }
        }
        self.ops.clear_sparse_tiles();
        if can_resident && device_lights.len() == n_lights {
            drop(stages);
            drop(canonical_gpu);
            EncodedFeatures::Device(Tensor::cat(device_lights, 1))
        } else {
            EncodedFeatures::Host(result)
        }
    }

    fn mab_self(&self, x: Tensor<3>, p: &str, normal: bool, valid_m: usize) -> Tensor<3> {
        if self.ops.has(&format!("{p}.fc_qkv.weight")) {
            let [b, n, _] = x.dims();
            let qkv = self.ops.linear(x, &format!("{p}.fc_qkv"));
            let c = qkv.dims()[2] / 3;
            let d = c / 8;
            let q = qkv.clone().slice([0..b, 0..n, 0..c]);
            let kv = qkv.slice([0..b, 0..n, c..3 * c]);
            let o = self.ops.mab_attention(
                q,
                kv,
                8,
                1.0 / (if normal { c } else { d } as f64).sqrt(),
                valid_m,
            );
            let z = if self.ops.has(&format!("{p}.ln1.weight")) {
                self.ops.norm(o.clone(), &format!("{p}.ln1"), 1e-5)
            } else {
                o.clone()
            };
            let z = self.ops.linear_gelu(z, &format!("{p}.fc_o1"));
            return self.ops.linear_residual(z, &format!("{p}.fc_o2"), o, None);
        }
        self.mab(x.clone(), x, p, normal, valid_m)
    }

    fn mab(&self, x: Tensor<3>, y: Tensor<3>, p: &str, normal: bool, valid_m: usize) -> Tensor<3> {
        let [b, n, _] = x.dims();
        let x = if self.ops.has(&format!("{p}.ln0.weight")) {
            self.ops.norm(x, &format!("{p}.ln0"), 1e-5)
        } else {
            x
        };
        let q = if p == "glc_aggregation.aggregation.dec.0.mab"
            && self.ops.has("glc_aggregation.aggregation.dec.0.S_q")
        {
            self.ops
                .w::<3>("glc_aggregation.aggregation.dec.0.S_q")
                .expand([b, n, 384])
        } else {
            self.ops.linear(x, &format!("{p}.fc_q"))
        };
        let c = q.dims()[2];
        let d = c / 8;
        let kv = self.ops.linear(y, &format!("{p}.fc_kv"));
        let o = self.ops.mab_attention(
            q,
            kv,
            8,
            1.0 / (if normal { c } else { d } as f64).sqrt(),
            valid_m,
        );
        let z = if self.ops.has(&format!("{p}.ln1.weight")) {
            self.ops.norm(o.clone(), &format!("{p}.ln1"), 1e-5)
        } else {
            o.clone()
        };
        let z = self.ops.linear_gelu(z, &format!("{p}.fc_o1"));
        self.ops.linear_residual(z, &format!("{p}.fc_o2"), o, None)
    }

    #[allow(dead_code)]
    pub fn decode(&self, rgb: Tensor<3>, features: Tensor<3>, pixels: usize) -> Predictions {
        self.decode_groups(rgb, features, 1, pixels)
    }

    pub fn decode_groups(
        &self,
        rgb: Tensor<3>,
        features: Tensor<3>,
        group_count: usize,
        valid_pixels: usize,
    ) -> Predictions {
        let _timer = self.ops.span("decoder");
        let [uploaded_rows, n_lights, _] = rgb.dims();
        // Pad pixel count up to a multiple of 64 (e.g. 2031/2032 -> 2048) so all pixel batches
        // share one 64-aligned GEMM shape, while `regressor.comm.enc` masks `valid_m = valid_pixels`.
        let pad_pixels = valid_pixels.div_ceil(64) * 64;
        let expected_rows = group_count * pad_pixels;
        let (rgb, features) = if expected_rows > uploaded_rows {
            if group_count == 1 {
                let zr = Tensor::<3>::zeros(
                    [expected_rows - uploaded_rows, n_lights, 3],
                    self.ops.options(),
                );
                let zf = Tensor::<3>::zeros(
                    [expected_rows - uploaded_rows, n_lights, 256],
                    self.ops.options(),
                );
                (
                    Tensor::cat(vec![rgb, zr], 0),
                    Tensor::cat(vec![features, zf], 0),
                )
            } else {
                let zr = Tensor::<4>::zeros(
                    [group_count, pad_pixels - valid_pixels, n_lights, 3],
                    self.ops.options(),
                );
                let zf = Tensor::<4>::zeros(
                    [group_count, pad_pixels - valid_pixels, n_lights, 256],
                    self.ops.options(),
                );
                (
                    Tensor::cat(
                        vec![rgb.reshape([group_count, valid_pixels, n_lights, 3]), zr],
                        1,
                    )
                    .reshape([expected_rows, n_lights, 3]),
                    Tensor::cat(
                        vec![
                            features.reshape([group_count, valid_pixels, n_lights, 256]),
                            zf,
                        ],
                        1,
                    )
                    .reshape([expected_rows, n_lights, 256]),
                )
            }
        } else {
            (rgb, features)
        };
        let rgb = self.ops.linear(
            self.ops.linear_leaky(rgb, "img_embedding.0"),
            "img_embedding.2",
        );
        let mut x = rgb.clone() + features;
        for i in 0..2 {
            x = self.mab_self(
                x,
                &format!("glc_upsample.comm.enc.{i}.mab"),
                true,
                n_lights,
            );
        }
        x = rgb + x;
        for i in 0..3 {
            x = self.mab_self(
                x,
                &format!("glc_aggregation.aggregation.enc.{i}.mab"),
                true,
                n_lights,
            );
        }
        let seed = self
            .ops
            .w::<3>("glc_aggregation.aggregation.dec.0.S")
            .expand([expected_rows, 1, 384]);
        x = self
            .mab(
                seed,
                x,
                "glc_aggregation.aggregation.dec.0.mab",
                true,
                n_lights,
            )
            .reshape([group_count, pad_pixels, 384]);
        for i in 0..2 {
            x = self.mab_self(
                x,
                &format!("regressor.comm.enc.{i}.mab"),
                false,
                valid_pixels,
            );
        }
        let packed_hidden = if self.pbr && self.ops.packed_pbr_heads {
            Some(
                self.ops
                    .linear_relu(x.clone(), "regressor.prediction_packed"),
            )
        } else {
            None
        };
        if self.ops.fused_pbr_projection && !self.ops.reference_kernels {
            if let Some(hidden) = &packed_hidden {
                if let Some(tensor) = crate::pbr_projection::forward(
                    hidden.clone(),
                    self.ops.w("regressor.prediction_packed.output_weight"),
                    self.ops.w("regressor.prediction_packed.output_bias"),
                ) {
                    let tensor = if pad_pixels > valid_pixels {
                        tensor.slice([0..group_count, 0..valid_pixels, 0..8])
                    } else {
                        tensor
                    };
                    return Predictions {
                        tensor,
                        maps: vec![
                            ("normal".into(), 3),
                            ("diffuse".into(), 3),
                            ("roughness".into(), 1),
                            ("metallic".into(), 1),
                        ],
                    };
                }
            }
        }
        let mut out: Vec<(String, Tensor<3>)> = Vec::with_capacity(if self.pbr { 4 } else { 1 });
        for (head_index, (head, name)) in [
            ("normal", "normal"),
            ("base", "diffuse"),
            ("rough", "roughness"),
            ("metal", "metallic"),
        ]
        .into_iter()
        .enumerate()
        {
            if head != "normal" && !self.pbr {
                continue;
            }
            let p = format!("regressor.prediction_{head}");
            let y = if let Some(hidden) = &packed_hidden {
                hidden
                    .clone()
                    .slice([0..group_count, 0..pad_pixels, head_index * 192..(head_index + 1) * 192])
            } else {
                self.ops
                    .linear_relu(x.clone(), &format!("{p}.regression.0"))
            };
            let mut y = self
                .ops
                .linear(y, &format!("{p}.out_layer"))
                .cast(FloatDType::F32);
            if head == "normal" {
                let norm = y.clone().square().sum_dim(2).sqrt().clamp_min(1e-12);
                y = y / norm;
            }
            if pad_pixels > valid_pixels {
                let ch = y.dims()[2];
                y = y.slice([0..group_count, 0..valid_pixels, 0..ch]);
            }
            out.push((name.into(), y));
        }
        let maps = out
            .iter()
            .map(|(name, t)| (name.clone(), t.dims()[2]))
            .collect();
        let mut tensors: Vec<_> = out.into_iter().map(|(_, t)| t).collect();
        let tensor = if tensors.len() == 1 {
            tensors.pop().unwrap()
        } else {
            Tensor::cat(tensors, 2)
        };
        Predictions { tensor, maps }
    }
}

enum EitherStage {
    Host(Packed),
    Device(Tensor<4>),
}

struct GlobalBgPlan {
    bucket: usize,
    keep_idx: Tensor<1, burn::tensor::Int>,
    restore_idx: Tensor<1, burn::tensor::Int>,
    one_pos: Vec<[usize; 2]>,
}

/// Build a per-stream token compaction plan for `global_blocks.{0..3}`:
/// keeps the 7 prefix tokens, all foreground DINO patches dilated by `halo`, plus
/// spatially-strided background representative patches up to a 128-aligned `bucket <= 768`.
/// Every un-queried background patch restores from its nearest 2D spatial background representative.
fn build_global_bg_plan(foreground: &[usize], halo: usize, ops: &Ops) -> Option<GlobalBgPlan> {
    let grid = 32usize;
    let r = halo as isize;
    let mut base = vec![false; grid * grid];
    for &px in foreground {
        let py = (px / 512) >> 4;
        let pxx = (px % 512) >> 4;
        base[py * grid + pxx] = true;
    }
    let mut keep_patch = vec![false; grid * grid];
    for y in 0..grid {
        for x in 0..grid {
            let mut hit = false;
            let y0 = (y as isize - r).max(0) as usize;
            let y1 = (y as isize + r).min((grid - 1) as isize) as usize;
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = (x as isize + r).min((grid - 1) as isize) as usize;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if base[yy * grid + xx] {
                        hit = true;
                        break;
                    }
                }
                if hit {
                    break;
                }
            }
            keep_patch[y * grid + x] = hit;
        }
    }
    let fg_count = keep_patch.iter().filter(|&&v| v).count();
    let min_bg_reps = 16usize.min(grid * grid - fg_count);
    let needed = 7 + fg_count + min_bg_reps;
    let bucket = needed.div_ceil(128) * 128;
    if bucket > 768 {
        return None;
    }
    let mut keep_tokens: Vec<usize> = Vec::with_capacity(bucket);
    for t in 0..7 {
        keep_tokens.push(t);
    }
    let mut bg_candidates: Vec<usize> = Vec::new();
    for p in 0..(grid * grid) {
        if keep_patch[p] {
            keep_tokens.push(7 + p);
        } else {
            bg_candidates.push(p);
        }
    }
    let bg_slots = bucket - keep_tokens.len();
    let mut bg_rep_patches: Vec<(usize, usize)> = Vec::with_capacity(bg_slots);
    if bg_slots > 0 && !bg_candidates.is_empty() {
        let total_bg = bg_candidates.len();
        let take = bg_slots.min(total_bg);
        for k in 0..take {
            let idx = (k * total_bg + total_bg / 2) / take;
            let p = bg_candidates[idx.min(total_bg - 1)];
            let slot = keep_tokens.len();
            keep_tokens.push(7 + p);
            bg_rep_patches.push((p, slot));
        }
    }
    if keep_tokens.len() != bucket {
        return None;
    }
    let mut tok_to_slot = vec![usize::MAX; 1031];
    let mut one_pos = Vec::with_capacity(bucket);
    for (slot, &tok) in keep_tokens.iter().enumerate() {
        tok_to_slot[tok] = slot;
        if tok < 7 {
            one_pos.push([0, 0]);
        } else {
            let p = tok - 7;
            one_pos.push([p / grid + 1, p % grid + 1]);
        }
    }
    let mut restore: Vec<i64> = Vec::with_capacity(1031);
    for tok in 0..1031 {
        if tok_to_slot[tok] != usize::MAX {
            restore.push(tok_to_slot[tok] as i64);
        } else {
            let p = tok - 7;
            let py = (p / grid) as isize;
            let px = (p % grid) as isize;
            let mut best_slot = 0usize;
            let mut best_dist = isize::MAX;
            for &(rp, rslot) in &bg_rep_patches {
                let dy = py - (rp / grid) as isize;
                let dx = px - (rp % grid) as isize;
                let d2 = dy * dy + dx * dx;
                if d2 < best_dist {
                    best_dist = d2;
                    best_slot = rslot;
                }
            }
            restore.push(best_slot as i64);
        }
    }
    let keep_idx = ops.indices(keep_tokens.into_iter().map(|t| t as i64).collect());
    let restore_idx = ops.indices(restore);
    Some(GlobalBgPlan {
        bucket,
        keep_idx,
        restore_idx,
        one_pos,
    })
}

/// Build active 2x2 Winograd tile index tensors for resolutions `256` (`128x128` tiles)
/// and `128` (`64x64` tiles), dilated by `r_tiles = 6` to preserve exact receptive-field
/// outputs for every foreground pixel through all downstream fusion + 21x21 Gaussian layers.
fn build_sparse_tile_map(
    foreground: &[usize],
    device: &burn::tensor::Device,
) -> std::collections::HashMap<usize, Tensor<1>> {
    use burn::tensor::{FloatDType, TensorCreationOptions, TensorData};
    let mut map = std::collections::HashMap::new();
    for &(res, shift, r_tiles) in &[(256usize, 2usize, 6isize), (128usize, 3usize, 6isize)] {
        let grid = res / 2;
        let mut base = vec![false; grid * grid];
        for &px in foreground {
            let ty = (px / 512) >> shift;
            let tx = (px % 512) >> shift;
            base[ty * grid + tx] = true;
        }
        // Separable 1D horizontal + vertical dilation in O(grid^2).
        let mut horiz = vec![false; grid * grid];
        for y in 0..grid {
            let row = y * grid;
            let mut active = 0isize;
            for x in 0..=(r_tiles as usize).min(grid - 1) {
                if base[row + x] {
                    active += 1;
                }
            }
            for x in 0..grid {
                horiz[row + x] = active > 0;
                let rem = x as isize - r_tiles;
                if rem >= 0 && base[row + rem as usize] {
                    active -= 1;
                }
                let add = x as isize + r_tiles + 1;
                if add < grid as isize && base[row + add as usize] {
                    active += 1;
                }
            }
        }
        let mut indices: Vec<f32> = Vec::new();
        for x in 0..grid {
            let mut active = 0isize;
            for y in 0..=(r_tiles as usize).min(grid - 1) {
                if horiz[y * grid + x] {
                    active += 1;
                }
            }
            for y in 0..grid {
                if active > 0 {
                    indices.push((y * grid + x) as f32);
                }
                let rem = y as isize - r_tiles;
                if rem >= 0 && horiz[rem as usize * grid + x] {
                    active -= 1;
                }
                let add = y as isize + r_tiles + 1;
                if add < grid as isize && horiz[add as usize * grid + x] {
                    active += 1;
                }
            }
        }
        // Sort into row-major spatial order for coalesced global memory reads/writes.
        indices.sort_by(|a, b| a.total_cmp(b));
        if !indices.is_empty() && indices.len() * 10 <= 8 * grid * grid {
            let len = indices.len();
            let t = Tensor::<1>::from_data(
                TensorData::new(indices, [len]),
                TensorCreationOptions::new(device.clone()).with_dtype(FloatDType::F32.into()),
            );
            map.insert(res, t);
        }
    }
    map
}

/// Build active `256x256` output pixel indices for `output_conv1` (`conv_upsampled`),
/// dilated by `r_px = 7` pixels (exact receptive field of 21x21 Gaussian at 512x512 plus
/// bilinear canonical upsampling is 6 pixels at 256x256; 7 adds 1 pixel of safety margin).
fn build_sparse_output_pixels(
    foreground: &[usize],
    device: &burn::tensor::Device,
) -> Option<Tensor<1>> {
    use burn::tensor::{FloatDType, TensorCreationOptions, TensorData};
    let grid = 256usize;
    let r_px = 7isize;
    let mut base = vec![false; grid * grid];
    for &px in foreground {
        let py = (px / 512) >> 1;
        let pxx = (px % 512) >> 1;
        base[py * grid + pxx] = true;
    }
    let mut horiz = vec![false; grid * grid];
    for y in 0..grid {
        let row = y * grid;
        let mut active = 0isize;
        for x in 0..=(r_px as usize).min(grid - 1) {
            if base[row + x] {
                active += 1;
            }
        }
        for x in 0..grid {
            horiz[row + x] = active > 0;
            let rem = x as isize - r_px;
            if rem >= 0 && base[row + rem as usize] {
                active -= 1;
            }
            let add = x as isize + r_px + 1;
            if add < grid as isize && base[row + add as usize] {
                active += 1;
            }
        }
    }
    let mut indices: Vec<f32> = Vec::new();
    for x in 0..grid {
        let mut active = 0isize;
        for y in 0..=(r_px as usize).min(grid - 1) {
            if horiz[y * grid + x] {
                active += 1;
            }
        }
        for y in 0..grid {
            if active > 0 {
                indices.push((y * grid + x) as f32);
            }
            let rem = y as isize - r_px;
            if rem >= 0 && horiz[rem as usize * grid + x] {
                active -= 1;
            }
            let add = y as isize + r_px + 1;
            if add < grid as isize && horiz[add as usize * grid + x] {
                active += 1;
            }
        }
    }
    indices.sort_by(|a, b| a.total_cmp(b));
    if !indices.is_empty() && indices.len() * 10 <= 8 * grid * grid {
        let len = indices.len();
        Some(Tensor::<1>::from_data(
            TensorData::new(indices, [len]),
            TensorCreationOptions::new(device.clone()).with_dtype(FloatDType::F32.into()),
        ))
    } else {
        None
    }
}

// Haar signs follow PyWavelets db1: LL, high-Y/low-X, low-Y/high-X, HH.
fn wavelet(x: &Packed) -> Vec<Packed> {
    let len = 3 * 256 * 256;
    match x {
        Packed::F16(src) => {
            let mut b0 = vec![half::f16::ZERO; len];
            let mut b1 = vec![half::f16::ZERO; len];
            let mut b2 = vec![half::f16::ZERO; len];
            let mut b3 = vec![half::f16::ZERO; len];
            for c in 0..3 {
                for y in 0..256 {
                    let row = (c * 512 + 2 * y) * 512;
                    let dst = (c * 256 + y) * 256;
                    for xx in 0..256 {
                        let i = row + 2 * xx;
                        let a = src[i].to_f32();
                        let b = src[i + 1].to_f32();
                        let cc = src[i + 512].to_f32();
                        let d = src[i + 513].to_f32();
                        let j = dst + xx;
                        b0[j] = half::f16::from_f32((a + b + cc + d) * 0.5);
                        b1[j] = half::f16::from_f32((a + b - cc - d) * 0.5);
                        b2[j] = half::f16::from_f32((a - b + cc - d) * 0.5);
                        b3[j] = half::f16::from_f32((a - b - cc + d) * 0.5);
                    }
                }
            }
            vec![
                Packed::F16(b0),
                Packed::F16(b1),
                Packed::F16(b2),
                Packed::F16(b3),
            ]
        }
        Packed::BF16(src) => {
            let mut b0 = vec![half::bf16::ZERO; len];
            let mut b1 = vec![half::bf16::ZERO; len];
            let mut b2 = vec![half::bf16::ZERO; len];
            let mut b3 = vec![half::bf16::ZERO; len];
            for c in 0..3 {
                for y in 0..256 {
                    let row = (c * 512 + 2 * y) * 512;
                    let dst = (c * 256 + y) * 256;
                    for xx in 0..256 {
                        let i = row + 2 * xx;
                        let a = src[i].to_f32();
                        let b = src[i + 1].to_f32();
                        let cc = src[i + 512].to_f32();
                        let d = src[i + 513].to_f32();
                        let j = dst + xx;
                        b0[j] = half::bf16::from_f32((a + b + cc + d) * 0.5);
                        b1[j] = half::bf16::from_f32((a + b - cc - d) * 0.5);
                        b2[j] = half::bf16::from_f32((a - b + cc - d) * 0.5);
                        b3[j] = half::bf16::from_f32((a - b - cc + d) * 0.5);
                    }
                }
            }
            vec![
                Packed::BF16(b0),
                Packed::BF16(b1),
                Packed::BF16(b2),
                Packed::BF16(b3),
            ]
        }
        Packed::F32(src) => {
            let mut b0 = vec![0.0f32; len];
            let mut b1 = vec![0.0f32; len];
            let mut b2 = vec![0.0f32; len];
            let mut b3 = vec![0.0f32; len];
            for c in 0..3 {
                for y in 0..256 {
                    let row = (c * 512 + 2 * y) * 512;
                    let dst = (c * 256 + y) * 256;
                    for xx in 0..256 {
                        let i = row + 2 * xx;
                        let a = src[i];
                        let b = src[i + 1];
                        let cc = src[i + 512];
                        let d = src[i + 513];
                        let j = dst + xx;
                        b0[j] = (a + b + cc + d) * 0.5;
                        b1[j] = (a + b - cc - d) * 0.5;
                        b2[j] = (a - b + cc - d) * 0.5;
                        b3[j] = (a - b - cc + d) * 0.5;
                    }
                }
            }
            vec![
                Packed::F32(b0),
                Packed::F32(b1),
                Packed::F32(b2),
                Packed::F32(b3),
            ]
        }
    }
}
