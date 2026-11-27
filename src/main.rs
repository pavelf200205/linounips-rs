mod conv_gemm;
mod fast_attention;
mod fast_norm;
mod flash_attention;
mod geometry;
mod host;
mod input;
mod kernel_cache;
mod native_linear;
mod network;
mod ops;
mod output;
mod packed_attention;
mod pbr_projection;
mod progress;
mod schema;
mod winograd;
use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, DeviceKind, FloatDType, Tensor};
use clap::{Parser, Subcommand, ValueEnum};
use host::{gather_foreground_rgb, gather_samples, read};
use input::{Input, Rng};
use network::EncodedFeatures;
use output::Map;
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Mode {
    Standard,
    Pbr,
}
#[derive(Parser)]
#[command(about="LINO-UniPS normal and PBR inference with Burn",version=env!("LINO_REVISION"))]
struct Cli {
    #[command(subcommand)]
    command: Command,
    #[arg(long,global=true,default_value="auto",value_parser=["auto","cuda","vulkan","dx12","metal"])]
    api: String,
    /// CUDA device index when using `--api cuda` or `--api auto` on NVIDIA GPUs.
    #[arg(long, global = true, default_value_t = 0)]
    cuda_device: usize,
    #[arg(long, global = true)]
    cpu: bool,
    #[arg(long, global = true, conflicts_with = "cpu")]
    integrated: bool,
    /// Force conservative low-VRAM memory settings even on discrete GPUs.
    #[arg(long, global = true)]
    low_vram: bool,
    /// Disable device-resident feature/decoder staging for A/B comparison.
    #[arg(long, global = true)]
    host_staging: bool,
    /// Disable multi-tile long-sequence FlashAttention configs for A/B comparison.
    #[arg(long, global = true)]
    legacy_flash_tiles: bool,
    #[arg(long,global=true,default_value="auto",value_parser=["auto","bf16","fp16","fp32"])]
    precision: String,
    /// Independent per-image encoder batch; global attention always sees every light.
    #[arg(long, global = true)]
    encoder_batch: Option<usize>,
    /// Semantic pixel sampling group size. Changing this may change predictions.
    #[arg(long, global = true, default_value_t = 2048)]
    pixel_batch: usize,
    /// Number of pixel groups decoded together per GPU submission.
    #[arg(long, global = true)]
    decoder_group_batch: Option<usize>,
    /// Number of streams fused together per multi-scale fusion call.
    #[arg(long, global = true)]
    fusion_batch: Option<usize>,
    /// GEMM score-temporary budget in MiB.
    #[arg(long, global = true, default_value_t = 64)]
    score_budget_mib: usize,
    /// Estimated queued temporary-work budget; live model/features are separate.
    #[arg(long, global = true, default_value_t = 64)]
    inflight_mib: usize,
    /// Use the tensor-operation fallbacks for attention, geometry and LayerNorm.
    #[arg(long, global = true)]
    reference_kernels: bool,
    /// Restore previous feature storage, Gaussian writes and intermediate allocations for A/B validation.
    #[arg(long, global = true)]
    legacy_memory_path: bool,
    /// Synchronize timed operations for diagnosis; perturbs throughput.
    #[arg(long, global = true)]
    profile_sync: bool,
    /// Enable GEMM convolution, fused resize/convolution, and flash attention experiments.
    #[arg(long, global = true)]
    experimental_fast: bool,
    #[arg(long, global = true)]
    gemm_convolutions: bool,
    #[arg(long, global = true)]
    fused_resize_conv: bool,
    #[arg(long, global = true)]
    flash_attention: bool,
    /// Restore the original Burn convolution route.
    #[arg(long, global = true)]
    burn_convolutions: bool,
    #[arg(long, global = true)]
    no_fused_resize_conv: bool,
    /// Exclude flash from the experimental preset.
    #[arg(
        long = "no-flash-attention",
        alias = "no-experimental-flash",
        global = true,
        conflicts_with = "flash_attention"
    )]
    no_experimental_flash: bool,
    /// Restore the measured 38-second preset's dispatch and separate activation paths.
    #[arg(long, global = true)]
    legacy_fast_path: bool,
    /// Restore high-level pack/GEMM/scatter and per-chunk completion waits.
    #[arg(long, global = true)]
    legacy_conv_dispatch: bool,
    #[arg(long, global = true)]
    separate_conv_activation: bool,
    /// Maximum direct-convolution layers queued at once; 0 uses stream-ordered flush only.
    #[arg(long, global = true)]
    conv_layer_window: Option<usize>,
    /// Try F(2x2,3x3) Winograd on stride-1 convolutions; changes transform-domain rounding.
    #[arg(long, global = true)]
    winograd_convolutions: bool,
    /// Disable the default Winograd route.
    #[arg(long, global = true)]
    no_winograd: bool,
    /// Restore all decoder/projection paths from the previous upgrade.
    #[arg(long, global = true)]
    legacy_decoder: bool,
    #[arg(long, global = true)]
    legacy_linears: bool,
    #[arg(long, global = true)]
    legacy_packed_attention: bool,
    #[arg(long, global = true)]
    legacy_pbr_heads: bool,
    #[arg(long, global = true)]
    separate_pbr_projection: bool,
    #[arg(long, global = true)]
    legacy_device_padding: bool,
    /// Disable cross-process shader and tuning persistence.
    #[arg(long, global = true)]
    no_kernel_cache: bool,
    #[arg(long, global = true)]
    kernel_cache_dir: Option<PathBuf>,
    /// Fuse all four wavelet streams together (higher live activation memory).
    #[arg(long, global = true)]
    wide_wavelet_fusion: bool,
    /// Per-chunk packed convolution workspace, not total VRAM.
    #[arg(long, global = true)]
    conv_workspace_mib: Option<usize>,
    /// Complete this many convolution chunks at a time; 0 permits unbounded queueing.
    #[arg(long, global = true, default_value_t = 2)]
    conv_queue_depth: usize,
    #[arg(long, global = true, default_value_t = 512)]
    attention_query_chunk: usize,
    /// Override MLP chunk size, rounded to multiples of 512; 0 keeps budget logic.
    #[arg(long, global = true)]
    mlp_chunk_tokens: Option<usize>,
    /// Unused allocator reservation cleanup threshold; 0 retains cached allocations.
    #[arg(long, global = true, default_value_t = 256)]
    pool_cache_mib: usize,
    /// Compact background tokens in global_blocks.{0..3}: off (exact), asymmetric (compact Q/MLP, exact KV), or symmetric (compact QKV/MLP).
    #[arg(long, global = true, default_value = "asymmetric", value_parser = ["off", "asymmetric", "symmetric"])]
    global_bg_mode: String,
    /// DINO-patch dilation halo around foreground for --global-bg-mode (1 patch = 16 px).
    #[arg(long, global = true, default_value_t = 1)]
    global_bg_halo: usize,
    /// Print detailed block timings and write profile.json (wall-clock timings, not device timestamps).
    #[arg(long, short = 'v', global = true)]
    verbose: bool,
    /// Disable process log messages on stderr.
    #[arg(long, global = true)]
    no_progress: bool,
}
#[derive(Subcommand)]
enum Command {
    /// Compare decoded EXR/PNG outputs exactly, without initializing a GPU.
    Compare {
        #[arg(long)]
        reference: PathBuf,
        #[arg(long)]
        candidate: PathBuf,
    },
    Infer {
        /// .safetensors, or .pth converted with the bundled Python checkpoint exporter.
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, value_enum, default_value = "standard")]
        mode: Mode,
        #[arg(long,visible_aliases=["nb_img","nb-img","num-images"],default_value_t=-1,allow_hyphen_values=true)]
        images: isize,
        #[arg(long)]
        batch: bool,
        #[arg(long, default_value = "L")]
        prefix: String,
        #[arg(long, default_value_t = 42)]
        seed: u32,
        /// eval matches the randomized mean/max normalization; max matches the demo path.
        #[arg(long,default_value="eval",value_parser=["eval","max"])]
        normalization: String,
        #[arg(long, default_value_t = 5632)]
        max_resolution: usize,
        /// Round cropped ROI resolution UP to the next multiple of 512 instead of flooring (sharper, more blocks).
        #[arg(long)]
        ceil_resolution: bool,
        #[arg(long,value_delimiter=',',default_value="exr,png",value_parser=["exr","png"])]
        formats: Vec<String>,
        /// Used only when converting .pth weights; never used for inference.
        #[arg(long, default_value = "python")]
        python: String,
    },
    Convert {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "python")]
        python: String,
    },
}
fn convert(input: &Path, out: &Path, python: &str) -> Result<()> {
    let status=std::process::Command::new(python).arg("-c").arg(include_str!("../tools/export_weights.py")).arg("--input").arg(input).arg("--output").arg(out).status().context("Launch checkpoint exporter; install Python, torch and safetensors, or supply .safetensors")?;
    ensure!(
        status.success(),
        "Checkpoint conversion failed; no inference was started"
    );
    Ok(())
}
fn init_wgpu_device(api_str: &str, integrated: bool) -> Result<Device> {
    use burn::tensor::wgpu::WgpuBackend;
    Device::wgpu_options()
        .device_kind(if integrated {
            DeviceKind::IntegratedGpu(0)
        } else {
            DeviceKind::DefaultDevice
        })
        .graphics_api(match api_str {
            "dx12" => WgpuBackend::Dx12,
            "metal" => WgpuBackend::Metal,
            "vulkan" => WgpuBackend::Vulkan,
            _ => {
                #[cfg(any(target_os = "windows", target_os = "linux"))]
                {
                    WgpuBackend::Vulkan
                }
                #[cfg(not(any(target_os = "windows", target_os = "linux")))]
                {
                    WgpuBackend::Auto
                }
            }
        })
        .init()
        .map_err(|e| anyhow::anyhow!("Device initialization: {e:?}"))
}

#[cfg(feature = "cuda")]
fn try_init_cuda_device(index: usize) -> Option<Device> {
    std::panic::catch_unwind(|| {
        let dev = Device::cuda(index);
        let _ = dev.identity();
        // Probe NVRTC kernel compilation with a tiny op so machines with an NVIDIA
        // driver (nvcuda.dll) but no CUDA Toolkit / NVRTC fall back cleanly to WGPU/Vulkan.
        let probe = Tensor::<1>::from_floats([1.0f32], &dev);
        let ok = (probe.clone() + probe).try_into_vec_as::<f32>().is_ok();
        ok.then_some(dev)
    })
    .ok()
    .flatten()
}

fn main() -> Result<()> {
    let process_start = Instant::now();
    let cli = Cli::parse();
    progress::configure(!cli.no_progress);
    if let Command::Compare {
        reference,
        candidate,
    } = &cli.command
    {
        return output::compare(reference, candidate);
    }
    if let Command::Convert { model, out, python } = &cli.command {
        return convert(model, out, python);
    }
    ensure!(
        cli.encoder_batch.is_none_or(|v| v > 0)
            && cli.fusion_batch.is_none_or(|v| v > 0)
            && cli.decoder_group_batch.is_none_or(|v| v > 0)
            && cli.pixel_batch > 0
            && cli.inflight_mib > 0
            && cli.inflight_mib <= 16384
            && cli.score_budget_mib > 0
            && cli.score_budget_mib <= 16384,
        "Batch sizes and memory budget must be positive (budget <=16384 MiB)"
    );
    ensure!(
        cli.conv_workspace_mib.is_none_or(|v| (1..=1024).contains(&v))
            && (64..=16384).contains(&cli.attention_query_chunk)
            && cli.mlp_chunk_tokens.is_none_or(|v| v <= 65536)
            && cli.pool_cache_mib <= 65536
            && cli.conv_queue_depth <= 64,
        "Experimental settings out of range (workspace 1..1024 MiB; query chunk 64..16384; MLP <=65536; queue <=64)"
    );
    ensure!(
        cli.conv_layer_window.is_none_or(|v| v <= 64),
        "Convolution layer window must be <=64"
    );
    let kernel_cache = kernel_cache::configure(
        cli.kernel_cache_dir.as_deref(),
        !cli.no_kernel_cache && !cli.cpu,
    )?;
    let device = if cli.cpu {
        Device::flex()
    } else if cli.api == "cuda" {
        #[cfg(feature = "cuda")]
        {
            Device::cuda(cli.cuda_device)
        }
        #[cfg(not(feature = "cuda"))]
        {
            anyhow::bail!("Build with --features cuda for CUDA; Vulkan is the cross-vendor default")
        }
    } else if cli.api == "auto" && !cli.integrated {
        #[cfg(feature = "cuda")]
        {
            match try_init_cuda_device(cli.cuda_device) {
                Some(dev) => dev,
                None => {
                    eprintln!(
                        "CUDA unavailable or NVRTC runtime not found; falling back to WGPU/Vulkan."
                    );
                    init_wgpu_device("auto", false)?
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            init_wgpu_device("auto", false)?
        }
    } else {
        init_wgpu_device(&cli.api, cli.integrated)?
    };
    let dtype = match cli.precision.as_str() {
        "bf16" => FloatDType::BF16,
        "fp16" => FloatDType::F16,
        "fp32" => FloatDType::F32,
        _ => {
            if cli.cpu {
                FloatDType::F32
            } else if device.supports_dtype(FloatDType::F16) {
                FloatDType::F16
            } else if device.supports_dtype(FloatDType::BF16) {
                FloatDType::BF16
            } else {
                FloatDType::F32
            }
        }
    };
    let discrete_gpu = !cli.cpu
        && !cli.integrated
        && !cli.low_vram
        && !cli.legacy_fast_path
        && !format!("{:?}", device.identity()).contains("Intel");
    let encoder_batch = cli.encoder_batch.unwrap_or(if discrete_gpu { 9 } else { 4 });
    let mlp_chunk_tokens = cli
        .mlp_chunk_tokens
        .unwrap_or(if discrete_gpu { 40960 } else { 0 });
    let conv_workspace_mib = cli
        .conv_workspace_mib
        .unwrap_or(if discrete_gpu { 128 } else { 16 });
    let conv_layer_window = cli
        .conv_layer_window
        .unwrap_or(if discrete_gpu { 0 } else { 2 });
    let wide_wavelet_fusion = cli.wide_wavelet_fusion || discrete_gpu;
    let fusion_batch = cli.fusion_batch.unwrap_or(if discrete_gpu {
        9
    } else if wide_wavelet_fusion {
        4
    } else {
        2
    });
    let decoder_group_batch = cli
        .decoder_group_batch
        .unwrap_or(if discrete_gpu && !cli.legacy_decoder {
            8
        } else {
            1
        });
    let device_resident = discrete_gpu
        && !cli.host_staging
        && !cli.legacy_memory_path
        && !cli.legacy_decoder;
    let fast_flash_tiles = !cli.legacy_flash_tiles && !cli.legacy_fast_path;
    eprintln!(
        "lino {} | {:?} | {dtype:?}",
        env!("LINO_REVISION"),
        device.identity()
    );
    let Command::Infer {
        model,
        data,
        out,
        mode,
        images,
        batch,
        prefix,
        seed,
        normalization,
        max_resolution,
        ceil_resolution,
        formats,
        python,
    } = cli.command
    else {
        unreachable!()
    };
    ensure!(
        images == -1 || images > 0,
        "--images must be -1 or positive"
    );
    ensure!(
        max_resolution >= 512 && max_resolution % 512 == 0,
        "--max-resolution must be a positive multiple of 512"
    );
    let checkpoint = if model.extension().and_then(|s| s.to_str()) == Some("pth") {
        let p = model.with_extension("lino-rs.safetensors");
        convert(&model, &p, &python)?;
        p
    } else {
        model.clone()
    };
    let pbr = matches!(mode, Mode::Pbr);
    let pack_pbr = pbr && !cli.legacy_decoder && !cli.legacy_pbr_heads && !cli.legacy_fast_path;
    let model_load_start = Instant::now();
    let mut ops = ops::Ops::load(
        &checkpoint,
        device,
        dtype,
        cli.score_budget_mib,
        pbr,
        pack_pbr,
    )?;
    ops.reference_kernels = cli.reference_kernels;
    ops.inflight_mib = cli.inflight_mib;
    ops.memory_optimizations = !cli.legacy_memory_path;
    ops.profile_sync = cli.profile_sync;
    ops.gemm_convolutions = !cli.burn_convolutions;
    ops.fused_resize_conv = !cli.no_fused_resize_conv;
    ops.flash_attention = !cli.no_experimental_flash;
    ops.direct_convolutions = !cli.legacy_fast_path && !cli.legacy_conv_dispatch;
    ops.fused_conv_activation = !cli.legacy_fast_path && !cli.separate_conv_activation;
    ops.conv_layer_window = conv_layer_window;
    ops.winograd_convolutions = !cli.no_winograd && !cli.legacy_fast_path;
    ops.native_linears = !cli.legacy_decoder && !cli.legacy_linears && !cli.legacy_fast_path;
    ops.packed_attention =
        !cli.legacy_decoder && !cli.legacy_packed_attention && !cli.legacy_fast_path;
    ops.packed_pbr_heads = pack_pbr;
    ops.fused_pbr_projection =
        pbr && !cli.legacy_decoder && !cli.separate_pbr_projection && !cli.legacy_fast_path;
    ops.fast_flash_tiles = fast_flash_tiles;
    ops.device_resident = device_resident;
    ops.fusion_batch = fusion_batch;
    ops.decoder_group_batch = decoder_group_batch;
    ops.wide_wavelet_fusion = wide_wavelet_fusion;
    ops.conv_workspace_mib = conv_workspace_mib;
    ops.conv_queue_depth = cli.conv_queue_depth;
    ops.attention_query_chunk = cli.attention_query_chunk;
    ops.mlp_chunk_tokens = mlp_chunk_tokens;
    ops.pool_cache_mib = cli.pool_cache_mib;
    ops.global_bg_mode = match cli.global_bg_mode.as_str() {
        "asymmetric" => 1,
        "symmetric" => 2,
        _ => 0,
    };
    ops.global_bg_halo = cli.global_bg_halo;
    let mut net = network::Network {
        ops,
        pbr,
        encoder_batch,
        verbose: cli.verbose,
    };
    let model_load_seconds = model_load_start.elapsed().as_secs_f64();
    let startup_seconds = process_start.elapsed().as_secs_f64();
    let mut objects = if batch {
        std::fs::read_dir(&data)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect::<Vec<_>>()
    } else {
        vec![data]
    };
    objects.sort();
    ensure!(!objects.is_empty(), "No input objects");
    let mut rng = Some(Rng::new(seed));
    let total_views = objects.len();
    type PrefetchedView = std::thread::JoinHandle<(Result<Input>, Rng, f64)>;
    let mut prefetched_view: Option<PrefetchedView> = None;
    let mut pending_save: Option<std::thread::JoinHandle<Result<()>>> = None;
    for view_index in 0..total_views {
        let object = &objects[view_index];
        let dir = if batch {
            out.join(object.file_name().unwrap())
        } else {
            out.clone()
        };
        std::fs::create_dir_all(&dir)?;
        let view_name = object
            .file_name()
            .unwrap_or(object.as_os_str())
            .to_string_lossy();
        let view_progress = progress::view(&view_name, view_index + 1, total_views);
        let start = Instant::now();
        let (input, input_seconds) = if let Some(handle) = prefetched_view.take() {
            let (res, next_rng, secs) = handle.join().expect("view prefetch worker panicked");
            rng = Some(next_rng);
            (res?, secs)
        } else {
            progress::message(format!(
                "Loading and normalizing images from {}...",
                object.display()
            ));
            let load_start = Instant::now();
            let inp = Input::load(
                object,
                images,
                &prefix,
                max_resolution,
                ceil_resolution,
                dtype,
                &normalization,
                rng.as_mut().expect("rng"),
            )?;
            (inp, load_start.elapsed().as_secs_f64())
        };
        net.ops.reset_timings();
        let attention_before = fast_attention::stats();
        let inference = Instant::now();
        let n = input.images.len();
        let grid = input.size / 512;
        // Precompute each block's raster IDs and advance RNG shuffles upfront so the next
        // view in `--batch` mode can load/resize on CPU while the GPU processes this view.
        let mut block_ids: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(grid * grid);
        let active_rng = rng.as_mut().expect("rng");
        for block in 0..grid * grid {
            let by = block / grid;
            let bx = block % grid;
            let mut ids = Vec::new();
            for y in 0..512 {
                let row_base = (y * grid + by) * input.size + bx;
                for x in 0..512 {
                    if input.mask[row_base + x * grid] {
                        ids.push(y * 512 + x);
                    }
                }
            }
            let mut shuffled = ids.clone();
            if !shuffled.is_empty() {
                active_rng.shuffle(&mut shuffled);
                active_rng.shuffle(&mut shuffled);
            }
            block_ids.push((ids, shuffled));
        }
        if view_index + 1 < total_views {
            let next_object = objects[view_index + 1].clone();
            let mut next_rng = rng.take().expect("rng");
            let next_prefix = prefix.clone();
            let next_norm = normalization.clone();
            prefetched_view = Some(std::thread::spawn(move || {
                let t0 = Instant::now();
                let res = Input::load(
                    &next_object,
                    images,
                    &next_prefix,
                    max_resolution,
                    ceil_resolution,
                    dtype,
                    &next_norm,
                    &mut next_rng,
                );
                (res, next_rng, t0.elapsed().as_secs_f64())
            }));
        }
        let mut maps = vec![Map::new("normal", 3, input.size)];
        if pbr {
            maps.extend([
                Map::new("diffuse", 3, input.size),
                Map::new("roughness", 1, input.size),
                Map::new("metallic", 1, input.size),
            ]);
        }
        if discrete_gpu {
            let auto_batch = n.div_ceil(n.div_ceil(12)).max(1);
            if cli.encoder_batch.is_none() {
                net.encoder_batch = auto_batch;
            }
            if cli.fusion_batch.is_none() {
                net.ops.fusion_batch = auto_batch;
            }
        }
        progress::message(format!(
            "{}: {n} lights, {}px, {} interleaved blocks (loaded in {input_seconds:.2}s)",
            object.display(),
            input.size,
            grid * grid
        ));
        let mut profile = Vec::new();
        for (block, (ids, shuffled_ids)) in block_ids.into_iter().enumerate() {
            view_progress.block(block + 1, grid * grid);
            let began = Instant::now();
            if ids.is_empty() {
                progress::message(format!(
                    "  Block {}/{}: skipped (0 foreground pixels)",
                    block + 1,
                    grid * grid
                ));
                continue;
            }
            let (rgb, mask) = input.block(block, dtype);
            let masked: Vec<_> = rgb.iter().map(|im| im.zero_masked_planar(&mask)).collect();
            let compact = !cli.legacy_memory_path && ids.len() < 512 * 512;
            let feature_rows = compact.then(|| {
                let mut rows = vec![usize::MAX; 512 * 512];
                for (row, &pixel) in ids.iter().enumerate() {
                    rows[pixel] = row;
                }
                rows
            });
            let encoded = net.encode(&masked, &ids);
            drop(masked);
            let encode_seconds = began.elapsed().as_secs_f64();
            let groups = shuffled_ids.len() / cli.pixel_batch + 1;
            let base = shuffled_ids.len() / groups;
            let extra = shuffled_ids.len() % groups;
            let mut group_slices: Vec<(usize, usize)> = Vec::with_capacity(groups);
            let mut at = 0;
            for group in 0..groups {
                let count = base + usize::from(group < extra);
                if count > 0 {
                    group_slices.push((at, count));
                    at += count;
                }
            }
            let g_batch = net.ops.decoder_group_batch.max(1);
            let mut batches: Vec<(usize, usize, usize)> = Vec::new();
            let mut gi = 0;
            while gi < group_slices.len() {
                let count = group_slices[gi].1;
                let mut ge = gi + 1;
                while ge < group_slices.len()
                    && (ge - gi) < g_batch
                    && group_slices[ge].1 == count
                {
                    ge += 1;
                }
                batches.push((gi, ge, count));
                gi = ge;
            }
            progress::message(format!(
                "  Block {}/{}: encoder finished in {encode_seconds:.2}s | decoding {} pixels in {groups} groups ({} batches)...",
                block + 1,
                grid * grid,
                shuffled_ids.len(),
                batches.len()
            ));
            match encoded {
                EncodedFeatures::Device(fg_features) => {
                    let fg_rgb = gather_foreground_rgb(&rgb, &ids, dtype).into_tensor(
                        [ids.len(), n, 3],
                        &net.ops.device,
                    );
                    drop(rgb);
                    let row_lookup = feature_rows.as_ref().expect("compact device rows");
                    let mut all_rows: Vec<i64> = Vec::with_capacity(
                        shuffled_ids.len() + (groups + decoder_group_batch) * 64,
                    );
                    let mut batch_meta: Vec<(usize, usize, usize, usize, usize, usize)> =
                        Vec::with_capacity(batches.len());
                    for &(g_start, g_end, count) in &batches {
                        let g_count = g_end - g_start;
                        let g_pad = if decoder_group_batch > 1 && g_count < decoder_group_batch {
                            decoder_group_batch
                        } else {
                            g_count
                        };
                        let pad_pixels = count.div_ceil(64) * 64;
                        let idx_off = all_rows.len();
                        let px_off = group_slices[g_start].0;
                        for &(s_off, s_cnt) in &group_slices[g_start..g_end] {
                            for &pixel in &shuffled_ids[s_off..s_off + s_cnt] {
                                all_rows.push(row_lookup[pixel] as i64);
                            }
                            all_rows.resize(all_rows.len() + (pad_pixels - s_cnt), 0);
                        }
                        if g_pad > g_count {
                            all_rows.resize(all_rows.len() + (g_pad - g_count) * pad_pixels, 0);
                        }
                        batch_meta.push((idx_off, g_count, g_pad, count, pad_pixels, px_off));
                    }
                    let idx_tensor = net.ops.indices(all_rows);
                    let mut pred_chunks: Vec<Tensor<2>> = Vec::with_capacity(batches.len());
                    let mut pred_maps: Vec<(String, usize)> = Vec::new();
                    for &(idx_off, g_count, g_pad, count, pad_pixels, _) in &batch_meta {
                        let rows_slice =
                            idx_tensor.clone().slice([idx_off..idx_off + g_pad * pad_pixels]);
                        let colors = fg_rgb.clone().select(0, rows_slice.clone());
                        let f = fg_features.clone().select(0, rows_slice);
                        let predictions = net.decode_groups(colors, f, g_pad, count);
                        let total_ch: usize = predictions.maps.iter().map(|(_, c)| *c).sum();
                        if pred_maps.is_empty() {
                            pred_maps = predictions.maps;
                        }
                        let valid_tensor = if g_pad > g_count {
                            predictions
                                .tensor
                                .slice([0..g_count, 0..count, 0..total_ch])
                        } else {
                            predictions.tensor
                        };
                        pred_chunks.push(valid_tensor.reshape([g_count * count, total_ch]));
                        net.ops.boundary();
                    }
                    drop(fg_features);
                    drop(fg_rgb);
                    let total_ch: usize = pred_maps.iter().map(|(_, c)| *c).sum();
                    let combined = {
                        let _timer = net.ops.span("decoder/output_readback");
                        read(if pred_chunks.len() == 1 {
                            pred_chunks.pop().unwrap()
                        } else {
                            Tensor::cat(pred_chunks, 0)
                        })
                    };
                    let _scatter = net.ops.span("decoder/output_scatter");
                    let mut row_cursor = 0usize;
                    for &(_, g_count, _, count, _, px_off) in &batch_meta {
                        let batch_pixels = g_count * count;
                        let set = &shuffled_ids[px_off..px_off + batch_pixels];
                        let mut ch_offset = 0;
                        for (name, ch) in &pred_maps {
                            let map = maps.iter_mut().find(|m| m.name == *name).unwrap();
                            for (i, &pixel) in set.iter().enumerate() {
                                let y = (pixel / 512) * grid + block / grid;
                                let x = (pixel % 512) * grid + block % grid;
                                let dst = (y * input.size + x) * ch;
                                let src = (row_cursor + i) * total_ch + ch_offset;
                                map.values[dst..dst + ch].copy_from_slice(&combined[src..src + ch]);
                            }
                            ch_offset += ch;
                        }
                        row_cursor += batch_pixels;
                    }
                }
                EncodedFeatures::Host(features) => {
                    let rgb_pixel_major: Vec<_> = rgb
                        .iter()
                        .map(|im| im.planar_to_interleaved_rgb(512 * 512))
                        .collect();
                    drop(rgb);
                    let gather_batch = |g_start: usize, g_end: usize, count: usize| {
                        let g_count = g_end - g_start;
                        let g_pad = if decoder_group_batch > 1
                            && g_count < decoder_group_batch
                            && !cli.legacy_decoder
                            && !cli.legacy_fast_path
                        {
                            decoder_group_batch
                        } else {
                            g_count
                        };
                        let pad_pixels = if !cli.legacy_decoder
                            && !cli.legacy_device_padding
                            && !cli.legacy_fast_path
                        {
                            count.div_ceil(64) * 64
                        } else {
                            count
                        };
                        let mut colors = host::Packed::empty(dtype, g_pad * pad_pixels * n * 3);
                        let mut feats = host::Packed::empty(dtype, g_pad * pad_pixels * n * 256);
                        for &(s_off, s_cnt) in &group_slices[g_start..g_end] {
                            let (c, f) = gather_samples(
                                &rgb_pixel_major,
                                &features,
                                &shuffled_ids[s_off..s_off + s_cnt],
                                feature_rows.as_deref(),
                                dtype,
                            );
                            colors.append(c);
                            feats.append(f);
                            if pad_pixels > s_cnt {
                                colors.pad_to(colors.len() + (pad_pixels - s_cnt) * n * 3);
                                feats.pad_to(feats.len() + (pad_pixels - s_cnt) * n * 256);
                            }
                        }
                        if g_pad > g_count {
                            colors.pad_to(g_pad * pad_pixels * n * 3);
                            feats.pad_to(g_pad * pad_pixels * n * 256);
                        }
                        (colors, feats, g_count, g_pad, pad_pixels)
                    };
                    let mut prefetched = None;
                    for (bi, &(g_start, g_end, count)) in batches.iter().enumerate() {
                        let px_off = group_slices[g_start].0;
                        let (colors, f, g_count, g_pad, pad_pixels) =
                            prefetched.take().unwrap_or_else(|| {
                                let _timer = net.ops.span("decoder/host_gather");
                                gather_batch(g_start, g_end, count)
                            });
                        let (colors, f) = {
                            let _timer = net.ops.span("decoder/input_upload");
                            (
                                colors.into_tensor([g_pad * pad_pixels, n, 3], &net.ops.device),
                                f.into_tensor([g_pad * pad_pixels, n, 256], &net.ops.device),
                            )
                        };
                        let predictions = net.decode_groups(colors, f, g_pad, count);
                        {
                            let _timer = net.ops.span("decoder/submit");
                            net.ops.boundary();
                        }
                        if bi + 1 < batches.len() {
                            let (ns, ne, nc) = batches[bi + 1];
                            let _timer = net.ops.span("decoder/host_gather");
                            prefetched = Some(gather_batch(ns, ne, nc));
                        }
                        {
                            let total_ch: usize = predictions.maps.iter().map(|(_, c)| *c).sum();
                            let valid_tensor = if g_pad > g_count {
                                predictions
                                    .tensor
                                    .slice([0..g_count, 0..count, 0..total_ch])
                            } else {
                                predictions.tensor
                            };
                            let combined = {
                                let _timer = net.ops.span("decoder/output_readback");
                                read(valid_tensor)
                            };
                            let _scatter = net.ops.span("decoder/output_scatter");
                            let set = &shuffled_ids[px_off..px_off + g_count * count];
                            let mut ch_offset = 0;
                            for (name, ch) in predictions.maps {
                                let map = maps.iter_mut().find(|m| m.name == name).unwrap();
                                for (i, &pixel) in set.iter().enumerate() {
                                    let y = (pixel / 512) * grid + block / grid;
                                    let x = (pixel % 512) * grid + block % grid;
                                    let dst = (y * input.size + x) * ch;
                                    let src = i * total_ch + ch_offset;
                                    map.values[dst..dst + ch]
                                        .copy_from_slice(&combined[src..src + ch]);
                                }
                                ch_offset += ch;
                            }
                        }
                    }
                    drop(features);
                }
            }
            net.ops.trim_after_readback();
            let elapsed = began.elapsed().as_secs_f64();
            let decode_seconds = elapsed - encode_seconds;
            progress::message(format!(
                "  Block {}/{}: completed in {elapsed:.2}s (encoder {encode_seconds:.2}s, decoder {decode_seconds:.2}s)",
                block + 1,
                grid * grid
            ));
            profile.push(serde_json::json!({"block":block,"encoder_seconds":encode_seconds,"seconds":elapsed,"foreground":ids.len()}));
        }
        let inference_seconds = inference.elapsed().as_secs_f64();
        progress::message(format!("  Timings: {}", net.ops.timing_summary()));
        progress::message(format!(
            "Saving {} output map(s) to {}...",
            maps.len(),
            dir.display()
        ));
        let metadata = serde_json::json!({"revision":env!("LINO_REVISION"),"upstream":"4ddb4113d0196b853978d2cc72de582611b01ebd","model":model,"mode":format!("{mode:?}"),"precision":format!("{dtype:?}"),"device":format!("{:?}",net.ops.device.identity()),"images":n,"size":input.size,"files":input.files,"roi":input.roi,"normalization":normalization,"seed":seed,"pixel_batch":cli.pixel_batch,"encoder_batch":encoder_batch,"score_budget_mib":cli.score_budget_mib,"inflight_mib":cli.inflight_mib,"reference_kernels":cli.reference_kernels,"attention_dispatch_totals":fast_attention::stats(),"operation_timings":net.ops.timing_report(),"input_seconds":input_seconds,"inference_seconds":inference_seconds,"seconds":start.elapsed().as_secs_f64(),"material_mapping":"clamp(raw,-1,1)*0.5+0.5; diffuse is upstream baseColor","normal_axes":"upstream xyz","formats":formats});
        let mut metadata = metadata;
        metadata["profile_schema_version"] = serde_json::json!(2);
        metadata["model_load_seconds"] = serde_json::json!(model_load_seconds);
        metadata["startup_seconds"] = serde_json::json!(startup_seconds);
        metadata["process_elapsed_seconds"] =
            serde_json::json!(process_start.elapsed().as_secs_f64());
        let mut dispatch_view = fast_attention::stats();
        for (name, value) in dispatch_view.as_object_mut().unwrap() {
            *value = serde_json::json!(
                value
                    .as_u64()
                    .unwrap()
                    .saturating_sub(attention_before[name].as_u64().unwrap())
            );
        }
        metadata["attention_dispatch_view"] = dispatch_view;
        metadata["memory_optimizations"] = serde_json::json!(!cli.legacy_memory_path);
        metadata["profile_sync"] = serde_json::json!(cli.profile_sync);
        metadata["memory"] = net.ops.memory_report();
        metadata["experiments"] = net.ops.experiment_report();
        metadata["experimental_flash_dispatch_totals"] = flash_attention::stats();
        metadata["direct_convolution_dispatch_totals"] = conv_gemm::direct_stats();
        metadata["winograd_dispatch_totals"] = winograd::stats();
        metadata["native_linear_dispatch_totals"] = native_linear::stats();
        metadata["packed_mab_dispatch_total"] = serde_json::json!(packed_attention::stats());
        metadata["pbr_projection_dispatch_total"] = serde_json::json!(pbr_projection::stats());
        metadata["decoder_host_padding"] = serde_json::json!(
            !cli.legacy_decoder && !cli.legacy_device_padding && !cli.legacy_fast_path
        );
        metadata["blocks"] = serde_json::json!(profile);
        metadata["kernel_cache"] = kernel_cache.report();
        metadata["timing_kind"] = serde_json::json!(if cli.profile_sync {
            "synchronized inclusive CPU wall time; diagnostic mode changes execution; nested spans overlap"
        } else {
            "asynchronous inclusive CPU wall time; readbacks include queued GPU work; nested spans overlap"
        });
        let profile_json = cli.verbose.then(|| {
            serde_json::json!({"blocks":profile,"operations":net.ops.timing_report(),"profile_sync":cli.profile_sync,"memory":net.ops.memory_report(),"timing_kind":metadata["timing_kind"]})
        });
        if let Some(handle) = pending_save.take() {
            handle.join().expect("output writer worker panicked")?;
        }
        let dir_display = dir.display().to_string();
        if view_index + 1 < total_views {
            let save_formats = formats.clone();
            pending_save = Some(std::thread::spawn(move || -> Result<()> {
                for map in &maps {
                    output::save(map, &input, &dir, &save_formats)?;
                }
                std::fs::write(
                    dir.join("metadata.json"),
                    serde_json::to_vec_pretty(&metadata)?,
                )?;
                if let Some(pj) = profile_json {
                    std::fs::write(dir.join("profile.json"), serde_json::to_vec_pretty(&pj)?)?;
                }
                Ok(())
            }));
        } else {
            for map in &maps {
                output::save(map, &input, &dir, &formats)?;
            }
            std::fs::write(
                dir.join("metadata.json"),
                serde_json::to_vec_pretty(&metadata)?,
            )?;
            if let Some(pj) = profile_json {
                std::fs::write(dir.join("profile.json"), serde_json::to_vec_pretty(&pj)?)?;
            }
        }
        view_progress.finish();
        println!("Saved {dir_display} ({inference_seconds:.2}s inference)");
    }
    if let Some(handle) = pending_save.take() {
        handle.join().expect("output writer worker panicked")?;
    }
    Ok(())
}
