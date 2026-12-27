# SeedVR2 Long Video for ComfyUI

Upscale video in overlapping batches, optionally increase the frame rate with native RIFE, and copy the original audio back to the finished file. The default SeedVR2 workflow doubles the width, height and frame rate. A 1920 × 1080 clip at 24 fps produces 3840 × 2160 at 48 fps.

## Choose a workflow

| Workflow | Use it for | Starting settings |
| --- | --- | --- |
| [SeedVR2 + RIFE v2.1](workflows/SeedVR2_LongVideo_RIFE_v2.1.json) | Single GPU or optional parallel restoration on two GPUs | Same quality settings as v2.0, dual GPU off |
| [SeedVR2 + RIFE v2.0](workflows/SeedVR2_LongVideo_RIFE_v2.0.json) | General restoration with control over fidelity and speed | 3B INT8, 2× output, 70% working dimensions, 2× FPS |
| [H3 + RIFE v2.0](workflows/LongVideo_H3_RIFE_v2.0.json) | Regen2K redraw, including optional small-face refinement | 2 megapixels, three steps, 2× FPS |
| [SeedVR2 v1.4](workflows/SeedVR2_LongVideo_Upscale_v1.4.json) | Existing projects using the original native-node subgraph | Full-size SeedVR2, source FPS |

The v2 workflows share the same timing, overlap, interpolation and audio tools. H3 is optional. Model weights are separate downloads.

### Quality and render time

Start with **SeedVR2 + RIFE** when preserving source detail is the priority or if H3 redraws introduce visible artifacts. Compare the same moving details across several frames to check for flicker or invented texture.

The presets produce different output sizes. For example, a 1280 × 720 source becomes 2560 × 1440 with SeedVR2, while H3 targets about 1920 × 1080. A direct comparison of those render times includes the cost of processing more pixels.

- **Compare at the same size.** Use the same FPS multiplier and check the actual output dimensions. If H3 produces 1.5× the source width and height, set SeedVR2’s `scale` to 1.5 and leave `max_megapixels` at 0. For an approximate match to the H3 preset across different input sizes, try a cap of 2 megapixels.
- **Keep the output size.** Check the console for `SeedVR2TemporalChunk auto`. If a 33-frame window gets split at 29 frames, lowering `overlap_frames` from 8 to 4 turns 25 new frames plus context into a 29-frame window. Check the joins for visible changes. If memory is plentiful, increasing `chunk_seconds` can reduce the number of joins.
- **Estimate a long render.** Time several batches of representative footage. A single batch skips the repeated work at joins.

## Install

Use a ComfyUI build with native SeedVR2 and frame interpolation, [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) and FFmpeg. The v2 workflows were tested on ComfyUI 0.46.0 with VHS 1.7.9. For H3, install [ComfyUI-H3-Video-Upsampler](https://github.com/sandpies/ComfyUI-H3-Video-Upsampler) as well.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/biogoly/ComfyUI-SeedVR2-LongVideo.git
```

For an existing Git installation on `main`, run `git pull --ff-only` in the node directory. For a ZIP installation, back up the old directory outside `custom_nodes` and extract the new package into `ComfyUI/custom_nodes/`. Keep only one copy of the node there. The package root should contain `__init__.py` and `nodes.py`.

Place the weights under `ComfyUI/models/` and select the corresponding files in the loaders.

| Used by | Model path |
| --- | --- |
| SeedVR2 | `diffusion_models/seedvr2_3b_int8_convrot.safetensors` |
| SeedVR2 | `vae/seedvr2_ema_vae_fp16.safetensors` |
| Interpolation | [frame_interpolation/rife_v4.26.safetensors](https://huggingface.co/Comfy-Org/Frame-Interpolation/resolve/main/frame_interpolation/rife_v4.26.safetensors) |

For H3, the included preset selects these files. Use the matching dropdowns if your filenames or LoRA subfolders differ.

- `diffusion_models/MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors`
- `vae/minimax_h3_lynnreal_light_vae_int8_convrot.safetensors`
- `vae/minimax_h3_audio_vae_fp32.safetensors`
- `latent_upscale_models/minimax_h3_latent_upscaler_3d_fp16_V2.safetensors`
- `loras/MMH3/open_h3_regenerate_2k_r256pp_bf16.safetensors`

Restart ComfyUI, refresh the browser, then open one of the workflow JSON files. Choose a video from `ComfyUI/input/` or use **choose video to upload**. Queue once and let VHS schedule the batches. Look for the finished MKV under `ComfyUI/output/video/`. A short representative clip is the best way to choose settings before a long render.

## Use two GPUs in v2.1

1. Make both NVIDIA GPUs visible to ComfyUI. On Windows with ComfyUI 0.46.0, use the launcher option `--cuda-device all`. Each card needs enough VRAM for an independent copy of the model and one window. The cards must have matching CUDA compute capability.
2. Open **SeedVR2_LongVideo_RIFE_v2.1.json** and turn on **dual_gpu** in **Choose one or two GPUs**. Leave the native Load Diffusion Model and Load VAE nodes connected directly, with `weight_dtype` set to `default`. The switch starts off. Existing workflows keep their original behavior.
3. Queue a video spanning several windows. Look for **Second GPU finished its window** in the console. A single window runs on the primary alone. Short clips can take longer while the second model loads.

At 24 fps and one second per window, VHS loads 50 new frames for a pair. The first GPU restores 25 and the second restores the next 25 with 8 preceding frames of context. Later windows on both cards include that context. The primary sets the native temporal split limit for the pair. Windows use the same seed, working size, source blend and detail settings as single GPU mode. Joins happen in order before RIFE, encoding and audio remux. Budget extra system RAM for the second model and larger batches, especially at 4K or 4× FPS.

**Automatic fallback.** With one visible GPU, the workflow loads one window per batch. If the worker cannot launch, lacks the required memory, fails or times out, the primary restores the outstanding window and continues alone for the rest of the video. Already loaded pairs keep their original boundaries. The console reports the reason. A fresh queue tries again. Cancellation and primary GPU errors still stop the render.

The worker uses the current Python interpreter and a separate CUDA process. It loads the selected files directly and exits at the end of the video. Modified loader chains and patched models stay on the primary. This option applies to SeedVR2 restoration only. H3 and RIFE do not launch secondary workers.

## Size, detail and speed

**SeedVR2** uses a tiled FP16 VAE and a single Euler step. The v2 node calls the native preprocessing, conditioning, sampling, latent splitting and color correction operations.

| Control | What it changes |
| --- | --- |
| `scale` | Final width and height multiplier. 2 turns 720p into 1440p. |
| `max_megapixels` | Optional delivery cap. 0 disables it. Set 2 to aim near 1080p at the source aspect ratio. The cap never reduces the original size. |
| `processing_scale` | Fraction of each final dimension restored by SeedVR2, down to the source dimensions. At 0.70 the model processes about 49% of the target pixels, then Lanczos finishes the resize. Use 1 for full-resolution restoration. |
| `source_mix` | Fraction of the resized original in the result. Default 0.50. At 1 the restoration pass is skipped. |
| `source_detail` | Adds a limited amount of fine luminance contrast from the original. Default 0.70. Lower this first for grain, ringing or compression artifacts. |
| `color_correction` | LAB by default. Wavelet, AdaIN and none are available. |
| `tile_size` | Spatial VAE tile size. Try 512 instead of 768 if memory is tight. |
| `split_latent` | Allows native automatic temporal splitting based on free VRAM. Leave on for large outputs. |

For pure model output, set `processing_scale` to 1 and both source controls to 0. For higher-detail restoration, try a compatible 7B checkpoint in the diffusion loader and compare a short clip. Larger models and working sizes increase memory use and render time.

**H3** uses Regen2K with denoise 0.8, redraw start 0.6, three steps, sparse attention, stepped joins and automatic face refinement. Choose a megapixel target larger than the input. Disable `face_pass` to skip face redraws. Each window uses its own part of the first audio track for conditioning, including the overlap. Silent videos work as well. The whole original audio track set is used for the final remux.

## Motion and joins

- Set **multiplier** to 1 for source FPS, 2 for double, or 3 or 4 for higher rates. Both images and FPS from the motion node must feed Video Combine. At 1× you can remove the interpolation loader entirely if you do not have the weights.
- **cut_threshold** detects large mean RGB changes on a sample grid. It holds the outgoing frame across a detected cut. Raise it if rapid movement triggers false cuts or set it to 0 for uninterrupted RIFE.
- **chunk_seconds** controls the number of new frames per restoration window, rounded to the nearest `4n+1`. The starting points are 1 second for SeedVR2 and 6 seconds for H3. Lower it for large frames or high FPS. Shorter windows increase repeated work.
- **overlap_frames** is rounded down to a multiple of four and capped at half a window. The default **blend** joins predictions for the same timestamps from the two windows. **replace** uses the later window, as in v1.4. Temporary padding is discarded.
- RIFE runs after the join. One endpoint bridges consecutive batches. Only the last frame of the clip is held for the remaining output ticks. For `N` input frames at `F` fps and multiplier `M`, the result has `N × M` frames at `F × M` fps.

The helper retains overlap frames and one interpolation endpoint. ComfyUI, the VAE and the encoder still need memory for the current batch. Higher resolution and higher FPS increase host RAM as well as GPU requirements. For long queues with high host memory use, try ComfyUI's classic cache mode. Keep the VHS batch manager connected to both the loader and Video Combine.

## Output and audio

VHS encodes H.264 once at CRF 12 with `yuv420p10le` output. The stock VHS H.264 format feeds an 8-bit RGB pipe, so the 10-bit output format does not imply end-to-end 10-bit or HDR processing. For broader player support, choose `yuv420p`. ProRes is available through Video Combine for editing masters.

FFmpeg copies the encoded video and maps the original audio streams. MKV is the default. MP4 retries with AAC at 320 kb/s if stream copy fails. Temporary-file cleanup applies only to VHS files in ComfyUI's temp directory. The remux node reports the final asset to history.

Use constant-frame-rate sources. Variable-rate material is normalized to nominal FPS and may drift. Keep the loader's force rate, skips and frame cap at their defaults. To render a portion, trim the source with its audio first.

## Verification

Run `python -m unittest discover -s tests -v` with PyTorch and OpenCV installed for CPU checks of batch boundaries, fallback, timing, interruption recovery, sizing and graph wiring. The tests use deterministic substitutes for model inference. For a GPU check, render the same clip twice with only `dual_gpu` changed. Keep resolution, seed, overlap and FPS fixed. Verify the frame count, inspect motion across joins and check audio sync.

On two RTX 3090 Ti cards, a 100-frame, 1024 × 512 test clip at 24 fps took 98.2 s in v2.0 and 70.8 s in v2.1 dual mode. Both used the supplied 3B preset and produced 200 frames at 2048 × 1024 and 48 fps. All 100 restored and 200 interpolated frames matched exactly before encoding. Times include worker startup, VHS, RIFE and audio remux, excluding ComfyUI startup and comparison overhead. Results depend on clip length, memory pressure, hardware and runtime. Free VRAM can change native split decisions between runs.

<details>
<summary>Original v1.4 workflow</summary>

<img width="1829" height="860" alt="SeedVR2 Long Video v1.4 workflow" src="https://github.com/user-attachments/assets/272c2665-26fe-4799-a951-713aee37cb24" />

</details>
