# SeedVR2 Long Video for ComfyUI

Upscale video in overlapping batches, optionally increase the frame rate with native RIFE, and copy the original audio back to the finished file. The default SeedVR2 workflow doubles the width, height and frame rate. A 1920 × 1080 clip at 24 fps produces 3840 × 2160 at 48 fps.

[Get the v2.4 workflow](workflows/SeedVR2_LongVideo_RIFE_v2.4.json) · [Install](#install) · [Compare workflows](#choose-a-workflow)

## Arena comparison

**v2.4 keeps out-of-focus faces soft.** Look at the opening spectators at 1.5 seconds and the helmeted guard at 5.5 seconds. Both versions bring out their facial features. At 12 and 15 seconds, v2.3 adds sharp eyes and teeth to people in the blurred stands. With `preserve_original_focus` enabled, v2.4 skips those face edits and keeps the underlying upscale.

[Watch the side-by-side comparison](media/seedvr2-v2.4-arena.mp4?raw=true) · 6.75 seconds · 48 fps · Silent MP4 · 10.6 MiB

![Matching arena crops with v2.3 on the left and v2.4 on the right. The opening spectators and guard retain detail, while the lower stands and closing spectator stay soft in v2.4.](media/seedvr2-v2.4-arena.png)

Both runs used the **Crowd** preset with experimental reference off and the same 15 uncompressed SeedVR2 windows. The comparison shows matching crops at 2× magnification from the 1536 × 2688 outputs. The small image at left marks each crop in the full frame.

## Before and after

### General upscale and motion

**640 × 864 at 24 fps → 1280 × 1728 at 48 fps.** Compare the rider’s eyes at the start and the strands of hair and folds in his scrubs after landing. The full clip shows how the bed rails and wheels move through the flip.

![Matched crops at 0.000 and 7.667 seconds, with the original on the left and SeedVR2 v2.3 on the right](media/seedvr2-v2.3-upscale.png)

[Full side-by-side video](media/seedvr2-v2.3-upscale.mp4?raw=true) · 10.125 seconds · Silent MP4 · 8.3 MiB

### Background faces

**768 × 1344 at 24 fps → 1536 × 2688 at 48 fps.** Look at the white-haired spectator and the people beside him at 1.5 seconds, then the helmeted guard at 5.5 seconds. Face restoration can invent features in heavily blurred areas, so check expressions and likeness in motion.

![Spectators in an arena and a helmeted guard, with the original crops on the left and the SeedVR2 results on the right](media/seedvr2-background-faces.png)

[Opening spectators in motion](media/seedvr2-background-faces.mp4?raw=true) · 3 seconds · Silent MP4 · 1.0 MiB

These two original-to-upscale examples predate v2.4 focus protection. Both pair the same moments at the same display size. We resized the originals with Lanczos for comparison. In the videos, each 24 fps source frame appears twice alongside the 48 fps output.

## Choose a workflow

| Workflow | Use it for | Starting settings |
| --- | --- | --- |
| [SeedVR2 + RIFE v2.4](workflows/SeedVR2_LongVideo_RIFE_v2.4.json) | Keep defocused spectators soft while refining faces with visible detail | Quality, focus protection on, preview off, MP4 at CRF 18, reference off, dual GPU off |
| [SeedVR2 + RIFE v2.3](workflows/SeedVR2_LongVideo_RIFE_v2.3.json) | Tracking, crowds, moving textures and optional reference guidance | Quality, MP4 at CRF 18, reference off, dual GPU off |
| [SeedVR2 + RIFE v2.2](workflows/SeedVR2_LongVideo_RIFE_v2.2.json) | Wide shots, zoom-outs and fast movement | Optional small-face and motion refinement enabled, dual GPU off |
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
| v2.2 through v2.4 small faces | [facedetection/face_detection_yunet_2023mar.onnx](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| v2.2 through v2.4 small faces | [facerestore_models/GFPGANv1.4.pth](https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth) |

For H3, the included preset selects these files. Use the matching dropdowns if your filenames or LoRA subfolders differ.

- `diffusion_models/MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors`
- `vae/minimax_h3_lynnreal_light_vae_int8_convrot.safetensors`
- `vae/minimax_h3_audio_vae_fp32.safetensors`
- `latent_upscale_models/minimax_h3_latent_upscaler_3d_fp16_V2.safetensors`
- `loras/MMH3/open_h3_regenerate_2k_r256pp_bf16.safetensors`

Restart ComfyUI, refresh the browser, then open one of the workflow JSON files. Choose a video from `ComfyUI/input/` or use **choose video to upload**. Queue once and let VHS schedule the batches. Look for the finished video under `ComfyUI/output/video/`. A short representative clip is the best way to choose settings before a long render.

## Preserve focus in v2.4

Load **SeedVR2 + RIFE v2.4** and open **Quality, face detail and focus**. Start with **Crowd** for scenes with many people. Keep `preserve_original_focus` on for a shallow depth of field or a moving camera. The controls work with Quality, Crowd and Maximum when face refinement is enabled. They use the existing face models.

The workflow checks fine detail in each source face and the area around it. It also checks for blur along the face's direction of travel. It can skip a very soft face before GFPGAN runs. After blending a candidate, it checks whether the extra detail makes the face stand out from its surroundings. It can reduce or undo that face edit while retaining the underlying SeedVR2 and motion result.

The strength follows the face across batch boundaries and recovers gradually as detail returns. A second check on low-confidence detections helps reject patterns on clothing and scenery. Candidates skipped during these checks leave room for clearer faces. Uncertain focus blocks earlier reference detail even with `experimental_reference` enabled. Losing a match or detecting a scene cut resets the focus history.

Turn on `diagnostic_preview` to see a sample frame for each batch on the restoration node. The node keeps up to eight temporary preview images per run. Only these thumbnails carry marks.

| Marker | What happened |
| --- | --- |
| Green **F** | Full or nearly full blend after the usual face strength, size and confidence limits |
| Amber **P** | Partial blend, including the gradual start of a new track |
| Red **S** | Focus or detection checks skipped the edit |
| Blue **N** | The tracker left this candidate outside the face limit |

The preview labels eligible candidates. Faces the detector missed, rejected alignments and faces above the size cap may have no box. The filter estimates focus from visible texture. It can mistake low contrast for blur or treat compression noise as detail. Check a moving excerpt at normal playback speed. For a direct comparison with v2.3, turn off `preserve_original_focus` and keep the rest of the settings fixed. Older workflows keep their existing behavior.

## Choose a v2.3 or v2.4 preset

Use **Quality, face detail and focus** in v2.4 or **Quality preset and face controls** in v2.3. The supplied workflows connect one profile to both the restoration and frame rate nodes. Leave the older `detail_refiner` socket empty when using a profile.

| Preset | What runs | Automatic face limit |
| --- | --- | ---: |
| Fast | Original v2.1 path, without the detail pass | 0 |
| Balanced | v2.2 motion recovery and single-crop GFPGAN | 4 |
| Quality (default) | Adaptive face blending, persistent selection, batched restoration, motion compensation, texture stabilization and scene detection | 4 |
| Crowd | Quality plus overlapping detection tiles on larger inputs | 16 |
| Maximum | Crowd plus full SeedVR2 working dimensions on both GPUs | 16 |

Maximum overrides `processing_scale` to 1.0. The other presets respect that control (0.70 in the workflow). All five respect output scale, megapixel cap, frame rate, overlap and GPU mode. For Maximum, start with a short excerpt. Lower `chunk_seconds` if restoration runs out of memory.

**Crowds.** With `max_faces` at 0 the preset chooses the limit. Choose 1–32 to override it, or set `face_strength` to 0 to skip faces entirely. Crowd and Maximum scan the full image and, above 960 pixels on the longer source side, add enlarged views of overlapping 832-pixel tiles. Overlapping detections are merged before tracking. Detection runs on the input, so raising the output scale alone will not reveal additional faces. Tiny, occluded and strongly angled faces can still be missed or reconstructed incorrectly.

**Tracking and batches.** The tracker favors recent, confident matches. A brief gap may preserve selection priority, while a missing or ambiguous match drops image history. GFPGAN processes up to `face_batch_size` crops from the same frame at once (default 4, range 1–8). A CUDA out-of-memory error on a group retries smaller batches down to one crop. Raise the face limit to include more people. Lower the batch size to conserve VRAM.

**Motion and texture.** Quality, Crowd and Maximum align the previous frame to the current one with camera motion and local optical flow. Where both directions agree, a sharper neighboring edge can help recover fine detail. The same pass reduces variations on stationary texture. It keeps a single uncorrected detail plane to avoid repeated sharpening. Lower `temporal_strength` if a motion trail appears. Set `motion_strength` to 0 to disable both motion and texture work. Face strength backs off on clearer or larger faces.

**Experimental reference guidance is off by default.** Enable `experimental_reference` in Quality, Crowd or Maximum for a shot that begins with a clear view and pulls away. Each track can keep one earlier sharp observation for up to 96 source frames, including a face too large to restore. Regions of the eyes, brows and upper cheeks with agreeing features receive a small amount of aligned detail before GFPGAN. The mouth is excluded from direct reference transfer. No external image is required and no face database is saved. Missed detections, uncertain matches and detected cuts discard the reference. Large turns often result in zero assists. The console reports actual assists per batch. Review the face in motion because restoration can still change gaze or expression.

## Refine small faces and moving detail in v2.2

The **Fine detail · faces and motion** node runs after the overlapping windows are joined and before RIFE generates extra frames. Switch `enabled` off to compare with the v2.1 output at the same settings. Older workflows leave this input disconnected.

- **Small faces.** YuNet finds faces in the original frames. GFPGAN restores aligned crops and blends them into the upscale. The effect fades as faces approach `max_face_size` (112 pixels wide in the source). Raise this if larger faces also need help. Uncertain detections and strong profiles may be skipped. Up to `max_faces` (4) are processed per frame.
- **Likeness.** GFPGAN estimates missing features and can change eyes, expression or identity. Check the turn and the frames just after it in motion. If the result looks too strong, reduce `face_strength` from 0.80 to 0.55 or set it to 0 to skip faces.
- **Motion.** `motion_strength` (0.45) brings back fine edges from the source in moving regions. Set it to 0 to keep only face restoration. `temporal_strength` (0.35) controls how much aligned detail from the previous frame both passes can use where adjacent frames agree. Lower it if you see trails.

Motion refinement needs OpenCV with DIS optical flow. Face restoration also needs OpenCV's YuNet detector, Spandrel with GFPGAN support and both small-face weights listed above. Missing weights skip the face pass with a console message. Motion refinement can run independently. Both passes run in playback order on the primary process, including when two GPUs restore the SeedVR2 windows.

## Use two GPUs in v2.1 through v2.4

1. Make both NVIDIA GPUs visible to ComfyUI. On Windows with ComfyUI 0.46.0, use the launcher option `--cuda-device all`. Each card needs enough VRAM for an independent copy of the model and one window. The cards must have matching CUDA compute capability.
2. Open a SeedVR2 workflow from v2.1 onward and turn on **dual_gpu** in **Choose one or two GPUs**. Leave the native Load Diffusion Model and Load VAE nodes connected directly, with `weight_dtype` set to `default`. The switch starts off. Existing workflows keep their original behavior.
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
- **cut_threshold** controls when RIFE holds the outgoing frame across a cut. Fast, Balanced and older workflows use mean RGB change. Enhanced modes also check structure and camera translation to distinguish cuts from pans and exposure changes. A complete whiteout may still register as a cut. Raise this value if the video pauses in fast motion, or set it to 0 for uninterrupted RIFE. The refiner independently checks source frames at 0.35 to clear history on cuts.
- **chunk_seconds** controls the number of new frames per restoration window, rounded to the nearest `4n+1`. The starting points are 1 second for SeedVR2 and 6 seconds for H3. Lower it for large frames or high FPS. Shorter windows increase repeated work.
- **overlap_frames** is rounded down to a multiple of four and capped at half a window. The default **blend** joins predictions for the same timestamps from the two windows. **replace** uses the later window, as in v1.4. Temporary padding is discarded.
- RIFE runs after the join. One endpoint bridges consecutive batches. Only the last frame of the clip is held for the remaining output ticks. For `N` input frames at `F` fps and multiplier `M`, the result has `N × M` frames at `F × M` fps.

The helper retains overlap frames and one interpolation endpoint. ComfyUI, the VAE and the encoder still need memory for the current batch. Higher resolution and higher FPS increase host RAM as well as GPU requirements. For long queues with high host memory use, try ComfyUI's classic cache mode. Keep the VHS batch manager connected to both the loader and Video Combine.

## Output and audio

**v2.3 and v2.4 default to MP4 with H.264, 8-bit `yuv420p` and CRF 18** across all five presets. Adjust CRF in **Video quality and encoding**. Try 20 for a smaller upload or 16 for more detail. File size varies with motion, texture, resolution and frame rate. For the previous export settings, choose CRF 12 and `yuv420p10le`, then set **container** to `mkv` in **Restore original audio**. Older workflow files keep their saved settings.

VHS encodes the video once. FFmpeg copies the video through the final audio remux. MP4 uses fast start and retries with AAC at 320 kb/s if copying the source audio fails. For a site that requires AAC, choose `aac_320k` explicitly if the source audio uses another codec. For an editing master, select ProRes in Video Combine and set **container** to `same` for MOV. Temporary cleanup applies only to VHS files in ComfyUI's temp directory. The remux node reports the finished file to history.

Use constant-frame-rate sources. Variable-rate material is normalized to nominal FPS and may drift. Keep the loader's force rate, skips and frame cap at their defaults. To render a portion, trim the source with its audio first.

## Verification

Run `python -m unittest discover -s tests -v` with PyTorch and OpenCV installed for CPU checks of batch boundaries, fallback, timing, interruption recovery, sizing and graph wiring. The tests use deterministic substitutes for model inference. For a GPU check, render the same clip twice with only `dual_gpu` changed. Keep resolution, seed, overlap and FPS fixed. Verify the frame count, inspect motion across joins and check audio sync.

On two RTX 3090 Ti cards, a 100-frame, 1024 × 512 test clip at 24 fps took 98.2 s in v2.0 and 70.8 s in v2.1 dual mode. Both used the supplied 3B preset and produced 200 frames at 2048 × 1024 and 48 fps. All 100 restored and 200 interpolated frames matched exactly before encoding. Times include worker startup, VHS, RIFE and audio remux, excluding ComfyUI startup and comparison overhead. Results depend on clip length, memory pressure, hardware and runtime. Free VRAM can change native split decisions between runs.

<details>
<summary>Original v1.4 workflow</summary>

<img width="1829" height="860" alt="SeedVR2 Long Video v1.4 workflow" src="https://github.com/user-attachments/assets/272c2665-26fe-4799-a951-713aee37cb24" />

</details>
