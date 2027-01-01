# Changelog

## v2.4

- Added a separate workflow with focus protection on by default in Quality, Crowd and Maximum. Existing workflows retain their saved behavior.
- Added checks for source detail, nearby texture and directional motion blur. The workflow reduces the final blend if a face would look disproportionately sharp.
- Added a second check for uncertain detections on aligned crops. Clearer faces can use the slots freed by early skips.
- Made face detail return gradually as focus improves. The tracker discards stale texture through defocus and blocks experimental reference guidance on uncertain frames.
- Added an optional thumbnail preview with full, partial, skipped and unselected face markers. The saved video stays clean.

## v2.3

- Changed the v2.3 upload defaults to MP4 with 8-bit H.264 (`yuv420p`) at CRF 18. New audio remux nodes default to MP4. MP4 files use fast start, with no second video encode. Previously saved MKV workflows still work.
- Added a separate workflow with Fast, Balanced, Quality, Crowd and Maximum presets. Fast and Balanced retain the v2.1 and v2.2 paths.
- Added overlapping face detection tiles, duplicate suppression, track-aware selection for up to 32 faces, adaptive blending and batched GFPGAN with smaller retries on CUDA memory pressure.
- Added optional guidance from a sharper earlier view on the same face track. Disabled by default. Uncertain matches and cuts clear the reference.
- Added motion-compensated recovery from the previous frame, stationary texture stabilization and scene detection for cuts, camera pans and exposure changes.
- Preserved optional two-GPU window scheduling, single-GPU fallback, output sizing, frame rate and audio remux.

## v2.2 (included with v2.3)

- Added a separate SeedVR2 + RIFE workflow with optional small-face restoration and motion detail recovery before interpolation. The v2.1 workflow remains available.
- Added a size limit, face count limit and strength controls for GFPGAN. Uncertain face alignments fade out or skip restoration. Missing face weights leave motion refinement available.
- Added motion compensation and a temporal strength control. Both passes process joined frames in order, including across batch boundaries and paired GPU windows.

## v2.1

- Added an optional dual-GPU SeedVR2 workflow. Two NVIDIA GPUs can restore consecutive windows concurrently with the original overlap, seed and quality settings.
- Added automatic single-GPU fallback for unsupported configurations and worker failures. The primary finishes pending work in source order.
- Preserved the v2.0 and v1.4 workflows. Updated the VHS batch display and added tests for paired windows, failures, cancellation and workflow wiring.

## v2.0

- Added a SeedVR2 workflow with independent working and delivery sizes, a source blend, fine contrast recovery and automatic latent splitting.
- Added an optional H3 Regen2K workflow with audio conditioning aligned to each overlapping window.
- Added native RIFE at 2–4× FPS, a 1× passthrough, cut detection, interpolation across batch boundaries and a single end hold for timing.
- Added a smooth join between restorations of the same timestamps. Existing workflows retain the original replacement behavior.
- Improved the upload button, batch-size display, probe fallback, fresh-run behavior and final video history entry. Temporary cleanup leaves saved VHS files alone.
- Kept the v1.4 workflow and its original node IDs.

## v1.4

- H.264 `yuv420p10le` / CRF 12 is now the default streamed video output.
- Documentation now focuses on duration-independent VRAM usage and practical HD → 4K upscale.
- ProRes is documented as an optional editing/intermediate output rather than the main path.
- `chunk_seconds` now resolves to the nearest valid SeedVR2 `4n+1` batch size.
- Updated embedded workflow instructions, output prefix, and group titles.
- Original-audio remux remains a video stream-copy; no second video encode.
