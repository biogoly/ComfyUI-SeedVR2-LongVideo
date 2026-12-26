# Changelog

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
