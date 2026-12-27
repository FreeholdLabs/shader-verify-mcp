---
title: WebGL2 & WGSL Shader Doctor
emoji: 🎛️
colorFrom: blue
colorTo: green
sdk: static
pinned: true
license: mit
short_description: Client-side WebGL2 shader compiler & NaN black-frame doctor
---

# WebGL2 / WGSL / Gaussian-Splat Shader Doctor

100% browser-local WebGL2 GPU compiler, `readPixels()` black-frame & NaN bloom-poison detector, and deterministic auto-repair playground for [`FreeholdLabs/shader-verify-mcp`](https://github.com/FreeholdLabs/shader-verify-mcp).

- **Zero Server Round-Trips:** Compiles shaders directly on your local GPU via WebGL2 in `< 80 ms` and measures real framebuffer luminance and black-pixel collapse ratios.
- **One-Click Auto-Repair:** Fixes `normalize(vec3(0.0))` `NaN` poisons, negative `pow()` bases, unguarded zero divisions, and mobile `precision mediump float` FP16 overflow.
- **Private Enclave Advisory:** [freeholdlabs.org/advisory](https://freeholdlabs.org/advisory)
