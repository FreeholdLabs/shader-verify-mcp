# `shader-verify-mcp`

**Zero-dependency MCP server & GPU Shader Doctor for self-verifying WebGL2, WebGPU (WGSL), Three.js, and 3D Gaussian-Splat shaders.**

Coding models frequently write shaders that compile without syntax errors yet render a **pitch-black screen** or **white-out bloom** on real GPUs — triggered by `normalize(vec3(0.0))` `NaN` propagation across post-processing bloom passes, unclamped negative `pow(dot(...), k)` calls, `precision mediump float` IEEE-754 FP16 overflow (`> 65,504`) on mobile tile GPUs, or uncapped `3x` Retina `devicePixelRatio` fill blowups.

`shader-verify-mcp` closes that feedback loop locally in `< 80 ms` using **pure Python 3.9+ stdlib** (`shader_mcp.py`, zero `pip` packages) paired with a self-contained **SEP-1865 live WebGL2 GPU Compiler & `readPixels()` Biopsy HUD**.

- **Interactive Browser Lab (`< 300 ms` Static Space):** [huggingface.co/spaces/FreeholdLabs/webgl-shader-doctor](https://huggingface.co/spaces/FreeholdLabs/webgl-shader-doctor)
- **Architecture & Private Enclave Advisory:** [freeholdlabs.org](https://freeholdlabs.org) · [freeholdlabs.org/advisory](https://freeholdlabs.org/advisory)

---

## 5 MCP Tools + Live SEP-1865 GPU Doctor HUD

1. **`audit_glsl_wgsl_shader`** — Static & domain-math verifier across `#version 300 es` WebGL2 GLSL, WebGPU WGSL, and 3D Gaussian-Splatting (`Gaussian-Splat-Lite` / `.SPZ`) modifiers. Detects and auto-repairs:
   - `SHADER_NAN_NORMALIZE_ZERO` — zero-length `normalize()` poisoning bloom passes with `NaN`.
   - `SHADER_NAN_POW_NEGATIVE` — negative/zero base in `pow(x, y)` producing `NaN` black pixels.
   - `SHADER_FP16_MEDIUMP_OVERFLOW` — `precision mediump float` overflowing `65,504.0` on iOS/Android GPUs.
   - `SHADER_DIV_BY_ZERO` & `SHADER_INV_SQRT_DOMAIN` — unguarded dynamic denominators and `inversesqrt()`.
   - `SHADER_DYNAMIC_LOOP_BOUND` & `SHADER_UNBOUNDED_WHILE_LOOP` — ANGLE unroll blocks and GPU watchdog TDR risks.
   - `SHADER_DOUBLE_SRGB_GAMMA` — manual `1.0 / 2.2` gamma inside `SRGBColorSpace` pipelines.
   - `SHADER_MISSING_REDUCED_MOTION` — animated `uTime` shaders missing `uReducedMotion` damping.
2. **`audit_threejs_scene_budget`** — Catches uncapped `window.devicePixelRatio`, undisposed `.dispose()` VRAM leaks, uncompressed `GLTFLoader` setups (missing `MeshoptDecoder` / `KTX2Loader`), bare primitive hero anti-patterns, and missing `prefers-reduced-motion` render gates.
3. **`diagnose_render_frame_metrics`** — Classifies headless/browser `readPixels()` telemetry into `COMPILE_FAILURE`, `BLACK_FRAME_NAN_COLLAPSE`, `TRANSPARENT_CANVAS_WIPE`, `HDR_BLOOM_WHITEOUT`, `FRAME_BUDGET_BREACH`, or `FRAME_HEALTHY_60FPS`.
4. **`generate_safe_shader_harness`** — Emits a zero-dependency HTML5 WebGL2 offscreen compilation + `readPixels()` probe page exposing `window.__SHADER_BIOPSY__` JSON for Playwright/Chrome verification.
5. **`open_shader_doctor_hud`** — SEP-1865 MCP App (`ui://shader-verify/doctor-hud.html`, `mimeType: "text/html;profile=mcp-app"`, populating both `_meta.ui.resourceUri` and `_meta["ui/resourceUri"]` plus Antigravity `aux_pane` & `global` entrypoints). Compiles shaders on the real browser WebGL2 GPU, samples `readPixels()` luminance, and applies one-click NaN/FP16 auto-repairs.

---

## Quick Start

### 1. CLI Shader Audit & Auto-Repair
```bash
python3 shader_mcp.py --audit-file hero.frag --write-repaired hero.fixed.frag
```

### 2. Antigravity / MCP Configuration (`stdio` or Streamable HTTP)

**`stdio` mode:**
```json
{
  "mcpServers": {
    "shader-verify": {
      "command": "python3",
      "args": ["/path/to/shader-verify-mcp/shader_mcp.py"]
    }
  }
}
```

**Streamable HTTP mode (`python3 shader_mcp.py --http 8794`):**
Note: Antigravity's `~/.gemini/config/mcp_config.json` and `.agents/mcp_config.json` use **`"serverUrl"`** (not `"url"`) for Streamable HTTP endpoints:
```json
{
  "mcpServers": {
    "shader-verify": {
      "serverUrl": "http://127.0.0.1:8794/mcp"
    }
  }
}
```
You can also open the standalone GPU Doctor HUD directly at `http://127.0.0.1:8794/ui`.

### 3. Run Unit Tests
```bash
python3 -m unittest discover -s tests -v
```

---

## Licence & Provenance

MIT Licence · Copyright (c) 2026 FreeholdLabs.

*For independent third-party air-gap attestation, custom local MCP verification loops, or sovereign enclave deployment: [freeholdlabs.org/advisory](https://freeholdlabs.org/advisory) · `advisory@freeholdlabs.org`.*
