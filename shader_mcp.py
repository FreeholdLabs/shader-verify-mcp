#!/usr/bin/env python3
"""
shader-verify-mcp — Self-verifying WebGL2 / WebGPU / Three.js / Gaussian-Splat shader auditor,
deterministic NaN & FP16 auto-repairer, pixel-biopsy classifier, and SEP-1865 live GPU Doctor HUD.

By FreeholdLabs (https://github.com/FreeholdLabs) | MIT Licence
Supports BOTH stdio JSON-RPC (default) and Streamable HTTP (/mcp via --http <port>) plus CLI
file auditing (--audit-file) with zero pip dependencies (Python 3.9+ stdlib only).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import http.server
import json
import os
import re
import socketserver
import sys
import threading
import time
from typing import Any

SERVER_NAME = "shader-verify-mcp"
SERVER_VERSION = "1.0.0"
HUD_URI = "ui://shader-verify/doctor-hud.html"
HUD_MIME = "text/html;profile=mcp-app"

INLINE_HUD_META: dict[str, Any] = {
    "ui": {
        "resourceUri": HUD_URI,
        "visibility": ["model", "app"],
    },
    "ui/resourceUri": HUD_URI,
}

PANE_HUD_META: dict[str, Any] = {
    "ui": {
        "resourceUri": HUD_URI,
        "visibility": ["model", "app"],
    },
    "ui/resourceUri": HUD_URI,
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Shader Doctor HUD"},
            {"type": "global", "title": "Shader Doctor HUD"},
        ]
    },
}

APP_ONLY_META: dict[str, Any] = {
    "ui": {
        "visibility": ["app"],
    }
}

DEFAULT_BROKEN_SHADER = """#version 300 es
precision mediump float;
uniform vec2 uResolution;
uniform float uTime;
out vec4 fragColor;

void main() {
    vec2 uv = (gl_FragCoord.xy * 2.0 - uResolution.xy) / uResolution.y;
    vec3 dir = normalize(vec3(uv - uv, 0.0));
    float spec = pow(dot(uv, vec2(-1.0, -1.0)), 2.2);
    float ring = 0.08 / abs(length(uv) - 0.0);
    float grain = fract(sin(dot(uv, vec2(12.9898, 78.233))) * 43758.5453);
    vec3 col = vec3(0.22, 0.74, 0.97) * (ring + max(spec, 0.0) + dir.z * 0.0 + grain * 0.03);
    col = pow(col, vec3(1.0 / 2.2));
    fragColor = vec4(col, 1.0);
}
"""

DEFAULT_CLEAN_SHADER = """#version 300 es
precision highp float;
uniform vec2 uResolution;
uniform float uTime;
uniform float uReducedMotion;
out vec4 fragColor;

void main() {
    vec2 safeRes = max(uResolution, vec2(1.0));
    vec2 uv = (gl_FragCoord.xy * 2.0 - safeRes.xy) / max(safeRes.y, 1.0);
    float t = uTime * (1.0 - clamp(uReducedMotion, 0.0, 1.0) * 0.92);
    float r = length(uv);
    float wave = 0.52 + 0.07 * sin(r * 9.0 - t * 2.2);
    float shell = 0.035 / max(abs(r - wave), 1e-3);
    vec3 n = normalize(vec3(uv, 0.65) + vec3(0.0, 0.0, 1e-5));
    vec3 lightDir = normalize(vec3(0.45, 0.62, 0.64));
    float fresnel = pow(max(1.0 - max(dot(n, lightDir), 0.0), 0.0), 2.4);
    vec3 base = vec3(0.03, 0.05, 0.09) + vec3(0.22, 0.74, 0.97) * min(shell, 1.35);
    base += vec3(0.13, 0.77, 0.37) * fresnel * 0.35;
    fragColor = vec4(clamp(base, 0.0, 1.0), 1.0);
}
"""

# ---------------------------------------------------------------------------
# Shader Static Pathology & Auto-Repair Engine (GLSL / WGSL / Splat Modifiers)
# ---------------------------------------------------------------------------

DIV_DYNAMIC_RE = re.compile(
    r"/\s*(abs\s*\([^;/{}]+\)|length\s*\([^()]*\)|dot\s*\([^;/{}]+\)|uResolution\.[xy]|resolution\.[xy])"
)
MEDIUMP_RE = re.compile(r"precision\s+mediump\s+float\s*;")
FP16_OVERFLOW_CONST_RE = re.compile(r"\b([6-9]\d{4}|\d{6,})(?:\.\d+)?\b")
DYNAMIC_FOR_RE = re.compile(r"\bfor\s*\([^;]*;\s*[A-Za-z_]\w*\s*[<>=!]+\s*([A-Za-z_]\w*)\s*;")
WHILE_RE = re.compile(r"\bwhile\s*\(")
DOUBLE_GAMMA_RE = re.compile(r"pow\s*\([^;]*1\.0\s*/\s*2\.2\s*\)")
TIME_UNIFORM_RE = re.compile(r"\b(uTime|iTime|u_time|time)\b")
REDUCED_MOTION_RE = re.compile(r"\b(uReducedMotion|u_reduced_motion|reducedMotion)\b")
NONZERO_CONST_VEC_RE = re.compile(r"^vec[234]\s*\(\s*([-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)*)\s*\)$")


def _iter_func_calls(source: str, func_names: tuple[str, ...]) -> list[tuple[int, int, str, list[str]]]:
    """Locate balanced-parenthesis calls for `func_names`, returning (start, end, fn_name, top_level_args)."""
    pattern = re.compile(r"\b(" + "|".join(re.escape(n) for n in func_names) + r")\s*\(")
    results: list[tuple[int, int, str, list[str]]] = []
    pos = 0
    n = len(source)
    while pos < n:
        m = pattern.search(source, pos)
        if not m:
            break
        fn_name = m.group(1)
        open_idx = m.end() - 1
        depth = 0
        i = open_idx
        args: list[str] = []
        arg_start = open_idx + 1
        while i < n:
            ch = source[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    args.append(source[arg_start:i].strip())
                    results.append((m.start(), i + 1, fn_name, args))
                    break
            elif ch == "," and depth == 1:
                args.append(source[arg_start:i].strip())
                arg_start = i + 1
            i += 1
        pos = m.end()
    return results


def _replace_func_calls(source: str, func_names: tuple[str, ...], replacer) -> str:
    """Bottom-up balanced-parenthesis call rewriter supporting nested calls cleanly."""
    calls = _iter_func_calls(source, func_names)
    if not calls:
        return source
    # Rewrite outermost non-overlapping calls first, or bottom-up non-overlapping
    filtered: list[tuple[int, int, str, list[str]]] = []
    last_end = -1
    for start, end, fn_name, args in calls:
        if start >= last_end:
            filtered.append((start, end, fn_name, args))
            last_end = end
    out = source
    for start, end, fn_name, args in reversed(filtered):
        out = out[:start] + replacer(fn_name, args, out[start:end]) + out[end:]
    return out


def _is_provably_nonzero_const_vec(arg: str) -> bool:
    m = NONZERO_CONST_VEC_RE.match(arg.strip())
    if not m:
        return False
    nums = [float(x.strip()) for x in m.group(1).split(",")]
    return any(abs(v) > 1e-7 for v in nums)


def detect_shader_dialect(source: str) -> str:
    if "@fragment" in source or "@vertex" in source or "@compute" in source or "fn main" in source:
        return "wgsl"
    if "gsplat" in source.lower() or "splatcenter" in source.lower() or "cov3d" in source.lower():
        return "glsl-gaussian-splat"
    if "#version 300 es" in source:
        return "glsl-webgl2"
    return "glsl"


def _find_line(source: str, match_start: int) -> int:
    return source.count("\n", 0, match_start) + 1


def audit_shader_source(
    shader_code: str,
    stage: str = "fragment",
    auto_repair: bool = True,
    srgb_output_pipeline: bool = True,
) -> dict[str, Any]:
    """
    Audit GLSL / WGSL / Gaussian-Splat shader source for silent NaN black-frame traps,
    mobile FP16 mediump overflow, unguarded zero divisions, dynamic loop locks, double-gamma,
    and missing reduced-motion damping. Optionally emits deterministic auto-repaired code.
    """
    src = shader_code or ""
    dialect = detect_shader_dialect(src)
    findings: list[dict[str, Any]] = []
    repaired = src

    # 1. FP16 mediump overflow trap
    m_med = MEDIUMP_RE.search(src)
    has_big_const = bool(FP16_OVERFLOW_CONST_RE.search(src))
    if m_med:
        sev = "CRITICAL" if has_big_const else "WARN"
        findings.append({
            "rule_id": "SHADER_FP16_MEDIUMP_OVERFLOW",
            "severity": sev,
            "line": _find_line(src, m_med.start()),
            "message": (
                "precision mediump float overflows IEEE-754 FP16 (>65504.0) to Inf/NaN on mobile tile GPUs"
                + (" (large hash/timer constant detected in shader)." if has_big_const else ".")
            ),
            "fix": "Upgrade fragment precision header to `precision highp float;`.",
        })
        if auto_repair:
            repaired = MEDIUMP_RE.sub("precision highp float;", repaired)

    # 2. Unguarded normalize(...) -> NaN black-pixel bloom poison when vector length == 0
    for start, _end, _fn, args in _iter_func_calls(src, ("normalize",)):
        if not args:
            continue
        arg = args[0]
        if "1e-" in arg or "0.000" in arg or "max(" in arg or _is_provably_nonzero_const_vec(arg):
            continue
        findings.append({
            "rule_id": "SHADER_NAN_NORMALIZE_ZERO",
            "severity": "CRITICAL",
            "line": _find_line(src, start),
            "message": f"`normalize({arg})` emits `NaN` if input vector evaluates to zero length, poisoning bloom passes to black.",
            "fix": "Add an epsilon bias or length guard before normalisation.",
        })
    if auto_repair and dialect != "wgsl":
        def _fix_norm(_fn: str, args: list[str], orig: str) -> str:
            if not args:
                return orig
            arg = args[0]
            if "1e-" in arg or "0.000" in arg or "max(" in arg or _is_provably_nonzero_const_vec(arg):
                return orig
            if arg.startswith("vec2") or ("vec2" in arg and "vec3" not in arg):
                return f"normalize(({arg}) + vec2(1e-6))"
            return f"normalize(({arg}) + vec3(0.0, 0.0, 1e-6))"

        repaired = _replace_func_calls(repaired, ("normalize",), _fix_norm)

    # 3. Double-sRGB gamma check BEFORE pow negative clamping so we distinguish manual gamma
    has_three_tonemap = "<tonemapping_fragment>" in src or "<colorspace_fragment>" in src
    for m in DOUBLE_GAMMA_RE.finditer(src):
        if srgb_output_pipeline or has_three_tonemap:
            findings.append({
                "rule_id": "SHADER_DOUBLE_SRGB_GAMMA",
                "severity": "WARN",
                "line": _find_line(src, m.start()),
                "message": "Manual `1.0 / 2.2` gamma encode detected; combine carefully with Three.js SRGBColorSpace to avoid washed-out midtones.",
                "fix": "Remove manual `pow(col, vec3(1.0/2.2))` when renderer.outputColorSpace is SRGBColorSpace.",
            })

    # 4. pow(base, exp) with potentially negative/zero base -> undefined / NaN in GLSL & WGSL
    for start, _end, _fn, args in _iter_func_calls(src, ("pow",)):
        if len(args) != 2:
            continue
        base_expr, exp_expr = args[0], args[1]
        if base_expr.startswith(("max(", "clamp(", "abs(", "vec3(max(")):
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?", base_expr) and float(base_expr) > 0.0:
            continue
        findings.append({
            "rule_id": "SHADER_NAN_POW_NEGATIVE",
            "severity": "CRITICAL",
            "line": _find_line(src, start),
            "message": f"`pow({base_expr}, {exp_expr})` has an unclamped base; negative values produce `NaN` black pixels across GPUs.",
            "fix": f"Clamp base non-negative: `pow(max({base_expr}, 0.0), {exp_expr})`.",
        })
    if auto_repair:
        def _fix_pow(_fn: str, args: list[str], orig: str) -> str:
            if len(args) != 2:
                return orig
            base_expr, exp_expr = args[0], args[1]
            if base_expr.startswith(("max(", "clamp(", "abs(", "vec3(max(")):
                return orig
            if re.fullmatch(r"\d+(?:\.\d+)?", base_expr) and float(base_expr) > 0.0:
                return orig
            return f"pow(max({base_expr}, 0.0), {exp_expr})"

        repaired = _replace_func_calls(repaired, ("pow",), _fix_pow)

    # 5. Dynamic division by zero (/ abs(...), / length(...), / uResolution.y)
    for m in DIV_DYNAMIC_RE.finditer(src):
        denom = m.group(1).strip()
        findings.append({
            "rule_id": "SHADER_DIV_BY_ZERO",
            "severity": "HIGH",
            "line": _find_line(src, m.start()),
            "message": f"Division by `{denom}` without positive floor risks `Inf`/`NaN` blow-up at singularity or 0x0 resize.",
            "fix": f"Wrap denominator in `max({denom}, 1e-4)`.",
        })
    if auto_repair:
        repaired = DIV_DYNAMIC_RE.sub(lambda m: f"/ max({m.group(1).strip()}, 1e-4)", repaired)

    # 6. Unguarded inversesqrt(...)
    for start, _end, fn_name, args in _iter_func_calls(src, ("inversesqrt", "inverseSqrt")):
        if not args:
            continue
        arg = args[0]
        if "max(" in arg or "1e-" in arg:
            continue
        findings.append({
            "rule_id": "SHADER_INV_SQRT_DOMAIN",
            "severity": "HIGH",
            "line": _find_line(src, start),
            "message": f"`{fn_name}({arg})` requires strictly positive input (`x > 0.0`) to prevent `Inf`/`NaN`.",
            "fix": f"Use `{fn_name}(max({arg}, 1e-6))`.",
        })
    if auto_repair:
        repaired = _replace_func_calls(
            repaired,
            ("inversesqrt", "inverseSqrt"),
            lambda fn, args, orig: orig if (not args or "max(" in args[0] or "1e-" in args[0]) else f"{fn}(max({args[0]}, 1e-6))",
        )

    # 7. Dynamic loop bounds / while loops
    for m in DYNAMIC_FOR_RE.finditer(src):
        bound_var = m.group(1)
        if not bound_var.isupper():
            findings.append({
                "rule_id": "SHADER_DYNAMIC_LOOP_BOUND",
                "severity": "WARN",
                "line": _find_line(src, m.start()),
                "message": f"Dynamic loop upper bound `{bound_var}` blocks static unrolling on older mobile ANGLE drivers and risks TDR stalls.",
                "fix": "Cap loop with a compile-time constant (`const int MAX_STEPS = 64`) and `break` inside.",
            })
    for m in WHILE_RE.finditer(src):
        findings.append({
            "rule_id": "SHADER_UNBOUNDED_WHILE_LOOP",
            "severity": "HIGH",
            "line": _find_line(src, m.start()),
            "message": "`while (...)` loop detected in shader; can trigger GPU watchdog TDR resets if exit condition drifts.",
            "fix": "Replace `while` with a bounded `for (int i = 0; i < MAX_ITER; ++i)` loop.",
        })

    # 8. Motion accessibility damper check when time uniform drives shader
    if TIME_UNIFORM_RE.search(src) and not REDUCED_MOTION_RE.search(src):
        findings.append({
            "rule_id": "SHADER_MISSING_REDUCED_MOTION",
            "severity": "WARN",
            "line": 1,
            "message": "Time-animated shader lacks a `uReducedMotion` uniform damper for `prefers-reduced-motion: reduce` users.",
            "fix": "Expose `uniform float uReducedMotion;` and attenuate velocity/amplitude when `uReducedMotion > 0.5`.",
        })

    # Compute deterministic 0-100 safety score
    penalty = 0
    for f in findings:
        if f["severity"] == "CRITICAL":
            penalty += 28
        elif f["severity"] == "HIGH":
            penalty += 16
        else:
            penalty += 7
    score = max(0, 100 - penalty)
    status = "PASS" if score >= 85 and not any(f["severity"] == "CRITICAL" for f in findings) else "FAIL"

    diff_text = ""
    if auto_repair and repaired != src:
        diff_text = "".join(
            difflib.unified_diff(
                src.splitlines(keepends=True),
                repaired.splitlines(keepends=True),
                fromfile=f"{stage}.orig",
                tofile=f"{stage}.repaired",
            )
        )

    sha256 = hashlib.sha256(src.encode("utf-8", errors="replace")).hexdigest()[:16]
    return {
        "status": status,
        "safety_score": score,
        "dialect": dialect,
        "stage": stage,
        "source_sha256_16": sha256,
        "findings_count": len(findings),
        "critical_count": sum(1 for f in findings if f["severity"] == "CRITICAL"),
        "findings": findings,
        "auto_repaired": bool(auto_repair and repaired != src),
        "repaired_shader": repaired if auto_repair else src,
        "unified_diff": diff_text,
    }


def audit_threejs_scene(scene_code: str) -> dict[str, Any]:
    """Audit Three.js / WebGPU / Gaussian-Splat scene code for VRAM leaks, DPR blowups, and pipeline gaps."""
    code = scene_code or ""
    findings: list[dict[str, Any]] = []

    if "devicePixelRatio" in code and "Math.min" not in code:
        findings.append({
            "rule_id": "SCENE_UNCAPPED_DPR",
            "severity": "HIGH",
            "message": "`window.devicePixelRatio` used without `Math.min(window.devicePixelRatio, 2)` — triples fragment fill cost on 3x mobile OLED displays.",
            "fix": "Use `renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));`.",
        })

    allocs = re.findall(r"new\s+(?:THREE\.)?(\w*(?:Geometry|Material|RenderTarget))\b", code)
    if allocs and ".dispose(" not in code:
        findings.append({
            "rule_id": "SCENE_VRAM_DISPOSE_LEAK",
            "severity": "HIGH",
            "message": f"Allocated GPU objects ({', '.join(sorted(set(allocs))[:4])}) without any `.dispose()` teardown lifecycle.",
            "fix": "Dispose geometries, materials, textures, and renderTargets on unmount/route transitions.",
        })

    raw_prims = re.findall(r"\b(BoxGeometry|RoundedBoxGeometry|IcosahedronGeometry|TorusGeometry)\b", code)
    has_asset_pipeline = any(k in code for k in ("GLTFLoader", "KTX2Loader", "RGBELoader", "EXRLoader", "SplatMesh", ".spz", ".glb"))
    if raw_prims and not has_asset_pipeline:
        findings.append({
            "rule_id": "SCENE_BARE_PRIMITIVE_HERO",
            "severity": "WARN",
            "message": f"Raw procedural primitives ({', '.join(sorted(set(raw_prims)))}) detected without sculpted GLB/SPZ asset loader or studio HDRI/EXR environment.",
            "fix": "Pair sculpted Meshopt+KTX2 `.glb` or `.spz` Gaussian Splat assets with PMREM studio EXR lighting.",
        })

    if "GLTFLoader" in code and not any(k in code for k in ("MeshoptDecoder", "DRACOLoader", "KTX2Loader")):
        findings.append({
            "rule_id": "SCENE_UNCOMPRESSED_GLTF",
            "severity": "WARN",
            "message": "`GLTFLoader` instantiated without `MeshoptDecoder` or `KTX2Loader` GPU texture compression.",
            "fix": "Attach `loader.setMeshoptDecoder(MeshoptDecoder)` and `KTX2Loader` to keep payload <= 2 MB.",
        })

    if ("requestAnimationFrame" in code or "setAnimationLoop" in code) and "prefers-reduced-motion" not in code:
        findings.append({
            "rule_id": "SCENE_NO_REDUCED_MOTION_GATE",
            "severity": "WARN",
            "message": "Continuous render loop lacks a `matchMedia('(prefers-reduced-motion: reduce)')` check or static fallback path.",
            "fix": "Gate continuous camera/shader motion on `prefers-reduced-motion` and pause hidden tabs via `document.hidden`.",
        })

    penalty = sum(22 if f["severity"] == "HIGH" else 10 for f in findings)
    score = max(0, 100 - penalty)
    return {
        "status": "PASS" if score >= 80 and not any(f["severity"] == "HIGH" for f in findings) else "WARN",
        "budget_score": score,
        "findings_count": len(findings),
        "findings": findings,
    }


def diagnose_frame_telemetry(metrics: dict[str, Any]) -> dict[str, Any]:
    """Classify headless/browser WebGL2/WebGPU pixel-readback & compile metrics into actionable verdicts."""
    compiled = bool(metrics.get("compiled", True))
    info_log = str(metrics.get("compile_log") or "").strip()
    mean_luma = float(metrics.get("mean_luminance", 0.18))
    max_luma = float(metrics.get("max_luminance", 0.85))
    nan_count = int(metrics.get("nan_or_inf_count", 0))
    opaque_black = float(metrics.get("opaque_black_ratio", 0.0))
    alpha_zero = float(metrics.get("alpha_zero_ratio", 0.0))
    fps_p5 = float(metrics.get("fps_p5", 60.0))

    if not compiled or "ERROR:" in info_log.upper():
        return {
            "verdict": "COMPILE_FAILURE",
            "healthy": False,
            "root_cause": f"GPU driver rejected shader compilation: {info_log or 'syntax/link error'}.",
            "recommended_action": "Run `audit_glsl_wgsl_shader` with `auto_repair=true` and inspect the reported line number.",
        }
    if nan_count > 0 or (opaque_black >= 0.985 and max_luma < 0.01):
        return {
            "verdict": "BLACK_FRAME_NAN_COLLAPSE",
            "healthy": False,
            "root_cause": (
                f"Frame collapsed to black (`opaque_black_ratio={opaque_black:.3f}`, `nan_or_inf_count={nan_count}`). "
                "Typically caused by `normalize(vec3(0.0))`, negative `pow()`, division by zero, or uninitialised uniforms."
            ),
            "recommended_action": "Clamp `pow()` bases, epsilon-bias `normalize()`, and verify `uResolution` is non-zero before first draw.",
        }
    if alpha_zero >= 0.985:
        return {
            "verdict": "TRANSPARENT_CANVAS_WIPE",
            "healthy": False,
            "root_cause": f"`{alpha_zero * 100:.1f}%` of pixels rendered with `alpha == 0.0`, producing an invisible canvas over page background.",
            "recommended_action": "Ensure `fragColor.a` is clamped `> 0.0` or premultiplied blending matches `alpha: true` context config.",
        }
    if mean_luma >= 0.96:
        return {
            "verdict": "HDR_BLOOM_WHITEOUT",
            "healthy": False,
            "root_cause": f"Frame saturated to white (`mean_luminance={mean_luma:.3f}`), indicating FP16 `mediump` overflow or unclamped emissive gain before tone mapping.",
            "recommended_action": "Switch to `precision highp float;` and apply ACES Filmic / `clamp(col, 0.0, 1.0)`.",
        }
    if fps_p5 < 50.0:
        return {
            "verdict": "FRAME_BUDGET_BREACH",
            "healthy": False,
            "root_cause": f"5th-percentile frame rate dropped to `{fps_p5:.1f} FPS` (>20 ms frame time).",
            "recommended_action": "Cap `devicePixelRatio` at `2.0`, reduce raymarch/splat overdraw steps, and pre-bake procedural noise into a texture.",
        }
    return {
        "verdict": "FRAME_HEALTHY_60FPS",
        "healthy": True,
        "root_cause": f"Shader compiled cleanly and rendered balanced luminance (`mean={mean_luma:.3f}`, `max={max_luma:.3f}`, `P5={fps_p5:.1f} FPS`).",
        "recommended_action": "Ready for visual sign-off and reduced-motion verification.",
    }


def build_offscreen_webgl2_harness(fragment_shader: str, width: int = 320, height: int = 180) -> str:
    """Return a standalone zero-dependency HTML5 WebGL2 compile + readPixels biopsy harness."""
    escaped_frag = json.dumps(fragment_shader)
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"/><title>FreeholdLabs WebGL2 Shader Biopsy Harness</title></head>
<body style="margin:0;background:#070a10;color:#f8fafc;font-family:monospace;padding:16px;">
<canvas id="gl" width="{int(width)}" height="{int(height)}" style="border:1px solid #1e293b;border-radius:8px;"></canvas>
<pre id="out">Running GPU biopsy...</pre>
<script>
(function() {{
  const fragSrc = {escaped_frag};
  const vertSrc = `#version 300 es
  in vec2 aPos;
  void main() {{ gl_Position = vec4(aPos, 0.0, 1.0); }}`;
  const canvas = document.getElementById("gl");
  const gl = canvas.getContext("webgl2", {{preserveDrawingBuffer: true}});
  if (!gl) {{
    window.__SHADER_BIOPSY__ = {{compiled: false, compile_log: "WebGL2 unavailable"}};
    document.getElementById("out").textContent = JSON.stringify(window.__SHADER_BIOPSY__, null, 2);
    return;
  }}
  function compile(type, src) {{
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    return {{shader: s, ok: gl.getShaderParameter(s, gl.COMPILE_STATUS), log: gl.getShaderInfoLog(s) || ""}};
  }}
  const vs = compile(gl.VERTEX_SHADER, vertSrc);
  const fs = compile(gl.FRAGMENT_SHADER, fragSrc);
  if (!vs.ok || !fs.ok) {{
    window.__SHADER_BIOPSY__ = {{compiled: false, compile_log: (vs.log + "\\n" + fs.log).trim()}};
    document.getElementById("out").textContent = JSON.stringify(window.__SHADER_BIOPSY__, null, 2);
    return;
  }}
  const prog = gl.createProgram();
  gl.attachShader(prog, vs.shader);
  gl.attachShader(prog, fs.shader);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {{
    window.__SHADER_BIOPSY__ = {{compiled: false, compile_log: gl.getProgramInfoLog(prog) || "Link failed"}};
    document.getElementById("out").textContent = JSON.stringify(window.__SHADER_BIOPSY__, null, 2);
    return;
  }}
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 3,-1, -1,3]), gl.STATIC_DRAW);
  gl.useProgram(prog);
  const loc = gl.getAttribLocation(prog, "aPos");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const uRes = gl.getUniformLocation(prog, "uResolution");
  const uTime = gl.getUniformLocation(prog, "uTime");
  const uRM = gl.getUniformLocation(prog, "uReducedMotion");
  if (uRes) gl.uniform2f(uRes, canvas.width, canvas.height);
  if (uTime) gl.uniform1f(uTime, 1.25);
  if (uRM) gl.uniform1f(uRM, 0.0);
  const t0 = performance.now();
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  const px = new Uint8Array(canvas.width * canvas.height * 4);
  gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, px);
  const dtMs = Math.max(0.05, performance.now() - t0);
  let sumL = 0, maxL = 0, black = 0, alphaZero = 0;
  const n = canvas.width * canvas.height;
  for (let i = 0; i < px.length; i += 4) {{
    const l = (0.2126 * px[i] + 0.7152 * px[i+1] + 0.0722 * px[i+2]) / 255.0;
    sumL += l;
    if (l > maxL) maxL = l;
    if (px[i+3] === 0) alphaZero++;
    else if (l < 0.008) black++;
  }}
  window.__SHADER_BIOPSY__ = {{
    compiled: true,
    compile_log: "",
    mean_luminance: Number((sumL / n).toFixed(4)),
    max_luminance: Number(maxL.toFixed(4)),
    opaque_black_ratio: Number((black / n).toFixed(4)),
    alpha_zero_ratio: Number((alphaZero / n).toFixed(4)),
    draw_readback_ms: Number(dtMs.toFixed(3)),
    fps_p5: Number(Math.min(120, 1000.0 / Math.max(dtMs, 8.333)).toFixed(1))
  }};
  document.getElementById("out").textContent = JSON.stringify(window.__SHADER_BIOPSY__, null, 2);
}})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# SEP-1865 Interactive WebGL2 GPU Doctor HUD (Self-Contained Single HTML)
# ---------------------------------------------------------------------------

DOCTOR_HUD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Shader Doctor HUD · FreeholdLabs</title>
<style>
  :root {
    --bg: #070a10;
    --panel: #0d131f;
    --elev: #11192a;
    --border: #1e293b;
    --cyan: #38bdf8;
    --green: #22c55e;
    --red: #ef4444;
    --amber: #f59e0b;
    --text: #f8fafc;
    --muted: #94a3b8;
    --dim: #64748b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: 'Geist', var(--font-sans, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif);
    padding: 14px;
    line-height: 1.45;
  }
  .mono { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace; }
  .shell {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
  }
  .top {
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
    padding-bottom: 12px; border-bottom: 1px solid var(--border); flex-wrap: wrap;
  }
  .eyebrow { color: var(--cyan); font-size: 10.5px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; }
  .title { font-size: 16px; font-weight: 800; margin-top: 2px; }
  .badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 700;
    border: 1px solid rgba(56, 189, 248, 0.35); background: rgba(56, 189, 248, 0.12); color: var(--cyan);
  }
  .badge.pass { border-color: rgba(34,197,94,0.4); background: rgba(34,197,94,0.14); color: var(--green); }
  .badge.fail { border-color: rgba(239,68,68,0.4); background: rgba(239,68,68,0.14); color: var(--red); }
  .metrics {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 9px; margin-top: 12px;
  }
  @media (max-width: 680px) { .metrics { grid-template-columns: repeat(2, 1fr); } }
  .card {
    background: #070b13; border: 1px solid var(--border); border-radius: 9px; padding: 9px 11px;
  }
  .k { font-size: 10px; color: var(--dim); font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; }
  .v { font-size: 15.5px; font-weight: 800; margin-top: 3px; }
  .split {
    display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 12px; margin-top: 12px;
  }
  @media (max-width: 720px) { .split { grid-template-columns: 1fr; } }
  textarea {
    width: 100%; min-height: 195px; background: #05080d; color: #e2e8f0;
    border: 1px solid var(--border); border-radius: 9px; padding: 10px;
    font-size: 11.5px; line-height: 1.45; resize: vertical;
  }
  canvas {
    width: 100%; height: 156px; background: #030508; border: 1px solid var(--border);
    border-radius: 9px; display: block;
  }
  .btns { display: flex; gap: 7px; flex-wrap: wrap; margin-top: 8px; }
  button {
    background: #070b13; color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 11px; font-size: 11.5px; font-weight: 600; cursor: pointer;
  }
  button:hover { border-color: var(--cyan); color: var(--cyan); }
  button.primary { background: rgba(56,189,248,0.14); border-color: rgba(56,189,248,0.45); color: var(--cyan); }
  .findings {
    margin-top: 12px; border-top: 1px solid var(--border); padding-top: 10px; font-size: 12px;
  }
  .f-item {
    padding: 6px 9px; border-radius: 7px; background: #070b13; border: 1px solid var(--border);
    margin-bottom: 6px;
  }
  .sev-CRITICAL { color: var(--red); font-weight: 800; }
  .sev-HIGH { color: var(--amber); font-weight: 800; }
  .sev-WARN { color: var(--cyan); font-weight: 700; }
</style>
</head>
<body>
<div class="shell">
  <div class="top">
    <div>
      <div class="eyebrow">FreeholdLabs · Self-Verifying 3D Shader Loop</div>
      <div class="title">WebGL2 / WGSL / Gaussian-Splat Doctor HUD</div>
    </div>
    <span class="badge mono" id="verdictBadge">READY</span>
  </div>

  <div class="metrics">
    <div class="card"><div class="k">Static Safety</div><div class="v mono" id="mScore">100 / 100</div></div>
    <div class="card"><div class="k">GPU Compile</div><div class="v mono" id="mCompile">PASS</div></div>
    <div class="card"><div class="k">Mean Luma</div><div class="v mono" id="mLuma">0.000</div></div>
    <div class="card"><div class="k">Black Pixel %</div><div class="v mono" id="mBlack">0.0%</div></div>
  </div>

  <div class="split">
    <div>
      <textarea id="shaderBox" class="mono" spellcheck="false"></textarea>
      <div class="btns">
        <button class="primary mono" id="compileBtn">Compile &amp; Biopsy GPU</button>
        <button class="mono" id="repairBtn">Auto-Repair NaN / FP16</button>
        <button class="mono" id="brokenBtn">Load NaN Trap</button>
        <button class="mono" id="cleanBtn">Load Clean Glass</button>
      </div>
    </div>
    <div>
      <canvas id="glCanvas" width="320" height="180"></canvas>
      <div class="card mono" style="margin-top:8px;font-size:11px;color:var(--muted);" id="gpuLog">
        GPU readPixels() probe standing by…
      </div>
    </div>
  </div>

  <div class="findings" id="findingsBox"></div>
</div>

<script>
(function() {
  const BROKEN = `#version 300 es
precision mediump float;
uniform vec2 uResolution;
uniform float uTime;
out vec4 fragColor;
void main() {
  vec2 uv = (gl_FragCoord.xy * 2.0 - uResolution.xy) / uResolution.y;
  vec3 dir = normalize(vec3(0.0));
  float badPow = pow(-0.35, 2.2);
  vec3 col = vec3(0.22, 0.74, 0.97) * (0.04 / abs(length(uv) - 0.42)) + dir + badPow;
  fragColor = vec4(col, 1.0);
}`;

  const CLEAN = `#version 300 es
precision highp float;
uniform vec2 uResolution;
uniform float uTime;
uniform float uReducedMotion;
out vec4 fragColor;
void main() {
  vec2 res = max(uResolution, vec2(1.0));
  vec2 uv = (gl_FragCoord.xy * 2.0 - res.xy) / max(res.y, 1.0);
  float t = uTime * (1.0 - clamp(uReducedMotion, 0.0, 1.0) * 0.9);
  float r = length(uv);
  float ring = 0.035 / max(abs(r - (0.48 + 0.05 * sin(r * 10.0 - t * 2.0))), 1e-3);
  vec3 n = normalize(vec3(uv, 0.7) + vec3(0.0, 0.0, 1e-6));
  float rim = pow(max(1.0 - abs(n.z), 0.0), 2.2);
  vec3 col = vec3(0.03, 0.05, 0.09) + vec3(0.22, 0.74, 0.97) * min(ring, 1.3) + vec3(0.13, 0.77, 0.37) * rim * 0.4;
  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}`;

  let rpcId = 1;
  const pending = new Map();
  let lastRepaired = "";

  function post(msg) {
    if (window.parent && window.parent !== window) window.parent.postMessage(msg, "*");
  }

  function sendRequest(method, params) {
    const id = rpcId++;
    return new Promise((resolve, reject) => {
      pending.set(id, {resolve, reject});
      post({jsonrpc: "2.0", id, method, params: params || {}});
      setTimeout(() => {
        if (pending.has(id)) { pending.delete(id); reject(new Error("RPC timeout")); }
      }, 4000);
    });
  }

  function notifySize() {
    const h = Math.ceil(document.documentElement.scrollHeight || document.body.scrollHeight || 420);
    const w = Math.ceil(document.documentElement.scrollWidth || 680);
    post({jsonrpc: "2.0", method: "ui/notifications/size-changed", params: {width: w, height: h}});
  }

  const canvas = document.getElementById("glCanvas");
  const gl = canvas.getContext("webgl2", {preserveDrawingBuffer: true});
  let activeProg = null;
  let rafId = null;

  function runGpuCompileAndProbe(fragSrc) {
    if (!gl) {
      document.getElementById("mCompile").textContent = "NO GL2";
      document.getElementById("gpuLog").textContent = "WebGL2 context unavailable in this frame.";
      return;
    }
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    const vertSrc = `#version 300 es
    in vec2 aPos;
    void main() { gl_Position = vec4(aPos, 0.0, 1.0); }`;

    function comp(type, src) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      return {s, ok: gl.getShaderParameter(s, gl.COMPILE_STATUS), log: gl.getShaderInfoLog(s) || ""};
    }
    const vs = comp(gl.VERTEX_SHADER, vertSrc);
    const fs = comp(gl.FRAGMENT_SHADER, fragSrc);
    if (!vs.ok || !fs.ok) {
      document.getElementById("mCompile").textContent = "FAIL";
      document.getElementById("mCompile").style.color = "var(--red)";
      document.getElementById("gpuLog").textContent = (vs.log + " " + fs.log).trim();
      setBadge("COMPILE FAIL", false);
      return;
    }
    const prog = gl.createProgram();
    gl.attachShader(prog, vs.s);
    gl.attachShader(prog, fs.s);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      document.getElementById("mCompile").textContent = "LINK FAIL";
      document.getElementById("gpuLog").textContent = gl.getProgramInfoLog(prog) || "Link error";
      setBadge("LINK FAIL", false);
      return;
    }
    activeProg = prog;
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 3,-1, -1,3]), gl.STATIC_DRAW);
    gl.useProgram(prog);
    const loc = gl.getAttribLocation(prog, "aPos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 1.0 : 0.0;
    function drawAt(sec) {
      if (activeProg !== prog) return;
      gl.useProgram(prog);
      const uRes = gl.getUniformLocation(prog, "uResolution");
      const uTime = gl.getUniformLocation(prog, "uTime");
      const uRM = gl.getUniformLocation(prog, "uReducedMotion");
      if (uRes) gl.uniform2f(uRes, canvas.width, canvas.height);
      if (uTime) gl.uniform1f(uTime, sec);
      if (uRM) gl.uniform1f(uRM, reduced);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    drawAt(1.2);
    const px = new Uint8Array(canvas.width * canvas.height * 4);
    gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, px);
    let sumL = 0, black = 0;
    const total = canvas.width * canvas.height;
    for (let i = 0; i < px.length; i += 4) {
      const l = (0.2126 * px[i] + 0.7152 * px[i+1] + 0.0722 * px[i+2]) / 255.0;
      sumL += l;
      if (l < 0.008) black++;
    }
    const meanL = sumL / total;
    const blackPct = (black / total) * 100.0;
    document.getElementById("mCompile").textContent = "PASS";
    document.getElementById("mCompile").style.color = "var(--green)";
    document.getElementById("mLuma").textContent = meanL.toFixed(3);
    document.getElementById("mBlack").textContent = blackPct.toFixed(1) + "%";

    if (blackPct >= 98.5) {
      document.getElementById("mBlack").style.color = "var(--red)";
      document.getElementById("gpuLog").textContent =
        "BLACK FRAME COLLAPSE: 98.5%+ black pixels detected (NaN poison from normalize(0) or negative pow).";
      setBadge("BLACK FRAME / NaN", false);
    } else {
      document.getElementById("mBlack").style.color = "var(--green)";
      document.getElementById("gpuLog").textContent =
        `GPU pixel biopsy healthy: mean luma ${meanL.toFixed(3)}, non-black ${(100 - blackPct).toFixed(1)}%.`;
      setBadge("GPU VERIFIED", true);
      if (!reduced) {
        const tStart = performance.now();
        function loop() {
          if (activeProg !== prog) return;
          drawAt((performance.now() - tStart) * 0.001 + 1.2);
          rafId = requestAnimationFrame(loop);
        }
        rafId = requestAnimationFrame(loop);
      }
    }
  }

  function setBadge(label, ok) {
    const b = document.getElementById("verdictBadge");
    b.textContent = label;
    b.className = "badge mono " + (ok ? "pass" : "fail");
  }

  function clientQuickRepair(src) {
    return src
      .replace(/precision\s+mediump\s+float\s*;/g, "precision highp float;")
      .replace(/normalize\s*\(\s*vec3\(0\.0\)\s*\)/g, "normalize(vec3(0.0, 0.0, 1e-6))")
      .replace(/normalize\s*\(([^()]+)\)/g, (m, a) => (a.includes("1e-") ? m : `normalize((${a}) + vec3(0.0, 0.0, 1e-6))`))
      .replace(/pow\s*\(\s*([^,()]+|\([^()]*\))\s*,\s*([^,()]+|\([^()]*\))\s*\)/g, (m, b, e) =>
        b.trim().startsWith("max(") ? m : `pow(max(${b.trim()}, 0.0), ${e.trim()})`
      )
      .replace(/\/\s*(abs\s*\([^()]+\)|length\s*\([^()]+\)|uResolution\.[xy])/g, "/ max($1, 1e-4)");
  }

  function renderStructured(sc) {
    if (!sc) return;
    const audit = sc.audit || sc;
    if (audit.safety_score !== undefined) {
      document.getElementById("mScore").textContent = `${audit.safety_score} / 100`;
      document.getElementById("mScore").style.color = audit.safety_score >= 85 ? "var(--green)" : "var(--red)";
    }
    if (audit.repaired_shader) lastRepaired = audit.repaired_shader;
    if (sc.shader_source) {
      document.getElementById("shaderBox").value = sc.shader_source;
      runGpuCompileAndProbe(sc.shader_source);
    }
    const fBox = document.getElementById("findingsBox");
    const list = audit.findings || [];
    if (list.length) {
      fBox.innerHTML = list.map(f =>
        `<div class="f-item"><span class="mono sev-${f.severity}">[${f.severity}]</span> ` +
        `<strong class="mono">${f.rule_id}</strong> (L${f.line || 1}): ${String(f.message).replace(/</g, "&lt;")}</div>`
      ).join("");
    } else {
      fBox.innerHTML = `<div class="f-item mono" style="color:var(--green);">0 static shader hazards detected.</div>`;
    }
    notifySize();
  }

  document.getElementById("compileBtn").addEventListener("click", async () => {
    const src = document.getElementById("shaderBox").value;
    runGpuCompileAndProbe(src);
    try {
      const r = await sendRequest("tools/call", {name: "audit_glsl_wgsl_shader", arguments: {shader_code: src, auto_repair: true}});
      if (r && r.structuredContent) renderStructured(r.structuredContent);
    } catch (_e) {}
  });

  document.getElementById("repairBtn").addEventListener("click", async () => {
    const cur = document.getElementById("shaderBox").value;
    let fixed = lastRepaired && lastRepaired !== cur ? lastRepaired : clientQuickRepair(cur);
    try {
      const r = await sendRequest("tools/call", {name: "audit_glsl_wgsl_shader", arguments: {shader_code: cur, auto_repair: true}});
      if (r && r.structuredContent && r.structuredContent.audit && r.structuredContent.audit.repaired_shader) {
        fixed = r.structuredContent.audit.repaired_shader;
      }
    } catch (_e) {}
    document.getElementById("shaderBox").value = fixed;
    runGpuCompileAndProbe(fixed);
  });

  document.getElementById("brokenBtn").addEventListener("click", () => {
    document.getElementById("shaderBox").value = BROKEN;
    runGpuCompileAndProbe(BROKEN);
  });

  document.getElementById("cleanBtn").addEventListener("click", () => {
    document.getElementById("shaderBox").value = CLEAN;
    document.getElementById("mScore").textContent = "100 / 100";
    document.getElementById("mScore").style.color = "var(--green)";
    document.getElementById("findingsBox").innerHTML = `<div class="f-item mono" style="color:var(--green);">0 static shader hazards detected.</div>`;
    runGpuCompileAndProbe(CLEAN);
  });

  window.addEventListener("message", (ev) => {
    const msg = ev.data;
    if (!msg || msg.jsonrpc !== "2.0") return;
    if (msg.id !== undefined && (msg.result !== undefined || msg.error !== undefined)) {
      const p = pending.get(msg.id);
      if (p) {
        pending.delete(msg.id);
        if (msg.error) p.reject(msg.error);
        else p.resolve(msg.result);
      }
      return;
    }
    if (msg.method === "ping") {
      post({jsonrpc: "2.0", id: msg.id, result: {}});
      return;
    }
    if (msg.method === "ui/notifications/tool-result" && msg.params && msg.params.structuredContent) {
      renderStructured(msg.params.structuredContent);
    }
  });

  document.getElementById("shaderBox").value = CLEAN;
  runGpuCompileAndProbe(CLEAN);

  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => notifySize()).observe(document.body);
  }

  sendRequest("ui/initialize", {
    protocolVersion: "2026-01-26",
    appInfo: {name: "Shader Doctor HUD", version: "1.0.0"},
    appCapabilities: {}
  }).then(() => {
    post({jsonrpc: "2.0", method: "ui/notifications/initialized", params: {}});
    notifySize();
  }).catch(() => notifySize());
})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# MCP JSON-RPC Server (stdio + Streamable HTTP /mcp + /ui preview)
# ---------------------------------------------------------------------------

class ShaderVerifyMCPServer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.audits_run = 0
        self.last_audit: dict[str, Any] = audit_shader_source(DEFAULT_CLEAN_SHADER, auto_repair=False)
        self.last_shader: str = DEFAULT_CLEAN_SHADER

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "audit_glsl_wgsl_shader",
                "title": "Audit & Auto-Repair GLSL / WGSL / Gaussian-Splat Shader",
                "description": (
                    "Detect silent GPU black-frame NaN poisons (`normalize(0)`, negative `pow`, zero division, `inversesqrt`), "
                    "mobile FP16 `mediump` overflow, dynamic loop locks, double-gamma, and missing reduced-motion damping. "
                    "Returns a 0-100 safety score and deterministic auto-repaired shader code."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "shader_code": {"type": "string", "description": "GLSL, WGSL, or Gaussian-Splat modifier source."},
                        "stage": {"type": "string", "default": "fragment", "description": "Shader stage (fragment, vertex, compute, splat)."},
                        "auto_repair": {"type": "boolean", "default": True, "description": "Emit deterministic repaired shader & unified diff."},
                        "srgb_output_pipeline": {"type": "boolean", "default": True, "description": "Whether host renderer applies sRGB output encoding."},
                    },
                    "required": ["shader_code"],
                },
                "_meta": INLINE_HUD_META,
            },
            {
                "name": "audit_threejs_scene_budget",
                "title": "Audit Three.js / WebGPU / Gaussian-Splat Scene Lifecycle & Budget",
                "description": (
                    "Scan Three.js / WebGPU / Gaussian-Splat scene JS/TS code for uncapped mobile `devicePixelRatio`, "
                    "undisposed VRAM leaks, uncompressed GLTF loaders, raw primitive anti-patterns, and missing reduced-motion gates."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "scene_code": {"type": "string", "description": "JavaScript or TypeScript Three.js / WebGPU scene module."},
                    },
                    "required": ["scene_code"],
                },
                "_meta": INLINE_HUD_META,
            },
            {
                "name": "diagnose_render_frame_metrics",
                "title": "Diagnose Headless / Browser GPU Frame Readback Telemetry",
                "description": (
                    "Classify `readPixels()` / WebGPU frame telemetry (`compiled`, `compile_log`, `mean_luminance`, "
                    "`opaque_black_ratio`, `alpha_zero_ratio`, `nan_or_inf_count`, `fps_p5`) into root-cause verdicts."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "compiled": {"type": "boolean", "default": True},
                        "compile_log": {"type": "string", "default": ""},
                        "mean_luminance": {"type": "number", "default": 0.18},
                        "max_luminance": {"type": "number", "default": 0.85},
                        "opaque_black_ratio": {"type": "number", "default": 0.0},
                        "alpha_zero_ratio": {"type": "number", "default": 0.0},
                        "nan_or_inf_count": {"type": "integer", "default": 0},
                        "fps_p5": {"type": "number", "default": 60.0},
                    },
                },
                "_meta": INLINE_HUD_META,
            },
            {
                "name": "generate_safe_shader_harness",
                "title": "Generate Standalone HTML5 WebGL2 Offscreen Biopsy Harness",
                "description": (
                    "Emit a zero-dependency HTML5 WebGL2 offscreen compile + `readPixels()` luminance/black-frame harness "
                    "exposing `window.__SHADER_BIOPSY__` JSON for automated browser verification."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "fragment_shader": {"type": "string", "description": "WebGL2 `#version 300 es` fragment shader."},
                        "width": {"type": "integer", "default": 320},
                        "height": {"type": "integer", "default": 180},
                    },
                    "required": ["fragment_shader"],
                },
            },
            {
                "name": "open_shader_doctor_hud",
                "title": "Shader Doctor HUD",
                "description": "Open the interactive WebGL2 GPU Shader Compiler, Pixel Biopsy & NaN Auto-Repair HUD.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "shader_code": {"type": "string", "description": "Optional initial shader code to load in the HUD."},
                    },
                },
                "_meta": PANE_HUD_META,
            },
            {
                "name": "refresh_shader_doctor",
                "title": "Refresh Shader Doctor Session State",
                "description": "App-only refresh helper returning latest shader audit snapshot.",
                "inputSchema": {"type": "object", "properties": {}},
                "_meta": APP_ONLY_META,
            },
        ]

    def handle_rpc(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method", "")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        if msg_id is None and method.startswith("notifications/"):
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"listChanged": False},
                        "extensions": {
                            "io.modelcontextprotocol/ui": {
                                "mimeTypes": [HUD_MIME],
                            }
                        },
                    },
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": self.list_tools()}}

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "resources": [
                        {
                            "uri": HUD_URI,
                            "name": "WebGL2 / WGSL Shader Doctor HUD",
                            "description": "Interactive SEP-1865 WebGL2 GPU compiler, pixel-luminance biopsy & NaN auto-repair canvas.",
                            "mimeType": HUD_MIME,
                            "_meta": {"ui": {"prefersBorder": False}},
                        }
                    ]
                },
            }

        if method == "resources/read":
            uri = params.get("uri")
            if uri != HUD_URI:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "contents": [
                        {
                            "uri": HUD_URI,
                            "mimeType": HUD_MIME,
                            "text": DOCTOR_HUD_HTML,
                            "_meta": {"ui": {"prefersBorder": False}},
                        }
                    ]
                },
            }

        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            t0 = time.perf_counter()

            if name == "audit_glsl_wgsl_shader":
                code = str(args.get("shader_code") or DEFAULT_CLEAN_SHADER)
                res = audit_shader_source(
                    shader_code=code,
                    stage=str(args.get("stage") or "fragment"),
                    auto_repair=bool(args.get("auto_repair", True)),
                    srgb_output_pipeline=bool(args.get("srgb_output_pipeline", True)),
                )
                with self._lock:
                    self.audits_run += 1
                    self.last_audit = res
                    self.last_shader = code
                lines = [
                    f"Shader Audit [{res['status']}] · Score {res['safety_score']}/100 · Dialect: {res['dialect']} · Findings: {res['findings_count']} (Critical: {res['critical_count']})",
                ]
                for f in res["findings"]:
                    lines.append(f"- [{f['severity']}] {f['rule_id']} (line {f['line']}): {f['message']}")
                if res["auto_repaired"]:
                    lines.append(f"\nAuto-Repair Patch Applied:\n```diff\n{res['unified_diff'].strip()}\n```")
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": "\n".join(lines)}],
                        "structuredContent": {
                            "tool": name,
                            "shader_source": code,
                            "audit": res,
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        },
                    },
                }

            if name == "audit_threejs_scene_budget":
                res = audit_threejs_scene(str(args.get("scene_code") or ""))
                lines = [f"Scene Lifecycle & Budget [{res['status']}] · Score {res['budget_score']}/100 · Findings: {res['findings_count']}"]
                for f in res["findings"]:
                    lines.append(f"- [{f['severity']}] {f['rule_id']}: {f['message']} Fix: {f['fix']}")
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": "\n".join(lines)}],
                        "structuredContent": {"tool": name, "scene_audit": res},
                    },
                }

            if name == "diagnose_render_frame_metrics":
                res = diagnose_frame_telemetry(args)
                summary = f"Frame Biopsy [{res['verdict']}] (healthy={res['healthy']}): {res['root_cause']} Action: {res['recommended_action']}"
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": summary}],
                        "structuredContent": {"tool": name, "diagnosis": res, "metrics": args},
                    },
                }

            if name == "generate_safe_shader_harness":
                frag = str(args.get("fragment_shader") or DEFAULT_CLEAN_SHADER)
                html = build_offscreen_webgl2_harness(
                    frag,
                    width=int(args.get("width", 320)),
                    height=int(args.get("height", 180)),
                )
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": html}],
                        "structuredContent": {"tool": name, "bytes": len(html.encode("utf-8"))},
                    },
                }

            if name in ("open_shader_doctor_hud", "refresh_shader_doctor"):
                code = str(args.get("shader_code") or self.last_shader or DEFAULT_CLEAN_SHADER)
                audit = audit_shader_source(code, auto_repair=True)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": f"Shader Doctor HUD ready · Score {audit['safety_score']}/100 ({audit['findings_count']} findings).",
                            }
                        ],
                        "structuredContent": {
                            "tool": name,
                            "shader_source": code,
                            "audit": audit,
                            "audits_run": self.audits_run,
                        },
                    },
                }

            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }

        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_http_handler(mcp_server: ShaderVerifyMCPServer):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                raw = json.dumps({"status": "ok", "server": SERVER_NAME, "version": SERVER_VERSION}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path.startswith("/ui"):
                raw = DOCTOR_HUD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(405, "Use POST /mcp for Streamable HTTP JSON-RPC or GET /ui")

        def do_POST(self) -> None:
            if not self.path.startswith("/mcp"):
                self.send_error(404, "Endpoint is /mcp")
                return
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if isinstance(body, list):
                responses = [r for m in body if (r := mcp_server.handle_rpc(m)) is not None]
                if not responses:
                    self.send_response(202)
                    self.end_headers()
                    return
                raw = json.dumps(responses, ensure_ascii=False).encode("utf-8")
            else:
                resp = mcp_server.handle_rpc(body)
                if resp is None:
                    self.send_response(202)
                    self.end_headers()
                    return
                raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return Handler


def run_stdio(mcp_server: ShaderVerifyMCPServer) -> int:
    for line in sys.stdin:
        s = line.strip()
        if not s:
            continue
        try:
            msg = json.loads(s)
        except json.JSONDecodeError:
            continue
        resp = mcp_server.handle_rpc(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="shader-verify-mcp — WebGL2/WGSL/Gaussian-Splat MCP auditor & GPU Doctor HUD.")
    ap.add_argument("--http", type=int, default=None, help="Serve Streamable HTTP on 127.0.0.1:<port>/mcp (+ /ui)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host for --http mode (default 127.0.0.1)")
    ap.add_argument("--audit-file", default=None, help="Audit a shader file from CLI and print JSON report")
    ap.add_argument("--write-repaired", default=None, help="Optional output path for auto-repaired shader in --audit-file mode")
    args = ap.parse_args()

    if args.audit_file:
        with open(args.audit_file, "r", encoding="utf-8") as fh:
            src = fh.read()
        report = audit_shader_source(src, auto_repair=True)
        if args.write_repaired:
            with open(args.write_repaired, "w", encoding="utf-8") as out:
                out.write(report["repaired_shader"])
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        return 0 if report["status"] == "PASS" else 1

    server = ShaderVerifyMCPServer()
    if args.http is not None:
        httpd = ThreadedHTTPServer((args.host, args.http), make_http_handler(server))
        sys.stderr.write(f"{SERVER_NAME} v{SERVER_VERSION} listening on http://{args.host}:{args.http}/mcp (HUD: /ui)\n")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
        return 0

    return run_stdio(server)


if __name__ == "__main__":
    raise SystemExit(main())
