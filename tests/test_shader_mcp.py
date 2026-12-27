"""In-process unit and SEP-1865 compliance tests for shader-verify-mcp."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import shader_mcp


class TestShaderVerifyMCP(unittest.TestCase):
    def test_sep1865_handshake_resources_and_empty_pane_launch(self) -> None:
        srv = shader_mcp.ShaderVerifyMCPServer()

        init_res = srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
        caps = init_res["result"]["capabilities"]
        self.assertIn("resources", caps)
        self.assertEqual(
            caps["extensions"]["io.modelcontextprotocol/ui"]["mimeTypes"],
            ["text/html;profile=mcp-app"],
        )

        tools_res = srv.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = {t["name"]: t for t in tools_res["result"]["tools"]}
        for tname in (
            "audit_glsl_wgsl_shader",
            "audit_threejs_scene_budget",
            "diagnose_render_frame_metrics",
            "open_shader_doctor_hud",
        ):
            self.assertIn(tname, tools)
            meta = tools[tname]["_meta"]
            self.assertEqual(meta["ui"]["resourceUri"], "ui://shader-verify/doctor-hud.html")
            self.assertEqual(meta["ui/resourceUri"], "ui://shader-verify/doctor-hud.html")

        eps = tools["open_shader_doctor_hud"]["_meta"]["com.google.antigravity/ui"]["entrypoints"]
        self.assertTrue(any(ep["type"] == "aux_pane" for ep in eps))

        # Antigravity entrypoint launches pass {} arguments
        pane_res = srv.handle_rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "open_shader_doctor_hud", "arguments": {}}})
        self.assertIn("Shader Doctor HUD ready", pane_res["result"]["content"][0]["text"])
        self.assertEqual(pane_res["result"]["structuredContent"]["audit"]["status"], "PASS")

        res_read = srv.handle_rpc({"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": "ui://shader-verify/doctor-hud.html"}})
        c0 = res_read["result"]["contents"][0]
        self.assertEqual(c0["mimeType"], "text/html;profile=mcp-app")
        self.assertIn("ui/initialize", c0["text"])
        self.assertIn("webgl2", c0["text"])
        self.assertIn("#070a10", c0["text"])

    def test_broken_nan_fp16_shader_detected_and_auto_repaired(self) -> None:
        report = shader_mcp.audit_shader_source(shader_mcp.DEFAULT_BROKEN_SHADER, auto_repair=True)
        self.assertEqual(report["status"], "FAIL")
        rule_ids = {f["rule_id"] for f in report["findings"]}
        self.assertIn("SHADER_FP16_MEDIUMP_OVERFLOW", rule_ids)
        self.assertIn("SHADER_NAN_NORMALIZE_ZERO", rule_ids)
        self.assertIn("SHADER_NAN_POW_NEGATIVE", rule_ids)
        self.assertIn("SHADER_DIV_BY_ZERO", rule_ids)
        self.assertTrue(report["auto_repaired"])
        self.assertIn("precision highp float;", report["repaired_shader"])

        # Re-auditing the repaired shader after adding uReducedMotion must lift all criticals
        repaired_plus_rm = report["repaired_shader"].replace(
            "uniform float uTime;",
            "uniform float uTime;\nuniform float uReducedMotion;",
        )
        second = shader_mcp.audit_shader_source(repaired_plus_rm, auto_repair=False, srgb_output_pipeline=False)
        self.assertEqual(second["critical_count"], 0)
        self.assertEqual(second["status"], "PASS")

    def test_clean_reference_shader_scores_100(self) -> None:
        clean = shader_mcp.audit_shader_source(shader_mcp.DEFAULT_CLEAN_SHADER, auto_repair=False)
        self.assertEqual(clean["status"], "PASS")
        self.assertEqual(clean["safety_score"], 100)
        self.assertEqual(clean["findings_count"], 0)

    def test_threejs_scene_budget_and_frame_telemetry_verdicts(self) -> None:
        leaky_scene = """
        const renderer = new THREE.WebGLRenderer();
        renderer.setPixelRatio(window.devicePixelRatio);
        const geo = new THREE.BoxGeometry(1, 1, 1);
        const mat = new THREE.ShaderMaterial({fragmentShader: fs});
        const loader = new GLTFLoader();
        function loop() { requestAnimationFrame(loop); renderer.render(scene, camera); }
        """
        sc = shader_mcp.audit_threejs_scene(leaky_scene)
        rids = {f["rule_id"] for f in sc["findings"]}
        self.assertIn("SCENE_UNCAPPED_DPR", rids)
        self.assertIn("SCENE_VRAM_DISPOSE_LEAK", rids)
        self.assertIn("SCENE_UNCOMPRESSED_GLTF", rids)
        self.assertIn("SCENE_NO_REDUCED_MOTION_GATE", rids)

        black_diag = shader_mcp.diagnose_frame_telemetry({"compiled": True, "opaque_black_ratio": 0.999, "max_luminance": 0.0})
        self.assertEqual(black_diag["verdict"], "BLACK_FRAME_NAN_COLLAPSE")
        self.assertFalse(black_diag["healthy"])

        healthy_diag = shader_mcp.diagnose_frame_telemetry({"compiled": True, "mean_luminance": 0.24, "max_luminance": 0.91, "fps_p5": 60.0})
        self.assertEqual(healthy_diag["verdict"], "FRAME_HEALTHY_60FPS")
        self.assertTrue(healthy_diag["healthy"])

    def test_harness_cli_and_static_space_frontmatter(self) -> None:
        harness = shader_mcp.build_offscreen_webgl2_harness(shader_mcp.DEFAULT_CLEAN_SHADER)
        self.assertIn("window.__SHADER_BIOPSY__", harness)
        self.assertIn("readPixels", harness)

        with tempfile.TemporaryDirectory() as td:
            in_p = os.path.join(td, "broken.frag")
            out_p = os.path.join(td, "repaired.frag")
            with open(in_p, "w", encoding="utf-8") as fh:
                fh.write(shader_mcp.DEFAULT_BROKEN_SHADER)
            proc = subprocess.run(
                [sys.executable, os.path.join(os.path.dirname(__file__), "..", "shader_mcp.py"), "--audit-file", in_p, "--write-repaired", out_p],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)
            parsed = json.loads(proc.stdout)
            self.assertEqual(parsed["status"], "FAIL")
            with open(out_p, "r", encoding="utf-8") as fh:
                self.assertIn("precision highp float;", fh.read())

        space_rm = os.path.join(os.path.dirname(__file__), "..", "huggingface-space", "README.md")
        with open(space_rm, "r", encoding="utf-8") as fh:
            rm_txt = fh.read()
        for line in rm_txt.splitlines():
            if line.startswith("short_description:"):
                desc = line.split(":", 1)[1].strip()
                self.assertLessEqual(len(desc), 60)


if __name__ == "__main__":
    unittest.main()
