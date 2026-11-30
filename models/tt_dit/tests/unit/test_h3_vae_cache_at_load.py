# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only: the H3 VAE cache is keyed by the checkpoint's content and the decoder loads at model load."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from test_h3_audio_ccl_preparation import methods

PIPE = "pipelines/minimax_h3/pipeline_minimax_h3.py"
VAE = "models/vae/minimax_h3/vae_minimax_h3.py"


def pipeline(weights_dir):
    ns = {"json": json, "Path": Path, "MODEL_NAME": "m", "conv3d_blocking_hash": lambda m: ""}
    cls = type("P", (), methods(PIPE, "MiniMaxH3Pipeline", {"_safetensors_files", "_vae_spec"}, ns))
    obj = cls()
    obj.weights_dir = Path(weights_dir)
    obj.vae_parallel_config = "dp"
    obj.mesh_device = SimpleNamespace(shape=(4, 8))
    obj.vae_ccl_manager = object()
    obj._vae = SimpleNamespace(get_module_subfolder=lambda m: "vae_decoder_t1_h2_w3", state_for=lambda m: {})
    return obj


class H3VaeCacheAtLoad(unittest.TestCase):
    def test_sources_are_the_sharded_vae_files(self):
        with tempfile.TemporaryDirectory() as d:
            vae = Path(d) / "vae"
            vae.mkdir()
            (vae / "diffusion_pytorch_model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "s2.safetensors", "b": "s1.safetensors", "c": "s1.safetensors"}})
            )
            p = pipeline(d)
            self.assertEqual(p._safetensors_files("vae"), [vae / "s1.safetensors", vae / "s2.safetensors"])
            spec = p._vae_spec(object())
            self.assertEqual(spec["subfolder"], "vae_decoder_t1_h2_w3")
            self.assertEqual(spec["sources"], [vae / "s1.safetensors", vae / "s2.safetensors"])
            self.assertIs(spec["ccl_manager"], p.vae_ccl_manager)

    def test_single_file_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            vae = Path(d) / "vae"
            vae.mkdir()
            p = pipeline(d)
            with self.assertRaises(FileNotFoundError):
                p._safetensors_files("vae")
            (vae / "diffusion_pytorch_model.safetensors").write_bytes(b"")
            self.assertEqual(p._safetensors_files("vae"), [vae / "diffusion_pytorch_model.safetensors"])

    def test_load_decoder_loads_the_decoder_subfolder(self):
        cls = type("V", (), methods(VAE, "MiniMaxH3Vae", {"load_decoder", "get_module_subfolder"}, {}))
        v = cls()
        v.decoder = object()
        v._decoder_subfolder = lambda: "vae_decoder_x"
        seen = []
        v.weight_loader = seen.append
        v.load_decoder()
        self.assertEqual(seen, [v.decoder])
        self.assertEqual(v.get_module_subfolder(v.decoder), "vae_decoder_x")

    def test_init_loads_decoder_for_coresident_only(self):
        import ast

        src = (Path(__file__).resolve().parents[2] / PIPE).read_text()
        init = next(
            n for c in ast.parse(src).body if isinstance(c, ast.ClassDef) and c.name == "MiniMaxH3Pipeline"
            for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
        )
        text = ast.unparse(init)
        self.assertRegex(text, r"if self\.coresident:\n\s+self\._vae\.load_decoder\(\)")
        self.assertLess(text.index("self._vae.load_decoder()"), text.index("if warmup:"))


if __name__ == "__main__":
    unittest.main()
