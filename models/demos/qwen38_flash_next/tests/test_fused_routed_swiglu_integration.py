from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tt" / "moe.py"


def test_fused_routed_swiglu_integration():
    text = SOURCE.read_text()

    checks = {
        "fused routed SwiGLU configuration flag": "fused_routed_swiglu: bool = False",
        "fused routed SwiGLU threshold": "fused_routed_swiglu_min_m: int = 256",
        "Fused weight initialization": "self.w_gate_up_fused = put(",
        "Fused weight preparation": "prepare_for_fused_swiglu(",
        "Cached matmul configuration": "self.fused_routed_mm_cfg =",
        "Fused minimal matmul": "ttnn.experimental.minimal_matmul(",
        "Fused SwiGLU enabled": "fuse_swiglu=True",
        "Original gate projection": "gate = ttnn.matmul(",
        "Original up projection": "up = ttnn.matmul(",
        "Sparse expert preservation": "SparseRoutedExperts(",
        "Fused output validation": "expected_shape = (1, 1, m, epd * cfg.inter)",
    }

    for name, pattern in checks.items():
        assert pattern in text, f"Missing fused routed SwiGLU component: {name}"
