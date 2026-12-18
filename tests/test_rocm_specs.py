# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ROCm device id to spec row mapping, and spec fitting to the visible GPU."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from kernel_perf_agent.kernel_opt.diagnose_prompt.gpu_specs import (
    GPU_SPECS_DATABASE,
    get_gpu_specs,
)
from kernel_perf_agent.kernel_opt.diagnose_prompt.judger_prompt import _format_gpu_specs
from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import with_peak_specs
from triton_kernel_agent.platform_config import get_platform
from triton_kernel_agent.prompt_manager import PromptManager
from rocm_helpers import _TEMPLATE_DIR, _clear_visible_cus_cache  # noqa: F401


@pytest.mark.parametrize(
    "device_id, expected",
    [
        ("0x738c", "AMD Instinct MI100"),
        ("0x7408", "AMD Instinct MI250X"),
        ("0x740c", "AMD Instinct MI250"),
        ("0x740f", "AMD Instinct MI210"),
        ("0x7410", "AMD Instinct MI210"),
        ("0x74a0", "AMD Instinct MI300A"),
        ("0x74a1", "AMD Instinct MI300X"),
        ("0x74a9", "AMD Instinct MI300X"),
        ("0x74a5", "AMD Instinct MI325X"),
        ("0x74b5", "AMD Instinct MI300X"),
        ("0x74b9", "AMD Instinct MI325X"),
        ("0x74bd", "AMD Instinct MI300X"),
        ("0x75a0", "AMD Instinct MI350X"),
        ("0x75a3", "AMD Instinct MI355X"),
        ("0x75b0", "AMD Instinct MI350X"),
        ("0x75b3", "AMD Instinct MI355X"),
    ],
)
def test_device_id_selects_an_existing_spec_row(monkeypatch, device_id, expected):
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(
        rocm,
        "_run_amd_smi",
        lambda args: f"GPU: 0\n    DEVICE_ID: {device_id}\n",
    )
    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )
    assert rocm.detect_amd_gpu_name() == expected


def test_detect_amd_gpu_name_returns_none_without_asic_output(monkeypatch):
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(rocm, "_run_amd_smi", lambda args: None)
    assert rocm.detect_amd_gpu_name() is None


def test_detect_amd_gpu_name_returns_none_without_a_device_id(monkeypatch):
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(
        rocm,
        "_run_amd_smi",
        lambda args: "GPU: 0\n    MARKET_NAME: AMD Instinct MI250X\n",
    )
    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )
    assert rocm.detect_amd_gpu_name() is None


def test_detect_amd_gpu_name_none_when_hip_mask_selects_nothing(monkeypatch):
    from triton_kernel_agent.platform import rocm

    asic = "GPU: 0\n    DEVICE_ID: 0x74a1\n"
    listing = "GPU: 0\n    HIP_ID: 0\n"

    def run(args):
        if args == ["static", "--asic"]:
            return asic
        if args == ["list", "-e"]:
            return listing
        return None

    monkeypatch.setattr(rocm, "_run_amd_smi", run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    assert rocm.detect_amd_gpu_name() == "AMD Instinct MI300X"

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "9")
    assert rocm.detect_amd_gpu_name() is None


def test_detect_amd_gpu_name_propagates_unexpected_errors(monkeypatch):
    from triton_kernel_agent.platform import rocm

    def broken():
        raise RuntimeError("parser broke")

    monkeypatch.setattr(rocm, "_run_amd_smi", lambda args: "GPU: 0\n")
    monkeypatch.setattr(rocm, "_visible_hip_listing", broken)
    with pytest.raises(RuntimeError, match="parser broke"):
        rocm.detect_amd_gpu_name()


# 0x74a8 (MI308X HF), 0x75a8 and 0x75b8 (MI350P) have no spec row.
@pytest.mark.parametrize("device_id", ["0x738e", "0x74a8", "0x75a8", "0x75b8"])
def test_unknown_device_id_asks_for_a_database_row(monkeypatch, device_id):
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )
    monkeypatch.setattr(
        rocm,
        "_run_amd_smi",
        lambda args: f"GPU: 0\n    DEVICE_ID: {device_id}\n",
    )
    with pytest.raises(ValueError, match=device_id) as exc:
        rocm.detect_amd_gpu_name()
    assert "gpu_specs_database.py" in str(exc.value)
    assert "_CHIP_ID_TO_SKU" in str(exc.value)


@pytest.mark.parametrize(
    "cu_count, expected",
    [
        (110, "AMD Instinct MI250X"),
        (104, "AMD Instinct MI250"),
        (None, "AMD Instinct MI250"),
    ],
)
def test_shared_device_id_is_resolved_by_cu_count(monkeypatch, cu_count, expected):
    from triton_kernel_agent.platform import rocm

    cu_line = f"        NUM_COMPUTE_UNITS: {cu_count}\n" if cu_count else ""
    monkeypatch.setattr(
        rocm,
        "_run_amd_smi",
        lambda args: f"GPU: 0\n    ASIC:\n        DEVICE_ID: 0x740c\n{cu_line}",
    )
    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )
    assert rocm.detect_amd_gpu_name() == expected


@pytest.mark.parametrize("device_id", ["0x74a2", "0x74b6"])
def test_shared_device_id_is_resolved_by_revision(monkeypatch, device_id):
    from triton_kernel_agent.platform import rocm

    _mock_visible_gpu(monkeypatch, device_id, 304, rev_id="0xa1")
    assert rocm.detect_amd_gpu_name() == "AMD Instinct MI300X"


@pytest.mark.parametrize("rev_id", ["0x00", None])
@pytest.mark.parametrize("device_id", ["0x74a2", "0x74b6"])
def test_shared_device_id_without_the_mi300x_revision_is_not_guessed(
    monkeypatch, device_id, rev_id
):
    from triton_kernel_agent.platform import rocm

    _mock_visible_gpu(monkeypatch, device_id, 80, rev_id=rev_id)
    with pytest.raises(ValueError, match=device_id) as exc:
        rocm.detect_amd_gpu_name()
    assert "_CHIP_AND_REVISION_TO_SKU" in str(exc.value)
    assert ("revision 0x00" in str(exc.value)) == (rev_id is not None)


def test_revision_is_read_for_the_visible_gpu():
    from triton_kernel_agent.platform import rocm

    listed = "GPU: 0\n    HIP_ID: 1\nGPU: 1\n    HIP_ID: 0\n"
    asic = (
        "GPU: 0\n    ASIC:\n        DEVICE_ID: 0x74a1\n        REV_ID: 0x00\n"
        "GPU: 1\n    ASIC:\n        DEVICE_ID: 0x74a2\n        REV_ID: 0xA1\n"
    )
    assert rocm._amd_smi_revision(listed, asic, 0) == 0xA1
    assert rocm._amd_smi_revision(listed, asic, 1) == 0x00
    no_revision = "GPU: 1\n    DEVICE_ID: 0x74a2\n"
    assert rocm._amd_smi_revision(listed, no_revision, 0) is None


def test_shared_id_vf_specs_follow_the_revision(monkeypatch):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, "0x74a2", 152, rev_id="0xa1")
    full = get_gpu_specs("AMD Instinct MI300X")
    specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs["cu_count"] == 152
    assert specs["peak_fp32_tflops"] == pytest.approx(
        full["peak_fp32_tflops"] * 0.5, abs=0.1
    )


def _mock_visible_gpu(
    monkeypatch, device_id, cu_count, vram_mb=None, bandwidth=None, rev_id=None
):
    from triton_kernel_agent.platform import rocm

    rev_line = f"        REV_ID: {rev_id}\n" if rev_id else ""
    asic = (
        f"GPU: 0\n    ASIC:\n        DEVICE_ID: {device_id}\n{rev_line}"
        f"        NUM_COMPUTE_UNITS: {cu_count}\n"
    )
    vram = (
        f"GPU: 0\n    VRAM:\n        SIZE: {vram_mb} MB\n"
        f"        MAX_BANDWIDTH: {bandwidth} GB/s\n"
        if vram_mb
        else ""
    )
    monkeypatch.setattr(
        rocm, "_run_amd_smi", lambda args: vram if "--vram" in args else asic
    )
    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )


@pytest.mark.parametrize(
    "device_id, name, cu_count, ratio",
    [
        ("0x75b0", "AMD Instinct MI350X", 128, 0.5),
        ("0x75b3", "AMD Instinct MI355X", 128, 0.5),
        ("0x75b0", "AMD Instinct MI350X", 32, 0.125),
        ("0x74b5", "AMD Instinct MI300X", 152, 0.5),
    ],
)
def test_vf_specs_are_scaled_to_the_visible_cus(
    monkeypatch, caplog, device_id, name, cu_count, ratio
):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, device_id, cu_count)
    full = get_gpu_specs(name)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs["cu_count"] == specs["sm_count"] == cu_count
    for key in ("peak_fp32_tflops", "peak_fp64_tflops", "peak_fp16_tflops"):
        assert specs[key] == pytest.approx(full[key] * ratio, abs=0.1)
    assert specs["peak_memory_bw_gbps"] == full["peak_memory_bw_gbps"]
    assert f"{cu_count} compute units" in caplog.text
    assert f"the spec row has {full['cu_count']}" in caplog.text


def test_specs_are_unchanged_when_the_cu_count_matches(monkeypatch, caplog):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, "0x75a3", 256)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs == get_gpu_specs("AMD Instinct MI355X")
    assert "compute units" not in caplog.text


@pytest.mark.parametrize(
    "device_id, cu_count, name",
    [
        ("0x740c", 110, "AMD Instinct MI250X"),
        ("0x740c", 104, "AMD Instinct MI250"),
        ("0x75b0", 300, "AMD Instinct MI350X"),
    ],
)
def test_specs_are_never_scaled_up(monkeypatch, caplog, device_id, cu_count, name):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, device_id, cu_count)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs == get_gpu_specs(name)
    assert "compute units" not in caplog.text


def test_partition_memory_with_full_reported_bandwidth_leaves_memory_sol_unmeasured(
    monkeypatch, caplog
):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, "0x75b0", 128, vram_mb=147456, bandwidth=8000)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs["memory_gb"] == 144
    assert specs["peak_memory_bw_gbps"] is None
    assert "memory SOL is not measured" in caplog.text
    assert "peak_memory_bw_gbps" not in with_peak_specs({}, specs)


def test_partition_memory_keeps_the_spec_bandwidth_when_amd_smi_reports_less(
    monkeypatch, caplog
):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, "0x75b0", 128, vram_mb=147456, bandwidth=4000)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs["memory_gb"] == 144
    assert (
        specs["peak_memory_bw_gbps"]
        == get_gpu_specs("AMD Instinct MI350X")["peak_memory_bw_gbps"]
    )
    assert "4000 GB/s peak memory bandwidth" in caplog.text
    assert "Keeping the spec row value" in caplog.text


def test_bandwidth_only_shortfall_logs_and_keeps_spec_peak(monkeypatch, caplog):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, "0x74a1", 304, vram_mb=196608, bandwidth=4000)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs == get_gpu_specs("AMD Instinct MI300X")
    assert "4000 GB/s peak memory bandwidth" in caplog.text
    assert "Keeping the spec row value" in caplog.text


def test_full_device_memory_within_rounding_is_unchanged(monkeypatch, caplog):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, "0x74a1", 304, vram_mb=196592, bandwidth=5325)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs == get_gpu_specs("AMD Instinct MI300X")
    assert caplog.text == ""


def test_prompt_omits_bandwidth_when_it_is_unknown():
    from jinja2 import Environment, FileSystemLoader

    specs = {**get_gpu_specs("AMD Instinct MI350X"), "peak_memory_bw_gbps": None}
    bottleneck = SimpleNamespace(
        category="memory",
        summary="s",
        reasoning="r",
        root_cause=SimpleNamespace(cause="c", evidence=[]),
        recommended_fix=SimpleNamespace(fix="f", rationale=""),
    )
    env = Environment(loader=FileSystemLoader(_TEMPLATE_DIR))
    prompt = env.get_template("kernel_optimization.j2").render(
        gpu_specs=specs,
        pytorch_baseline_ms=1.0,
        kernel_code="pass",
        bottleneck=bottleneck,
        problem_description="p",
    )
    assert "Peak Memory Bandwidth" not in prompt
    assert "- GPU: AMD Instinct MI350X" in prompt


def test_explicit_gpu_name_is_not_scaled_by_another_device(monkeypatch, caplog):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, "0x75b3", 128)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs("AMD Instinct MI300X")

    assert specs == get_gpu_specs("AMD Instinct MI300X")
    assert "compute units" not in caplog.text


def test_specs_are_unchanged_without_a_cu_count(monkeypatch):
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(
        rocm, "_run_amd_smi", lambda args: "GPU: 0\n    DEVICE_ID: 0x75b0\n"
    )
    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )
    specs = get_gpu_specs("AMD Instinct MI350X")
    assert rocm.fit_specs_to_visible_gpu(specs) == specs


def test_scaling_probes_amd_smi_once_per_visibility_mask(monkeypatch):
    from triton_kernel_agent.platform import rocm

    _mock_visible_gpu(monkeypatch, "0x75b0", 128)
    calls = []
    real = rocm._visible_asic_or_none
    monkeypatch.setattr(
        rocm, "_visible_asic_or_none", lambda: calls.append(1) or real()
    )
    specs = get_gpu_specs("AMD Instinct MI350X")

    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    for _ in range(3):
        assert rocm.fit_specs_to_visible_gpu(specs)["cu_count"] == 128
    assert len(calls) == 1

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    rocm.fit_specs_to_visible_gpu(specs)
    assert len(calls) == 2


def test_scaling_does_not_cache_a_missing_amd_smi(monkeypatch):
    from triton_kernel_agent.platform import rocm

    specs = get_gpu_specs("AMD Instinct MI350X")
    monkeypatch.setattr(rocm, "_run_amd_smi", lambda args: None)
    assert rocm.fit_specs_to_visible_gpu(specs) == specs

    _mock_visible_gpu(monkeypatch, "0x75b0", 128)
    assert rocm.fit_specs_to_visible_gpu(specs)["cu_count"] == 128


def test_prompt_uses_cu_labels():
    mi300a = get_gpu_specs("AMD Instinct MI300A")
    assert mi300a is not None
    text = _format_gpu_specs(mi300a)
    assert "CU Count" in text
    assert "SM Count" not in text
    assert "Peak FP32 Performance: 61.3" in text
    assert "HBM3 unified" in text

    h100 = get_gpu_specs("NVIDIA H100 SXM5 80GB")
    assert h100 is not None
    assert "packed" not in _format_gpu_specs(h100)

    mi350 = get_gpu_specs("AMD Instinct MI350X")
    assert mi350 is not None
    assert "Specs confidence" not in _format_gpu_specs(mi350)
    assert "- Peak FP32 Performance: 144" in _format_gpu_specs(mi350)
    assert "(packed)" not in _format_gpu_specs(mi350)


def _render_optimization_prompt(gpu_specs: dict) -> str:
    manager = PromptManager(target_platform=get_platform("rocm"))
    return manager.render_kernel_optimization_prompt(
        problem_description="problem",
        kernel_code="kernel",
        gpu_specs=gpu_specs,
        roofline={},
        category="memory",
        summary="summary",
        reasoning="reasoning",
        root_cause={"cause": "cause"},
        recommended_fix={"fix": "fix"},
        pytorch_baseline_ms=1.0,
        current_best_ms=1.0,
    )


def test_rocm_kernel_guidance_skips_sku_numbers():
    text = get_platform("rocm").kernel_guidance
    assert "MI300X" not in text
    assert "MI350X" not in text
    assert "wavefront size 64" in text
    assert "warp_size=32" in text
    assert "Do not use tensor descriptors or TMA" in text
    assert "Do not pass warp_specialize" in text
    assert (
        "Where this section conflicts with the Triton programming guidelines, "
        "follow this section."
    ) in text
    assert "fp8 is available on gfx942" in text
    assert "BF16 matrix units are available on CDNA" in text


def test_optimization_prompt_uses_cu_labels_for_cdna():
    mi300 = get_gpu_specs("AMD Instinct MI300X")
    assert mi300 is not None
    text = _render_optimization_prompt(mi300)
    assert "CU Count: 304" in text
    assert "Peak FP32: 81.7 TFLOPS" in text
    assert "(packed)" not in text
    mi350 = get_gpu_specs("AMD Instinct MI350X")
    assert mi350 is not None
    mi350_text = _render_optimization_prompt(mi350)
    assert "Peak FP32: 144.2 TFLOPS" in mi350_text
    assert "(packed)" not in mi350_text
    assert "Max Threads per CU" in text
    assert "L1 Cache per CU" in text
    assert "SM Count" not in text
    assert "Do not use tensor descriptors or TMA" in text
    assert "Do not pass warp_specialize" in text

    cuda = PromptManager(target_platform=get_platform("cuda"))
    cuda_text = cuda.render_kernel_optimization_prompt(
        problem_description="problem",
        kernel_code="kernel",
        gpu_specs=mi300,
        roofline={},
        category="memory",
        summary="summary",
        reasoning="reasoning",
        root_cause={"cause": "cause"},
        recommended_fix={"fix": "fix"},
        pytorch_baseline_ms=1.0,
        current_best_ms=1.0,
    )
    assert "tensor descriptors" not in cuda_text
    assert "warp_specialize" not in cuda_text

    h100 = get_gpu_specs("NVIDIA H100 SXM5 80GB")
    assert h100 is not None
    nvidia = _render_optimization_prompt(h100)
    assert "SM Count:" in nvidia
    assert "CU Count" not in nvidia
    assert "packed" not in nvidia.split("## PROBLEM")[0]


@pytest.mark.parametrize("peak", [0.0, None, "missing"])
def test_optimization_prompt_omits_unknown_fp32_peak(peak):
    mi300 = get_gpu_specs("AMD Instinct MI300X")
    assert mi300 is not None
    specs = {k: v for k, v in mi300.items() if k != "peak_fp32_tflops"}
    if peak != "missing":
        specs["peak_fp32_tflops"] = peak
    text = _render_optimization_prompt(specs)
    assert "Peak FP32" not in text
    assert "Peak FP16" in text


@pytest.mark.parametrize(
    "name, vector, packed",
    [
        ("AMD Instinct MI210", "22.6", "45.3"),
        ("AMD Instinct MI250X", "23.9", "47.9"),
    ],
)
def test_optimization_prompt_gives_packed_fp32_peak_on_gfx90a(name, vector, packed):
    specs = get_gpu_specs(name)
    assert specs is not None
    text = _render_optimization_prompt(specs)
    assert f"- Peak FP32: {vector} TFLOPS" in text
    assert f"- Peak FP32 (packed): {packed} TFLOPS" in text


@pytest.mark.parametrize(
    "name", ["AMD Instinct MI300X", "AMD Instinct MI300A", "AMD Instinct MI350X"]
)
def test_optimization_prompt_has_no_packed_fp32_peak_on_gfx942_gfx950(name):
    specs = get_gpu_specs(name)
    assert specs is not None
    assert "(packed)" not in _render_optimization_prompt(specs)


def test_judger_prompt_gives_packed_fp32_peak_on_gfx90a():
    from kernel_perf_agent.kernel_opt.diagnose_prompt.judger_prompt import (
        _format_gpu_specs,
    )

    specs = get_gpu_specs("AMD Instinct MI250X")
    assert specs is not None
    text = _format_gpu_specs(specs)
    assert "- Peak FP32 Performance: 23.9" in text
    assert "- Peak FP32 Performance (packed): 47.9 TFLOPS" in text


def test_judger_prompt_has_no_packed_fp32_peak_on_mi300x():
    from kernel_perf_agent.kernel_opt.diagnose_prompt.judger_prompt import (
        _format_gpu_specs,
    )

    specs = get_gpu_specs("AMD Instinct MI300X")
    assert specs is not None
    text = _format_gpu_specs(specs)
    assert "- Peak FP32 Performance: 81.7" in text
    assert "(packed)" not in text


def test_refinement_prompt_includes_rocm_kernel_guidance():
    rocm = PromptManager(target_platform=get_platform("rocm"))
    text = rocm.render_kernel_refinement_prompt(
        problem_description="problem",
        test_code="test",
        kernel_code="kernel",
        error_info={"stderr": "", "stdout": ""},
    )
    assert "AMD ROCm-Specific Optimizations" in text
    assert "Do not pass warp_specialize" in text

    cuda = PromptManager(target_platform=get_platform("cuda"))
    cuda_text = cuda.render_kernel_refinement_prompt(
        problem_description="problem",
        test_code="test",
        kernel_code="kernel",
        error_info={"stderr": "", "stdout": ""},
    )
    assert "AMD ROCm-Specific Optimizations" not in cuda_text


def _mapped_skus() -> set[str]:
    from triton_kernel_agent.platform import rocm

    return {
        *rocm._CHIP_ID_TO_SKU.values(),
        *rocm._CHIP_AND_CUS_TO_SKU.values(),
        *rocm._CHIP_AND_REVISION_TO_SKU.values(),
    }


def test_every_mapped_sku_has_a_spec_row():
    assert _mapped_skus() - set(GPU_SPECS_DATABASE) == set()


def test_every_amd_spec_row_is_reachable_from_a_device_id():
    amd_rows = {name for name in GPU_SPECS_DATABASE if name.startswith("AMD")}

    assert amd_rows - _mapped_skus() == set()


@pytest.mark.parametrize(
    "vram_share, bandwidth_share, changes",
    [
        pytest.param(1.5, 1.5, lambda full, bandwidth: {}, id="larger-than-the-row"),
        pytest.param(
            1.0,
            0.5,
            lambda full, bandwidth: {},
            id="lower-bandwidth-only",
        ),
        pytest.param(
            0.5,
            None,
            lambda full, bandwidth: {
                "memory_gb": round(full["memory_gb"] * 0.5),
                "peak_memory_bw_gbps": None,
            },
            id="partition-without-reported-bandwidth",
        ),
        pytest.param(
            0.5,
            0.5,
            lambda full, bandwidth: {"memory_gb": round(full["memory_gb"] * 0.5)},
            id="partition-with-lower-bandwidth",
        ),
    ],
)
def test_memory_fit_follows_what_amd_smi_reports(
    monkeypatch, vram_share, bandwidth_share, changes
):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    full = get_gpu_specs("AMD Instinct MI350X")
    bandwidth = (
        None
        if bandwidth_share is None
        else int(full["peak_memory_bw_gbps"] * bandwidth_share)
    )
    _mock_visible_gpu(
        monkeypatch,
        "0x75a0",
        full["cu_count"],
        vram_mb=int(full["memory_gb"] * 1024 * vram_share),
        bandwidth=bandwidth,
    )

    assert ROCmAcceleratorSpecsProvider().get_specs() == {
        **full,
        **changes(full, bandwidth),
    }


def test_specs_provider_needs_a_detectable_gpu(monkeypatch):
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(rocm, "detect_amd_gpu_name", lambda: None)

    with pytest.raises(ValueError, match="Could not detect AMD GPU name"):
        rocm.ROCmAcceleratorSpecsProvider().get_specs()


def test_specs_provider_rejects_a_name_missing_from_the_database():
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    with pytest.raises(ValueError, match="not found in specs database") as exc:
        ROCmAcceleratorSpecsProvider().get_specs("AMD Instinct MI999")

    assert "AMD Instinct MI300X" in str(exc.value)


_RECORDED_AMD_SMI = Path(__file__).parent / "data" / "amd_smi_mi300x"


def _use_recorded_amd_smi(monkeypatch):
    """Serve amd-smi output recorded from an MI300X host (two of its GPUs)."""
    from triton_kernel_agent.platform import rocm

    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    files = {
        ("static", "--asic"): "static_asic.txt",
        ("list", "-e"): "list_e.txt",
        ("static", "--vram"): "static_vram.txt",
    }

    def run(args):
        name = files.get(tuple(args))
        return (_RECORDED_AMD_SMI / name).read_text() if name else None

    monkeypatch.setattr(rocm, "_run_amd_smi", run)


def test_recorded_amd_smi_output_selects_the_mi300x_row(monkeypatch):
    from triton_kernel_agent.platform import rocm

    _use_recorded_amd_smi(monkeypatch)

    assert rocm.detect_amd_gpu_name() == "AMD Instinct MI300X"


def test_recorded_amd_smi_output_is_read_field_by_field(monkeypatch):
    from triton_kernel_agent.platform import rocm

    _use_recorded_amd_smi(monkeypatch)

    # REV_ID is 0x00 in the recording while CHIP_REV_ID is 0x01.
    assert rocm._visible_gpu() == rocm._VisibleGpu(
        chip=0x74A9, revision=0x00, cus=304, vram_mb=196592, bandwidth_gbps=5325
    )


def test_recorded_amd_smi_output_leaves_the_full_device_specs_unchanged(
    monkeypatch, caplog
):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _use_recorded_amd_smi(monkeypatch)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs == get_gpu_specs("AMD Instinct MI300X")
    assert caplog.text == ""
