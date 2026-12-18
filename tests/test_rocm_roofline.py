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

"""ROCm roofline analysis: SOL from counters and traffic, and prompt rendering."""

from types import SimpleNamespace

import pytest

from kernel_perf_agent.kernel_opt.diagnose_prompt.gpu_specs import (
    GPU_SPECS_DATABASE,
    get_gpu_specs,
)
from kernel_perf_agent.kernel_opt.profiler.rocprof_profiler import _valu_flops
from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import (
    ROCmRooflineAnalyzer,
    ROCmRooflineConfig,
    with_peak_specs,
)
from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
    _get_triton_kernel_metrics,
)
from triton_kernel_agent.platform.nvidia import NvidiaRooflineAnalyzer
from triton_kernel_agent.platform.rocm import ROCmRooflineAnalyzerWrapper
from rocm_helpers import _TEMPLATE_DIR, _clear_visible_cus_cache  # noqa: F401


_FLAT_ROCM_METRICS = {
    "compute_sol_pct": 70.0,
    "memory_sol_pct": 20.0,
    "valu_utilization_pct": 70.0,
    "memory_bound_pct": 20.0,
    "tcc_cache_hit_rate_pct": 90.0,
    "_raw_counters": {"SQ_INSTS_VALU": 7},
}


def test_roofline_accepts_shared_ncu_metrics_keyword():
    wrapper = ROCmRooflineAnalyzerWrapper()
    result = wrapper.analyze(ncu_metrics=_FLAT_ROCM_METRICS)
    assert result.efficiency_pct == 70.0
    assert result.bottleneck == "compute"


def test_roofline_rejects_scalar_metrics():
    analyzer = ROCmRooflineAnalyzer()
    with pytest.raises(TypeError):
        analyzer.analyze(ncu_metrics=70.0)  # type: ignore[arg-type]


def test_flat_rocprof_metrics_are_not_unwrapped_to_a_scalar():
    flat = _get_triton_kernel_metrics(_FLAT_ROCM_METRICS)
    assert isinstance(flat, dict)
    assert flat["compute_sol_pct"] == 70.0
    assert "_raw_counters" not in flat

    nested = _get_triton_kernel_metrics(
        {
            "void at::add": {"compute_sol_pct": 1.0},
            "triton_kernel": {"compute_sol_pct": 40.0},
        }
    )
    assert nested == {"compute_sol_pct": 40.0}


@pytest.mark.parametrize(
    "counters,sol",
    [
        pytest.param({"valu_fp32_flops": 7.2e9, "mfma_util_pct": 5.0}, 50.0, id="valu"),
        pytest.param(
            {"valu_fp32_flops": 7.2e9, "mfma_util_pct": 80.0}, 80.0, id="mfma"
        ),
        pytest.param(
            {"valu_fp32_flops": 1e12, "mfma_util_pct": 0.0}, 100.0, id="clamp"
        ),
    ],
)
def test_compute_sol_is_the_busier_of_valu_flops_and_mfma(counters, sol):
    metrics = {"duration_ms": 1.0, "peak_fp32_tflops": 14.4, **counters}
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_measured is True
    assert result.compute_sol_pct == pytest.approx(sol)
    assert result.efficiency_pct == pytest.approx(sol)


@pytest.mark.parametrize(
    "drop", ["valu_fp32_flops", "mfma_util_pct", "peak_fp32_tflops", "duration_ms"]
)
def test_compute_sol_needs_every_input(drop):
    metrics = {
        "valu_fp32_flops": 7.2e9,
        "mfma_util_pct": 5.0,
        "peak_fp32_tflops": 14.4,
        "duration_ms": 1.0,
    }
    del metrics[drop]
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_measured is False
    assert result.bottleneck == "unknown"


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({"mfma_util_pct": "n/a"}, id="mfma-text"),
        pytest.param({"duration_ms": "n/a"}, id="duration-text"),
        pytest.param({"duration_ms": 0.0}, id="duration-zero"),
    ],
)
def test_unusable_counter_values_leave_compute_sol_unmeasured(bad):
    metrics = {
        "valu_fp32_flops": 7.2e9,
        "mfma_util_pct": 5.0,
        "peak_fp32_tflops": 14.4,
        "duration_ms": 1.0,
        **bad,
    }
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_measured is False


def test_fp64_valu_is_scored_against_the_fp64_peak():
    metrics = {
        "duration_ms": 1.0,
        "valu_fp64_flops": 7.2e9,
        "mfma_util_pct": 0.0,
        "peak_fp64_tflops": 14.4,
        "peak_fp32_tflops": 144.2,
    }
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_pct == pytest.approx(50.0)


def test_fp16_valu_is_scored_against_the_fp16_peak():
    metrics = {
        "duration_ms": 1.0,
        "valu_fp16_flops": 7.2e9,
        "mfma_util_pct": 0.0,
        "peak_fp16_vector_tflops": 14.4,
        "peak_fp32_tflops": 144.2,
    }
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_pct == pytest.approx(50.0)


# gfx908 has none of the VALU FLOP counters, so its Compute SOL is never measured.
_COUNTER_CAPABLE_ROWS = sorted(
    name
    for name, row in GPU_SPECS_DATABASE.items()
    if name.startswith("AMD") and row.get("gfx_target") != "gfx908"
)


@pytest.mark.parametrize("gpu_name", _COUNTER_CAPABLE_ROWS)
def test_every_counter_capable_row_has_every_valu_peak(gpu_name):
    specs = get_gpu_specs(gpu_name)
    metrics = {
        "duration_ms": 1.0,
        "mfma_util_pct": 0.0,
        "valu_fp16_flops": 1e9,
        "valu_fp32_flops": 1e9,
        "valu_fp64_flops": 1e9,
    }
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=with_peak_specs(metrics, specs))
    assert result.compute_sol_measured is True


def test_fp16_valu_without_a_fp16_peak_is_not_measured():
    metrics = {
        "duration_ms": 1.0,
        "valu_fp16_flops": 7.2e9,
        "mfma_util_pct": 5.0,
        "peak_fp32_tflops": 14.4,
    }
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_measured is False
    assert result.bottleneck == "unknown"


def test_with_peak_specs_copies_missing_peaks_and_keeps_measured_ones():
    specs = {"peak_memory_bw_gbps": 8000, "peak_fp32_tflops": 144.2}
    assert with_peak_specs({}, specs) == specs
    assert with_peak_specs({"peak_fp32_tflops": 1.0}, specs) == {
        "peak_memory_bw_gbps": 8000,
        "peak_fp32_tflops": 1.0,
    }
    assert with_peak_specs({"duration_ms": 1.0}, None) == {"duration_ms": 1.0}


def test_caller_supplied_compute_sol_beats_the_counters():
    metrics = {
        "compute_sol_pct": 12.0,
        "valu_fp32_flops": 1e12,
        "mfma_util_pct": 90.0,
        "peak_fp32_tflops": 14.4,
        "duration_ms": 1.0,
    }
    assert ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics).compute_sol_pct == 12.0


@pytest.mark.parametrize(
    "flops,fetch_kb,efficiency,bottleneck,at_roofline",
    [
        pytest.param(2e9, 585937.5, 60.0, "memory", False, id="memory-above-compute"),
        pytest.param(9e9, 585937.5, 90.0, "compute", True, id="compute-at-roofline"),
        pytest.param(2e9, None, 20.0, "compute", False, id="memory-unmeasured"),
    ],
)
def test_counter_compute_sol_sets_efficiency_and_bottleneck(
    flops, fetch_kb, efficiency, bottleneck, at_roofline
):
    metrics = {
        "valu_fp32_flops": flops,
        "mfma_util_pct": 0.0,
        "peak_fp32_tflops": 10.0,
        "duration_ms": 1.0,
    }
    if fetch_kb is not None:
        metrics.update({"fetch_size_kb": fetch_kb, "peak_memory_bw_gbps": 1000})
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.efficiency_pct == pytest.approx(efficiency)
    assert result.bottleneck == bottleneck
    assert result.at_roofline is at_roofline


@pytest.mark.parametrize("zero", ["duration_ms", "peak_fp32_tflops"])
def test_zero_duration_or_peak_leaves_compute_sol_unmeasured(zero):
    metrics = {
        "valu_fp32_flops": 2e9,
        "mfma_util_pct": 5.0,
        "peak_fp32_tflops": 10.0,
        "duration_ms": 1.0,
        zero: 0.0,
    }
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_measured is False
    assert result.bottleneck == "unknown"


def test_roofline_wrappers_expose_early_stop():
    wrapper = ROCmRooflineAnalyzerWrapper()
    result = wrapper.analyze(ncu_metrics=_FLAT_ROCM_METRICS)
    assert wrapper.config.early_stop is False
    stop = False
    for _ in range(wrapper.config.convergence_rounds):
        stop, _reason = wrapper.should_stop(result)
    assert stop is True
    assert NvidiaRooflineAnalyzer().config.early_stop is True


def _render_roofline_prompt(roofline: dict) -> str:
    from jinja2 import Environment, FileSystemLoader

    env = Environment(loader=FileSystemLoader(_TEMPLATE_DIR))
    bottleneck = SimpleNamespace(
        category="memory",
        summary="s",
        reasoning="r",
        root_cause=SimpleNamespace(cause="c", evidence=[]),
        recommended_fix=SimpleNamespace(fix="f", rationale=""),
    )
    return env.get_template("kernel_optimization.j2").render(
        pytorch_baseline_ms=1.0,
        roofline=roofline,
        kernel_code="pass",
        bottleneck=bottleneck,
        problem_description="p",
    )


def _roofline_section(prompt: str) -> str:
    return prompt.split("## ROOFLINE ANALYSIS")[1].split("## BOTTLENECK")[0]


def test_memory_sol_is_traffic_divided_by_peak():
    from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import (
        format_rocm_roofline_summary,
    )

    slow = ROCmRooflineAnalyzer().analyze(
        ncu_metrics={
            "fetch_size_kb": 4194304,
            "duration_ms": 2.4,
            "peak_memory_bw_gbps": 5300,
            "valu_utilization_pct": 20.0,
            "memory_bound_pct": 80.0,
            "tcc_cache_hit_rate_pct": 10.0,
        }
    )
    assert slow.memory_sol_pct == pytest.approx(33.77, abs=0.01)
    assert slow.memory_sol_measured is True
    assert slow.memory_sol_from_traffic is True
    assert slow.efficiency_pct == 0.0
    assert slow.compute_sol_pct == 0.0
    assert slow.compute_sol_measured is False
    assert slow.at_roofline is False
    assert slow.bottleneck == "unknown"

    summary = format_rocm_roofline_summary(slow)
    assert "Compute SOL:" not in summary
    assert "Memory SOL:" in summary
    assert "traffic / peak bandwidth" in summary
    assert "underutilized" not in summary


def test_low_compute_and_memory_sol_is_underutilized():
    both_low = ROCmRooflineAnalyzer().analyze(
        ncu_metrics={"compute_sol_pct": 10.0, "memory_sol_pct": 20.0}
    )
    assert both_low.compute_sol_measured is True
    assert both_low.memory_sol_measured is True
    assert both_low.bottleneck == "underutilized"


def test_saturated_memory_is_unknown_and_not_at_roofline():
    from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import (
        format_rocm_roofline_summary,
    )

    saturated = ROCmRooflineAnalyzer().analyze(
        ncu_metrics={
            "fetch_size_kb": 4194304,
            "duration_ms": 0.4,
            "peak_memory_bw_gbps": 5300,
        }
    )
    assert saturated.at_roofline is False
    assert saturated.bottleneck == "unknown"
    assert saturated.memory_sol_measured is True
    summary = format_rocm_roofline_summary(saturated)
    assert "Status: AT ROOFLINE" not in summary
    assert "Memory SOL:" in summary
    assert "SOL Efficiency:" not in summary
    assert "heuristic" not in summary


def test_memory_only_mix_is_not_measured_in_roofline_or_prompt():
    from jinja2 import Environment, FileSystemLoader

    from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import (
        format_rocm_roofline_summary,
    )

    mix_only = ROCmRooflineAnalyzer().analyze(
        ncu_metrics={
            "valu_utilization_pct": 20.0,
            "memory_bound_pct": 80.0,
        }
    )
    assert mix_only.efficiency_pct == 0.0
    assert mix_only.memory_sol_measured is False
    assert mix_only.compute_sol_measured is False
    assert mix_only.bottleneck == "unknown"
    assert mix_only.at_roofline is False
    assert mix_only.valu_utilization_pct == 20.0
    assert mix_only.memory_bound_pct == 80.0
    mix_summary = format_rocm_roofline_summary(mix_only)
    assert "Memory SOL:" not in mix_summary
    assert "Compute SOL:" not in mix_summary
    assert "SOL Efficiency:" not in mix_summary
    assert "underutilized" not in mix_summary

    roofline_section = _roofline_section(_render_roofline_prompt(mix_only.to_dict()))
    assert "Primary Bottleneck: UNKNOWN" in roofline_section
    assert "Efficiency:" not in roofline_section
    assert "Memory SOL:" not in roofline_section
    assert "Compute SOL:" not in roofline_section
    assert "At Roofline:" not in roofline_section

    env = Environment(loader=FileSystemLoader(_TEMPLATE_DIR))
    attempt = SimpleNamespace(
        round_num=1,
        bottleneck_category="underutilized",
        root_cause="c",
        recommended_fix="f",
        config_changes={},
        time_before_ms=1.0,
        time_after_ms=1.0,
        improvement_pct=0.0,
        compute_sol_pct=0.0,
        compute_sol_measured=False,
        memory_sol_pct=0.0,
        memory_sol_measured=False,
        passed_verification=True,
        error_message=None,
    )
    reflexion = env.get_template("reflexion_prompt.j2").render(attempt=attempt)
    assert "NCU SOL: not measured" in reflexion


def test_nvidia_roofline_section_shows_sol_values():
    nvidia = {
        "bottleneck": "compute",
        "compute_sol_pct": 70.0,
        "memory_sol_pct": 20.0,
        "efficiency_pct": 70.0,
        "headroom_pct": 30.0,
        "at_roofline": False,
        "uses_tensor_cores": True,
        "warnings": [],
    }
    section = _roofline_section(_render_roofline_prompt(nvidia))
    assert "Compute SOL: 70.0%" in section
    assert "Memory SOL: 20.0%" in section
    assert "Efficiency: 70.0%" in section
    assert "At Roofline: No" in section


def test_supplied_memory_sol_is_not_from_traffic():
    from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import (
        format_rocm_roofline_summary,
    )

    supplied = ROCmRooflineAnalyzer().analyze(
        ncu_metrics={"compute_sol_pct": 70.0, "memory_sol_pct": 20.0}
    )
    assert supplied.memory_sol_measured is True
    assert supplied.memory_sol_from_traffic is False
    summary = format_rocm_roofline_summary(supplied)
    assert "Memory SOL:" in summary
    assert "traffic / peak bandwidth" not in summary


def test_memory_only_result_does_not_show_or_use_efficiency():
    from jinja2 import Environment, FileSystemLoader

    saturated_metrics = {
        "fetch_size_kb": 4194304,
        "duration_ms": 0.4,
        "peak_memory_bw_gbps": 5300,
    }
    analyzer = ROCmRooflineAnalyzer(
        config=ROCmRooflineConfig(early_stop=True, convergence_rounds=2)
    )
    saturated = analyzer.analyze(ncu_metrics=saturated_metrics)
    assert saturated.memory_sol_pct == 100.0
    assert saturated.compute_sol_measured is False

    for _ in range(5):
        stop, _reason = analyzer.should_stop(saturated)
        assert stop is False

    env = Environment(loader=FileSystemLoader(_TEMPLATE_DIR))
    bottleneck = SimpleNamespace(
        category="memory",
        summary="s",
        reasoning="r",
        root_cause=SimpleNamespace(cause="c", evidence=[]),
        recommended_fix=SimpleNamespace(fix="f", rationale=""),
    )
    prompt = env.get_template("kernel_optimization.j2").render(
        pytorch_baseline_ms=1.0,
        roofline=saturated.to_dict(),
        kernel_code="pass",
        bottleneck=bottleneck,
        problem_description="p",
    )
    section = prompt.split("## ROOFLINE ANALYSIS")[1].split("## BOTTLENECK")[0]
    assert "Primary Bottleneck: UNKNOWN" in section
    assert "Memory SOL: 100.0%" in section
    assert "Compute SOL:" not in section
    assert "Efficiency:" not in section
    assert "Headroom:" not in section
    assert "At Roofline:" not in section


@pytest.mark.parametrize("name", ["AMD Instinct MI210", "AMD Instinct MI250X"])
@pytest.mark.parametrize("packed", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("share", [0.5, 1.0])
def test_fma_counts_give_the_true_share_of_the_unpacked_or_packed_peak(
    name, packed, share
):
    specs = get_gpu_specs(name)
    # A wave FMA is 64 lanes of 2 FLOPs, and a packed FMA does two per lane.
    # The counter counts either kind once.
    peak, flops_per_fma = (
        (specs["fp32_packed_tflops"], 64 * 2 * 2)
        if packed
        else (specs["peak_fp32_tflops"], 64 * 2)
    )
    duration_ms = 1.0
    fma_count = share * peak * 1e9 * duration_ms / flops_per_fma
    counted = _valu_flops(
        {
            "sq_insts_valu_add_f32": 0,
            "sq_insts_valu_mul_f32": 0,
            "sq_insts_valu_fma_f32": fma_count,
        },
        "fp32",
    )
    metrics = with_peak_specs(
        {"duration_ms": duration_ms, "mfma_util_pct": 0.0, "valu_fp32_flops": counted},
        specs,
    )

    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)

    assert result.compute_sol_pct == pytest.approx(share * 100, rel=0.02)


def _sol_result(analyzer, compute_sol_pct):
    return analyzer.analyze(
        ncu_metrics={"compute_sol_pct": compute_sol_pct, "memory_sol_pct": 1.0}
    )


@pytest.mark.parametrize("early_stop", [True, False])
def test_early_stop_halts_only_when_enabled_at_the_roofline(early_stop):
    analyzer = ROCmRooflineAnalyzer(config=ROCmRooflineConfig(early_stop=early_stop))
    result = _sol_result(analyzer, 90.0)

    stop, reason = analyzer.should_stop(result)

    assert result.at_roofline is True
    assert stop is early_stop
    assert ("At roofline" in reason) is early_stop


def test_early_stop_does_not_halt_below_the_threshold():
    analyzer = ROCmRooflineAnalyzer(config=ROCmRooflineConfig(early_stop=True))

    stop, _reason = analyzer.should_stop(_sol_result(analyzer, 60.0))

    assert stop is False


def test_convergence_stops_when_recent_rounds_stop_improving():
    analyzer = ROCmRooflineAnalyzer(config=ROCmRooflineConfig(convergence_rounds=3))

    outcomes = [analyzer.should_stop(_sol_result(analyzer, v)) for v in (30, 30, 30.05)]

    assert [stop for stop, _ in outcomes] == [False, False, True]
    assert "Converged" in outcomes[-1][1]


def test_convergence_waits_while_efficiency_keeps_improving():
    analyzer = ROCmRooflineAnalyzer(config=ROCmRooflineConfig(convergence_rounds=3))

    stops = [
        analyzer.should_stop(_sol_result(analyzer, v))[0] for v in (10, 20, 30, 40)
    ]

    assert stops == [False, False, False, False]


def test_reset_history_restarts_convergence():
    analyzer = ROCmRooflineAnalyzer(config=ROCmRooflineConfig(convergence_rounds=2))
    result = _sol_result(analyzer, 30.0)

    assert [analyzer.should_stop(result)[0] for _ in range(2)] == [False, True]
    analyzer.reset_history()
    assert [analyzer.should_stop(result)[0] for _ in range(2)] == [False, True]


def test_rounds_without_a_measured_compute_sol_do_not_count_toward_convergence():
    analyzer = ROCmRooflineAnalyzer(config=ROCmRooflineConfig(convergence_rounds=2))
    unmeasured = analyzer.analyze(
        ncu_metrics={"valu_utilization_pct": 20.0, "memory_bound_pct": 80.0}
    )

    assert [analyzer.should_stop(unmeasured)[0] for _ in range(4)] == [False] * 4
    assert analyzer.should_stop(_sol_result(analyzer, 30.0))[0] is False


@pytest.mark.parametrize(
    "config, early_stop, rounds",
    [
        pytest.param(
            None, False, ROCmRooflineConfig().convergence_rounds, id="default"
        ),
        pytest.param({"early_stop": True, "convergence_rounds": 2}, True, 2, id="dict"),
        pytest.param(
            ROCmRooflineConfig(early_stop=True, convergence_rounds=4),
            True,
            4,
            id="rocm-config",
        ),
        pytest.param(
            SimpleNamespace(early_stop=True, convergence_rounds=9),
            False,
            ROCmRooflineConfig().convergence_rounds,
            id="foreign-config-ignored",
        ),
    ],
)
def test_roofline_wrapper_builds_the_rocm_config(config, early_stop, rounds):
    wrapper = ROCmRooflineAnalyzerWrapper(roofline_config=config)

    assert wrapper.config.early_stop is early_stop
    assert wrapper.config.convergence_rounds == rounds


def test_roofline_wrapper_forwards_should_stop_and_reset_history():
    wrapper = ROCmRooflineAnalyzerWrapper(roofline_config={"convergence_rounds": 2})
    result = wrapper.analyze(ncu_metrics=_FLAT_ROCM_METRICS)

    assert [wrapper.should_stop(result)[0] for _ in range(2)] == [False, True]
    wrapper.reset_history()
    assert wrapper.should_stop(result)[0] is False
