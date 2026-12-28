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

import ast
from math import inf, nan
from pathlib import Path
from unittest.mock import Mock

import pytest

from kernel_perf_agent.kernel_opt.diagnose_prompt import judger_prompt, metric_schema
from kernel_perf_agent.kernel_opt.roofline import ncu_roofline as roof
from triton_kernel_agent import PromptManager, platform as gpu
from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
    OptimizationOrchestrator,
)

COMPUTE = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
MEMORY = "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"
TC = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
LEGACY = TC.replace("elapsed", "active")
INVALID_SOL = [None, nan, inf, -inf, True, False, {}, [], "n/a", "bad"] + [
    "50.0",
    "1.0",
    "96.0",
    "inf",
    "-inf",
]
FAILURE = "Analysis failed - no SOL metrics in NCU data"
BAD_SUFFIX = "SOL metric invalid or non-finite"


def _assert_sol(metrics, compute, memory, bottleneck, warning=None, tc=False):
    analyzer = roof.RooflineAnalyzer()
    res = analyzer.analyze(metrics)
    ctx = f"metrics={metrics!r}"
    eff = max(compute, memory)
    assert (res.compute_sol_pct, res.memory_sol_pct, res.bottleneck) == (
        compute,
        memory,
        bottleneck,
    ), ctx
    assert (res.efficiency_pct, res.headroom_pct, res.at_roofline) == (
        eff,
        max(0, 100 - eff),
        eff >= 95,
    ), ctx
    assert res.to_dict() == vars(res), ctx
    assert res.warnings == ([warning] if warning else []), ctx
    assert analyzer._is_using_tensor_cores(metrics) is tc, ctx
    assert res.uses_tensor_cores is tc, ctx
    return res


def test_profiler_contracts():
    root = Path(__file__).resolve().parents[1]
    module = "kernel_perf_agent.kernel_opt.profiler.ncu_profiler"
    tree = ast.parse((root / (module.replace(".", "/") + ".py")).read_text())
    assignments = [n for n in tree.body if isinstance(n, ast.Assign)]
    (call,) = [n.value for n in assignments if ast.unparse(n.targets[0]) == "METRICS"]
    assert ast.unparse(call.func) == "','.join"
    assert isinstance(call.args[0], ast.List)
    profiler_metrics = set(ast.literal_eval(call.args[0]))
    assert TC in roof.NCU_ROOFLINE_METRICS
    assert set(roof.NCU_ROOFLINE_METRICS) <= profiler_metrics
    section = metric_schema.NCU_METRIC_SECTIONS["SM & Compute Utilization"]
    assert TC in {key for _, key, _ in section}
    assert LEGACY not in roof.NCU_ROOFLINE_METRICS

    src = "triton_kernel_agent/opt_worker_component/profiling/kernel_profiler.py"
    nodes = list(ast.walk(ast.parse((root / src).read_text())))
    imports = [n for n in nodes if isinstance(n, ast.ImportFrom) and n.module == module]
    assert "MetricSelectionPolicy" in {a.name for n in imports for a in n.names}
    loaders = [
        n
        for n in nodes
        if isinstance(n, ast.Call) and ast.unparse(n.func).endswith("load_ncu_metrics")
    ]
    assert loaders, "expected at least one load_ncu_metrics call"
    for call in loaders:
        select_kw = next((k for k in call.keywords if k.arg == "select"), None)
        assert select_kw is not None, "load_ncu_metrics call must pass select="
        assert isinstance(select_kw.value, ast.Attribute)
        assert ast.unparse(select_kw.value) == "MetricSelectionPolicy.LAST"


@pytest.mark.parametrize("bad", INVALID_SOL)
def test_invalid_sol_guards(bad):
    invalid = {COMPUTE: bad, MEMORY: bad, TC: bad}
    _assert_sol(invalid, 0, 0, "unknown", FAILURE)
    _assert_sol({**invalid, MEMORY: 80.0}, 0, 80, "memory", f"Compute {BAD_SUFFIX}")
    _assert_sol({**invalid, COMPUTE: 75.0}, 75, 0, "compute", f"Memory {BAD_SUFFIX}")
    _assert_sol(
        {COMPUTE: bad, MEMORY: 0.0}, 0, 0, "underutilized", f"Compute {BAD_SUFFIX}"
    )


@pytest.mark.parametrize(
    "tc_metrics,expected",
    [
        pytest.param({}, False, id="empty"),
        pytest.param({TC: nan, LEGACY: "n/a"}, False, id="both_invalid"),
        pytest.param({TC: "50.0"}, False, id="isolated_num_str"),
        pytest.param({TC: "50.0", LEGACY: 1.0}, False, id="num_str_below_legacy"),
        pytest.param({TC: 0.0, LEGACY: 80.0}, False, id="falsy_zero_precedence"),
        pytest.param({TC: 1.0}, False, id="below_threshold"),
        pytest.param({TC: 5.0}, False, id="at_threshold_5"),
        pytest.param({TC: 20.0}, True, id="primary_elapsed"),
        pytest.param({TC: 5.0001}, True, id="above_threshold"),
        pytest.param({LEGACY: 25.0}, True, id="legacy_fallback"),
        pytest.param({TC: 80.0, LEGACY: 1.0}, True, id="primary_over_legacy"),
        pytest.param({TC: "1.0", LEGACY: 25.0}, True, id="num_str_above_legacy"),
    ],
)
def test_tensor_core_detection(tc_metrics, expected):
    _assert_sol({COMPUTE: 85, MEMORY: 50, **tc_metrics}, 85, 50, "compute", tc=expected)


@pytest.mark.parametrize("bad", INVALID_SOL)
def test_tensor_core_invalid_primary_fallback(bad):
    metrics = {COMPUTE: 85, MEMORY: 50, TC: bad, LEGACY: 25.0}
    _assert_sol(metrics, 85, 50, "compute", tc=True)


def test_classifications_and_summary():
    _assert_sol({}, 0, 0, "unknown", FAILURE)
    _assert_sol({MEMORY: 80}, 0, 80, "memory", "Compute SOL metric missing")
    _assert_sol({COMPUTE: 0.0}, 0, 0, "underutilized", "Memory SOL metric missing")
    _assert_sol({COMPUTE: 50, MEMORY: 85}, 50, 85, "memory")
    _assert_sol({COMPUTE: 70, MEMORY: 70}, 70, 70, "memory")
    _assert_sol({COMPUTE: 30, MEMORY: 45}, 30, 45, "underutilized")
    high = _assert_sol(
        {COMPUTE: 102.0, MEMORY: 40, TC: 20}, 102, 40, "compute", tc=True
    )
    low = _assert_sol({COMPUTE: 70}, 70, 0, "compute", "Memory SOL metric missing")
    above = roof.format_roofline_summary(high)
    below = roof.format_roofline_summary(low)
    assert "Status: AT ROOFLINE" in above
    assert "Warnings:" not in above
    assert "Tensor Cores: Yes" in above
    assert "Tensor Cores: No" in below
    assert "Headroom: 30.0%" in below
    assert "Warnings: Memory SOL metric missing" in below


def test_config_stopping_and_reset():
    default = gpu.NvidiaRooflineAnalyzer()
    assert default.config is default._get_delegate().config
    assert default.config.early_stop is True
    assert default.config.threshold_pct == 95.0
    cfg = roof.RooflineConfig(
        threshold_pct=90.0,
        early_stop=False,
        convergence_rounds=3,
        min_improvement_pct=0.5,
        tensor_core_threshold=10.0,
    )
    custom = gpu.NvidiaRooflineAnalyzer(roofline_config=cfg)
    assert custom.config is cfg
    assert custom.analyze({TC: 10.0, COMPUTE: 90.0}).uses_tensor_cores is False
    assert custom.analyze({TC: 10.1, COMPUTE: 90.0}).uses_tensor_cores is True
    high = custom.analyze({COMPUTE: 102.0, MEMORY: 40.0})
    assert default.should_stop(high) == (True, "At roofline (102.0% SOL >= 95.0%)")
    assert custom.should_stop(high) == (False, "")
    for sol in (50.0, 51.0, 51.2):
        assert custom.should_stop(custom.analyze({COMPUTE: sol})) == (False, "")
    last = custom.analyze({COMPUTE: 51.3})
    assert custom.should_stop(last) == (True, "Converged (improvement 0.30% < 0.5%)")
    custom.reset_history()
    assert custom.should_stop(last) == (False, "")
    assert custom.should_stop(last) == (False, "")


@pytest.mark.parametrize(
    "compute,memory,early_stop",
    [(None, 96.0, True), (96.0, None, True), (None, 95.0, True), (None, 96.0, False)],
    ids=["mem96_stop", "comp96_stop", "mem95_boundary", "mem96_disabled_conv1"],
)
def test_partial_sol_orchestrator(tmp_path, compute, memory, early_stop):
    expected_sol = memory if compute is None else compute
    cfg = roof.RooflineConfig(
        early_stop=early_stop, convergence_rounds=5 if early_stop else 1
    )
    analyzer = gpu.registry.create("roofline_analyzer", "nvidia", roofline_config=cfg)
    assert isinstance(analyzer, gpu.NvidiaRooflineAnalyzer)
    assert analyzer.config is cfg
    cache = {
        "efficiency_pct": 40.0,
        "ncu_metrics": {"k": {COMPUTE: 35.0, MEMORY: 40.0}},
    }
    candidate = Mock(metrics={"k": {COMPUTE: compute, MEMORY: memory, TC: 20.0}})
    profiler, bench, diagnosis = Mock(), Mock(), Mock(roofline=analyzer)
    profiler.profile_kernel.side_effect = [candidate, Mock(metrics={"k": {MEMORY: 88}})]
    bench.benchmark_kernel.return_value = {"time_ms": 1.0}
    diagnosis.analyze.return_value = [judger_prompt.BottleneckResult("memory", "", "")]
    opt = OptimizationOrchestrator(
        profiler=profiler,
        benchmarker=bench,
        bottleneck_analyzer=diagnosis,
        verification_worker=None,
        prompt_manager=PromptManager(),
        provider=None,
        model="test",
        high_reasoning_effort=False,
        kernel_file=tmp_path / "k.py",
        gpu_specs={},
        pytorch_baseline_time=5.0,
        artifact_dir=tmp_path,
        output_dir=tmp_path,
        logger=Mock(),
        roofline_analyzer=analyzer,
    )
    opt._generate_optimized_kernel = Mock(return_value="faster")
    opt._verify_and_refine = Mock(return_value=(True, "faster", ""))
    opt._generate_reflexion = Mock(return_value=None)
    ok, code, perf = opt.optimize_kernel("old", Path(__file__), ["test"], 2.0, 1, cache)
    assert ok is True
    assert code == "faster"
    assert perf["best_time_ms"] == 1.0
    assert perf["best_runtime_sol_pct"] == expected_sol
    if early_stop:
        assert f"At roofline ({expected_sol:.1f}% SOL" in perf["early_stop_reason"]
    else:
        assert "early_stop_reason" not in perf
