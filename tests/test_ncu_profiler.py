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

import csv
import json
from decimal import Decimal
from math import inf, nan
from pathlib import Path
from unittest.mock import ANY, Mock, patch

import pytest

pd = pytest.importorskip("pandas")

from kernel_perf_agent.kernel_opt.diagnose_prompt import judger_prompt  # noqa: E402
from kernel_perf_agent.kernel_opt.profiler import ncu_profiler as ncu  # noqa: E402
from kernel_perf_agent.kernel_opt.roofline import ncu_roofline as roof  # noqa: E402
from triton_kernel_agent import PromptManager, platform as gpu  # noqa: E402
from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (  # noqa: E402
    OptimizationOrchestrator,
)
from triton_kernel_agent.opt_worker_component.profiling import (  # noqa: E402
    kernel_profiler as kp,
)

NAME = "Kernel Name"
CYCLES = "sm__cycles_active.avg"
COMPUTE = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
MEMORY = "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"
TC = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
FAILURE = "Analysis failed - no SOL metrics in NCU data"
BAD_SUFFIX = "SOL metric invalid or non-finite"
BIG = 9007199254740993
SOL = (CYCLES, COMPUTE, MEMORY, TC)
UNITS = {CYCLES: "cycle", COMPUTE: "%", TC: "%"}
Policy = ncu.MetricSelectionPolicy
OBJECTS = [{"a": 1}, [1, 2]]
MIXED = [Decimal("1.5"), 1.0, -inf, Decimal("NaN"), Decimal("sNaN")] + [
    BIG,
    float(BIG - 1),
    True,
]
CATS = ["90", "1000"]
CAT_ORD = pd.CategoricalDtype(CATS, ordered=True)
RANK_CASES = [
    pytest.param(["90", "1,000", "200"], None, 1, id="comma_strings"),
    pytest.param([90.0, 1000.0, 200.0], None, 1, id="float_values"),
    pytest.param([90, pd.NA, 200], "Int64", 2, id="nullable_int64_na"),
    pytest.param([BIG - 1, BIG, pd.NA], "Int64", 1, id="large_int64_gt_2p53"),
    pytest.param([nan, -inf], None, 1, id="nan_neg_inf"),
    pytest.param([-inf, nan], None, 0, id="neg_inf_nan"),
    pytest.param([-inf, 0.0, inf], None, 2, id="inf_ordering"),
    pytest.param([100.0, 500.0, 500.0, 200.0], None, 1, id="numeric_tie"),
    pytest.param(["100", "500", "500.0", "200"], None, 1, id="string_tie"),
    pytest.param([None, *CATS], CAT_ORD, 2, id="categorical_ordered_na"),
    pytest.param([None, None], pd.CategoricalDtype(CATS), 1, id="categorical_all_na"),
    pytest.param(MIXED + OBJECTS, object, 5, id="mixed_types_decimal"),
    pytest.param(OBJECTS + [42], object, 2, id="non_scalars_and_int"),
    pytest.param(OBJECTS, object, 1, id="non_scalars_only"),
    pytest.param(["1_000", "90"], None, 1, id="underscore_str_rejected"),
    pytest.param([nan, nan], None, 1, id="all_nan"),
    pytest.param([pd.NA, pd.NA], "Int64", 1, id="all_pd_na"),
    pytest.param(["n/a", "n/a"], None, 1, id="all_na_str"),
]
max_cycles = pytest.mark.parametrize("policy", [Policy.MAX_CYCLES, "max_cycles"])


def _write_csv(tmp_path, rows, columns=(CYCLES,), units=True):
    path = tmp_path / "ncu.csv"
    header = ["ID", NAME, *columns]
    data = [[UNITS.get(col, "") for col in header]] if units else []
    data.extend([i, *row] for i, row in enumerate(rows))
    path.write_text("==WARNING== Missing sections\n==PROF== Profiling results\n")
    pd.DataFrame(data, columns=header).to_csv(
        path, mode="a", index=False, quoting=csv.QUOTE_ALL
    )
    return path


def test_policies(tmp_path):
    df = pd.DataFrame({NAME: "k0 k1 k2 j0 j1 j2".split(), CYCLES: [1, 5, 2, 0, 3, 1]})
    path = _write_csv(tmp_path, df.values, units=False)
    for index, expected, policies in [
        (0, "k0", [Policy.FIRST, "first", " First "]),
        (1, "k1", [Policy.MAX_CYCLES, "max_cycles", "MAX_CYCLES", " MAX_CYCLES "]),
        (2, "j2", [Policy.LAST, "last", "LAST", "median", "", None, 123]),
    ]:
        for policy in policies:
            assert ncu._apply_selection_policy(df, policy)[NAME].item() == expected
            assert ncu.load_ncu_metrics(path, select=policy)[NAME].item() == expected
            groups = ncu.load_ncu_metrics(path, select=policy, name_list=["k", "j"])
            assert groups[NAME].tolist() == [f"k{index}", f"j{index}"]
    for part in (df[:0], df[:1], df[[NAME]]):
        assert ncu._apply_selection_policy(part, Policy.MAX_CYCLES).equals(part.tail(1))


@max_cycles
@pytest.mark.parametrize("values,dtype,pos", RANK_CASES)
def test_rank(policy, values, dtype, pos):
    df = pd.DataFrame(
        {
            NAME: [f"k{i}" for i in range(len(values))],
            CYCLES: pd.Series(values, dtype=dtype),
        }
    )
    df.index = [0] * len(values)
    before = df.copy(deep=True)
    selected = ncu._apply_selection_policy(df, policy)
    pd.testing.assert_frame_equal(selected, before.iloc[[pos]], check_exact=True)
    assert df.equals(before)


@max_cycles
@pytest.mark.parametrize("names", [None, ["k"]])
@pytest.mark.parametrize("coerce", [False, True])
def test_csv_rank(tmp_path, policy, names, coerce):
    def ranked(rows, **kwargs):
        opts = {"select": policy, "name_list": names, "coerce_numeric": coerce}
        df = ncu.load_ncu_metrics(_write_csv(tmp_path, rows, **kwargs), **opts)
        return df[NAME].item(), df[CYCLES].item()

    pair = [("k0", BIG - 1), ("k1", BIG)]
    assert ranked(pair) == ("k1", BIG if coerce else str(BIG))
    sibling = [*pair, ("other", "n/a")]
    assert ranked(sibling, units=False)[0] == "k1"
    assert ranked(sibling) == ("k1", ANY if coerce else str(BIG))
    assert ranked([("k0", "n/a"), ("k1", "-inf")])[0] == "k1"
    assert ranked([("k0", "n/a", 80), ("k1", "n/a", 80)], columns=SOL[:2])[0] == "k1"
    assert ranked([("k0", "90"), ("k1", "1000")]) == ("k1", 1000 if coerce else "1000")
    commas = [("k0", "900"), ("k1", "1,000"), ("k2", " 200 ")]
    assert ranked(commas) == ("k1", 1000 if coerce else "1,000")
    pct_first = ranked([("k0", "10.1%"), ("k1", "10.1")])
    assert pct_first == (("k0", 10.1) if coerce else ("k1", "10.1"))
    assert ranked([("k0", "0.1"), ("k1", "0.1%")]) == ("k0", 0.1 if coerce else "0.1")


@pytest.mark.parametrize(
    "compute,memory,tc,bottleneck,warning",
    [
        (88.5, 41.2, 62.4, "compute", None),
        (None, 76.0, None, "memory", f"Compute {BAD_SUFFIX}"),
        (None, None, None, "unknown", FAILURE),
    ],
    ids=["valid_tc", "partial_na", "all_sol_na"],
)
def test_csv_to_roofline_pipeline(tmp_path, compute, memory, tc, bottleneck, warning):
    row = ["k", 100, *("n/a" if v is None else v for v in (compute, memory, tc))]
    df = ncu.load_ncu_metrics(_write_csv(tmp_path, [row], SOL))
    flat = json.loads(ncu.metrics_to_prompt(df))["k"]
    assert (flat[COMPUTE], flat[MEMORY], flat[TC]) == (compute, memory, tc)
    res = roof.RooflineAnalyzer().analyze(flat)
    assert res.compute_sol_pct == (0.0 if compute is None else compute)
    assert res.memory_sol_pct == (0.0 if memory is None else memory)
    assert res.bottleneck == bottleneck
    assert res.uses_tensor_cores is (tc is not None)
    assert res.warnings == ([warning] if warning else [])


@pytest.mark.parametrize(
    "compute_cell,memory_cell,early_stop",
    [("n/a", "96", True), ("96", "n/a", True), ("n/a", "96", False)],
    ids=["na_mem96_stop", "comp96_na_stop", "na_mem96_disabled"],
)
def test_csv_to_orchestrator_pipeline(tmp_path, compute_cell, memory_cell, early_stop):
    profiler_obj = kp.KernelProfiler(Mock(), tmp_path, tmp_path)
    profiler_obj.ncu_version = "synthetic"
    path = _write_csv(
        tmp_path,
        [("k0", 100, 20, 30, 0), ("triton_k", 500, compute_cell, memory_cell, 20)],
        SOL,
    )
    with patch.object(kp, "profile_triton_kernel", return_value=path):
        candidate = profiler_obj._profile_kernel_impl(path, path, path, 1, 1)
    assert list(candidate.metrics) == ["triton_k"]
    cfg = roof.RooflineConfig(
        early_stop=early_stop, convergence_rounds=5 if early_stop else 1
    )
    analyzer = gpu.registry.create("roofline_analyzer", "nvidia", roofline_config=cfg)
    assert isinstance(analyzer, gpu.NvidiaRooflineAnalyzer)
    assert analyzer.config is cfg
    cache = {
        "efficiency_pct": 40.0,
        "ncu_metrics": {"triton_k": {COMPUTE: 35.0, MEMORY: 40.0}},
    }
    profiler, bench, diagnosis = Mock(), Mock(), Mock(roofline=analyzer)
    profiler.profile_kernel.side_effect = [
        candidate,
        Mock(metrics={"triton_k": {MEMORY: 88}}),
    ]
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
    assert perf["best_runtime_sol_pct"] == 96.0
    if early_stop:
        assert "At roofline (96.0% SOL" in perf["early_stop_reason"]
    else:
        assert "early_stop_reason" not in perf
