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

"""rocprof output parsing, counter passes, and profiling budgets."""

import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernel_perf_agent.kernel_opt.profiler.rocprof_profiler import (
    _merge_rocprof_outputs,
    _run_rocprof_pmc,
    _run_rocprof_stats,
    _run_rocprofv3_pmc_passes,
    profile_triton_kernel_rocm,
)
from rocm_helpers import _clear_visible_cus_cache  # noqa: F401


def test_missing_rocprof_csv_is_not_a_profile(tmp_path):
    stats = tmp_path / "rocprof_round_1_stats.csv"
    pmc = tmp_path / "rocprof_round_1_pmc.csv"
    with pytest.raises(RuntimeError, match="without a usable CSV"):
        _merge_rocprof_outputs(stats, pmc)

    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "kernel,1,2000000,2000000,100\n"
    )
    with pytest.raises(RuntimeError, match="without a usable CSV"):
        _merge_rocprof_outputs(stats, pmc)


def test_collected_rocprof_csvs_keep_measured_counters(tmp_path):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "kernel,1,2000000,2000000,100\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        "KERNEL_DISPATCH,kernel,0,2000000\n"
    )
    pmc.write_text(
        "Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n"
        "1,kernel,SQ_INSTS_VALU,900\n"
        "1,kernel,SQ_INSTS_SALU,100\n"
        "1,kernel,TCC_HIT_sum,80\n"
        "1,kernel,TCC_MISS_sum,20\n"
    )
    metrics = _merge_rocprof_outputs(stats, pmc)
    assert metrics["duration_ms"] == 2.0
    assert metrics["sq_insts_valu"] == 900.0
    assert metrics["valu_utilization_pct"] == 90.0
    assert "compute_sol_pct" not in metrics
    assert "memory_sol_pct" not in metrics
    assert metrics["tcc_hit"] == 80.0
    assert metrics["tcc_miss"] == 20.0
    assert "sq_waves" not in metrics
    assert "tcc_ea_rdreq" not in metrics
    assert "fetch_size_kb" not in metrics


def test_pmc_csv_without_counter_rows_is_not_a_profile(tmp_path):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "kernel,1,2000000,2000000,100\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        "KERNEL_DISPATCH,kernel,0,2000000\n"
    )
    pmc.write_text("KernelName,SQ_INSTS_VALU\nkernel,900\n")

    with pytest.raises(RuntimeError, match="no counter rows"):
        _merge_rocprof_outputs(stats, pmc)


def test_duration_is_the_median_triton_dispatch(tmp_path):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "at::native::vectorized_elementwise,2,3000,1500,10\n"
        "triton_add,4,140000,35000,90\n"
        "_reduce_kernel,4,2000,500,1\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        "KERNEL_DISPATCH,at::native::fill,0,1000\n"
        "KERNEL_DISPATCH,triton_add,1000,21000\n"
        "KERNEL_DISPATCH,triton_add,21000,41000\n"
        "KERNEL_DISPATCH,triton_add,41000,61000\n"
        "KERNEL_DISPATCH,triton_add,61000,141000\n"
        "KERNEL_DISPATCH,_reduce_kernel,141000,141500\n"
        "KERNEL_DISPATCH,at::native::fill,141500,144000\n"
    )
    pmc.write_text("Counter_Name,Counter_Value\nSQ_INSTS_VALU,100\n")
    metrics = _merge_rocprof_outputs(stats, pmc)
    # triton_add dispatches are 20000, 20000, 20000 and 80000 ns. The median
    # is 20000 ns. The slow last dispatch and the later _reduce_kernel are not.
    assert metrics["duration_ms"] == pytest.approx(0.02)


def test_busier_helper_kernel_is_the_profiled_dispatch(tmp_path):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    # Helper wins on TotalDurationNs only. Main has more calls and a shorter
    # average, and it is the later row.
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "at::native::vectorized_elementwise,1,3000,3000,0\n"
        "triton_helper,2,1000000,500000,56\n"
        "triton_main,8,800000,100000,44\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        "KERNEL_DISPATCH,triton_helper,0,500000\n"
        "KERNEL_DISPATCH,triton_main,500000,600000\n"
        "KERNEL_DISPATCH,triton_helper,600000,1100000\n"
        "KERNEL_DISPATCH,triton_main,1100000,1200000\n"
    )
    pmc.write_text(
        "Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n"
        "1,triton_helper,SQ_INSTS_VALU,10\n"
        "2,triton_main,SQ_INSTS_VALU,900\n"
        "3,triton_helper,SQ_INSTS_VALU,40\n"
        "4,triton_main,SQ_INSTS_VALU,800\n"
    )
    metrics = _merge_rocprof_outputs(stats, pmc)
    # Median helper dispatch is 500000 ns. Median main dispatch is 100000 ns.
    assert metrics["duration_ms"] == pytest.approx(0.5)
    assert metrics["sq_insts_valu"] == 40.0


@pytest.mark.parametrize(
    "runtime_kernel", ["__amd_rocclr_copyBuffer", "void at::native::elementwise"]
)
def test_runtime_kernel_does_not_win_the_profiled_dispatch(tmp_path, runtime_kernel):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    # The runtime kernel has more total time than the Triton kernel.
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        f"{runtime_kernel},1,2000000,2000000,83\n"
        "triton_add,4,400000,100000,17\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        f"KERNEL_DISPATCH,{runtime_kernel},0,2000000\n"
        "KERNEL_DISPATCH,triton_add,2000000,2100000\n"
        "KERNEL_DISPATCH,triton_add,2100000,2200000\n"
    )
    pmc.write_text(
        "Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n"
        f"1,{runtime_kernel},SQ_INSTS_VALU,1\n"
        "2,triton_add,SQ_INSTS_VALU,10\n"
        "3,triton_add,SQ_INSTS_VALU,80\n"
    )
    metrics = _merge_rocprof_outputs(stats, pmc)
    # Median triton_add is 100000 ns. The longer runtime kernel is not the duration.
    assert metrics["duration_ms"] == pytest.approx(0.1)
    assert metrics["sq_insts_valu"] == 80.0


def test_pmc_keeps_the_last_dispatch_of_the_profiled_kernel(tmp_path):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "at::native::vectorized_elementwise,1,3000,3000,1\n"
        "triton_kernel,2,200000,100000,99\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        "KERNEL_DISPATCH,triton_kernel,0,100000\n"
        "KERNEL_DISPATCH,triton_kernel,100000,200000\n"
    )
    pmc.write_text(
        "Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n"
        "1,triton_kernel,SQ_INSTS_VALU,100\n"
        "2,triton_kernel,SQ_INSTS_VALU,250\n"
        "3,at::native::vectorized_elementwise,SQ_INSTS_VALU,900\n"
    )
    metrics = _merge_rocprof_outputs(stats, pmc)
    assert metrics["sq_insts_valu"] == 250.0


def _merged_metrics(tmp_path, counters: dict[str, float]) -> dict:
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\ntriton_k,1,100000,100000,100\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        "KERNEL_DISPATCH,triton_k,0,100000\n"
    )
    pmc.write_text(
        "Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n"
        + "".join(f"1,triton_k,{name},{value}\n" for name, value in counters.items())
    )
    return _merge_rocprof_outputs(stats, pmc)


@pytest.mark.parametrize(
    "counters,flops",
    [
        pytest.param({"SQ_INSTS_VALU_FLOPS_FP32": 134217728}, 8589934592, id="gfx950"),
        pytest.param(
            {
                "SQ_INSTS_VALU_ADD_F32": 10,
                "SQ_INSTS_VALU_MUL_F32": 20,
                "SQ_INSTS_VALU_FMA_F32": 67108864,
            },
            64 * (10 + 20 + 2 * 67108864),
            id="gfx90a_gfx942",
        ),
    ],
)
def test_compute_counters_become_fp32_flops_and_mfma_util(tmp_path, counters, flops):
    metrics = _merged_metrics(tmp_path, {**counters, "MfmaUtil": 17.5})
    assert metrics["valu_fp32_flops"] == flops
    assert metrics["mfma_util_pct"] == 17.5


def test_missing_compute_counters_are_not_zero(tmp_path):
    metrics = _merged_metrics(
        tmp_path, {"SQ_INSTS_VALU_FMA_F32": 5, "SQ_INSTS_VALU": 9}
    )
    assert "valu_fp32_flops" not in metrics
    assert "mfma_util_pct" not in metrics


@pytest.mark.parametrize(
    "counters,key,flops",
    [
        pytest.param(
            {"SQ_INSTS_VALU_FLOPS_FP16": 100},
            "valu_fp16_flops",
            64 * 100,
            id="fp16-gfx950",
        ),
        pytest.param(
            {"SQ_INSTS_VALU_FLOPS_FP64": 100},
            "valu_fp64_flops",
            64 * 100,
            id="fp64-gfx950",
        ),
        pytest.param(
            {
                "SQ_INSTS_VALU_ADD_F16": 10,
                "SQ_INSTS_VALU_MUL_F16": 20,
                "SQ_INSTS_VALU_FMA_F16": 30,
            },
            "valu_fp16_flops",
            64 * (10 + 20 + 2 * 30),
            id="fp16-gfx90a_gfx942",
        ),
        pytest.param(
            {
                "SQ_INSTS_VALU_ADD_F64": 10,
                "SQ_INSTS_VALU_MUL_F64": 20,
                "SQ_INSTS_VALU_FMA_F64": 30,
            },
            "valu_fp64_flops",
            64 * (10 + 20 + 2 * 30),
            id="fp64-gfx90a_gfx942",
        ),
    ],
)
def test_fp16_and_fp64_counters_become_flops(tmp_path, counters, key, flops):
    assert _merged_metrics(tmp_path, counters)[key] == flops


def _run_pmc_passes_with_compute_script(
    tmp_path, compute_source: str, timeout: int = 30
):
    """Run every PMC pass with a fake rocprofv3.

    ``compute_source`` is the fake's body for the compute pass, which is the
    one that asks for MfmaUtil. It drops ``compute_pass_ran`` first.
    """
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3",
        "import sys, time\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('-o') + 1])\n"
        "text = Path(args[args.index('-i') + 1]).read_text()\n"
        "dest = out.with_name(out.name + '_counter_collection.csv')\n"
        "if 'MfmaUtil' in text:\n"
        "    (out.parent / 'compute_pass_ran').write_text('1')\n"
        + compute_source
        + "else:\n"
        "    dest.write_text('Counter_Name,Counter_Value\\nSQ_WAVES,1\\n')\n",
    )
    pmc = tmp_path / "pmc.csv"
    _run_rocprofv3_pmc_passes(
        rocprof_bin=bin_path,
        benchmark_script=tmp_path / "bench.py",
        workdir=tmp_path,
        out_csv=pmc,
        python_executable=sys.executable,
        env={},
        timeout=timeout,
    )
    return Path(str(pmc) + "_counter_collection.csv")


@pytest.mark.parametrize(
    "compute_source",
    [
        pytest.param("    raise SystemExit(0)\n", id="exit-0-without-csv"),
        pytest.param("    raise SystemExit(1)\n", id="nonzero-exit"),
        pytest.param(
            "    dest.write_text('Counter_Name,Counter_Value\\n')\n", id="header-only"
        ),
    ],
)
def test_failed_compute_pass_does_not_fail_the_profile(tmp_path, compute_source):
    merged = _run_pmc_passes_with_compute_script(tmp_path, compute_source)
    assert (tmp_path / "compute_pass_ran").is_file()
    assert "SQ_WAVES,1" in merged.read_text()


def test_compute_pass_counters_reach_the_merged_csv(tmp_path):
    merged = _run_pmc_passes_with_compute_script(
        tmp_path, "    dest.write_text('Counter_Name,Counter_Value\\nMfmaUtil,3\\n')\n"
    )
    assert "MfmaUtil,3" in merged.read_text()


def test_rocprof_wrapper_resolves_relative_paths(tmp_path, monkeypatch):
    import logging

    from triton_kernel_agent.opt_worker_component.profiling.rocprof_wrapper_factory import (
        ROCmWrapperFactory,
    )

    monkeypatch.chdir(tmp_path)
    sub = Path("sub")
    sub.mkdir()
    kernel = sub / "my_kernel.py"
    problem = sub / "my_problem.py"
    kernel.write_text("def kernel_function(): pass\n")
    problem.write_text("def get_inputs(): return []\n")

    wrapper = ROCmWrapperFactory(logging.getLogger("test")).create_rocprof_wrapper(
        kernel_file=kernel,
        problem_file=problem,
        output_dir=Path("out"),
    )
    content = wrapper.read_text()
    assert repr(str(kernel.resolve().parent)) in content
    assert repr(str(problem.resolve().parent)) in content


def test_compute_pass_timeout_is_not_skipped(tmp_path, monkeypatch):
    compute_pass_ran = False

    def fake_run(cmd, *args, **kwargs):
        nonlocal compute_pass_ran
        out = Path(cmd[cmd.index("-o") + 1])
        text = Path(cmd[cmd.index("-i") + 1]).read_text()
        if "MfmaUtil" in text:
            compute_pass_ran = True
            raise subprocess.TimeoutExpired(cmd, 1)
        dest = out.with_name(out.name + "_counter_collection.csv")
        dest.write_text("Counter_Name,Counter_Value\nSQ_WAVES,1\n")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocprof_profiler.subprocess.run",
        fake_run,
    )
    with pytest.raises(subprocess.TimeoutExpired):
        _run_rocprofv3_pmc_passes(
            rocprof_bin=tmp_path / "rocprofv3",
            benchmark_script=tmp_path / "bench.py",
            workdir=tmp_path,
            out_csv=tmp_path / "pmc.csv",
            python_executable=sys.executable,
            env={},
            timeout=30,
        )
    assert compute_pass_ran


def test_l2_hit_rate_and_vmem_share_come_from_counters(tmp_path):
    metrics = _merged_metrics(
        tmp_path,
        {
            "TCC_HIT_sum": 8,
            "TCC_MISS_sum": 2,
            "SQ_INSTS_VALU": 60,
            "SQ_INSTS_VMEM_RD": 30,
            "SQ_INSTS_VMEM_WR": 10,
        },
    )
    assert metrics["tcc_cache_hit_rate_pct"] == pytest.approx(80.0)
    assert metrics["valu_utilization_pct"] == pytest.approx(60.0)
    assert metrics["memory_bound_pct"] == pytest.approx(40.0)
    idle = _merged_metrics(tmp_path, {"TCC_HIT_sum": 0, "TCC_MISS_sum": 0})
    assert idle["tcc_cache_hit_rate_pct"] == 0.0


def test_gfx942_ea_names_fill_the_ea_metrics(tmp_path):
    metrics = _merged_metrics(
        tmp_path, {"TCC_EA0_RDREQ_sum": 11, "TCC_EA0_WRREQ_sum": 7}
    )
    assert metrics["tcc_ea_rdreq"] == 11.0
    assert metrics["tcc_ea_wrreq"] == 7.0


def test_gfx950_flops_counter_wins_over_instruction_counts(tmp_path):
    metrics = _merged_metrics(
        tmp_path,
        {
            "SQ_INSTS_VALU_FLOPS_FP32": 100,
            "SQ_INSTS_VALU_ADD_F32": 1,
            "SQ_INSTS_VALU_MUL_F32": 1,
            "SQ_INSTS_VALU_FMA_F32": 1,
        },
    )
    assert metrics["valu_fp32_flops"] == 6400


def test_stats_csv_without_kernel_trace_is_not_a_profile(tmp_path):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "triton_add,4,204960,51240,100\n"
    )
    pmc.write_text("Counter_Name,Counter_Value\nSQ_INSTS_VALU,100\n")
    with pytest.raises(RuntimeError, match="kernel trace has no dispatch"):
        _merge_rocprof_outputs(stats, pmc)


def test_stats_csv_without_averagens_is_not_a_profile(tmp_path):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    stats.write_text("Name,Calls,Duration(ns)\nkernel,1,2000000\n")
    pmc.write_text("Counter_Name,Counter_Value\nSQ_INSTS_VALU,900\nSQ_INSTS_SALU,100\n")
    with pytest.raises(RuntimeError, match="no AverageNs"):
        _merge_rocprof_outputs(stats, pmc)


def _fake_rocprof(path, source: str) -> str:
    path.write_text("#!/usr/bin/env python3\n" + source)
    path.chmod(0o755)
    return str(path)


def test_rocprofv3_pass_without_csv_is_not_collected(tmp_path):
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3",
        "import sys\n"
        "out = sys.argv[sys.argv.index('-o') + 1]\n"
        "if out.endswith('_pass0_0'):\n"
        "    open(out + '_counter_collection.csv', 'w').write(\n"
        "        'Counter_Name,Counter_Value\\nSQ_INSTS_VALU,900\\n'\n"
        "    )\n",
    )
    out_csv = tmp_path / "pmc.csv"
    with pytest.raises(RuntimeError, match="wrote no"):
        _run_rocprofv3_pmc_passes(
            rocprof_bin=bin_path,
            benchmark_script=tmp_path / "bench.py",
            workdir=tmp_path,
            out_csv=out_csv,
            python_executable=sys.executable,
            env={},
            timeout=30,
        )
    assert not Path(str(out_csv) + "_counter_collection.csv").exists()


def test_rocprof_exit_0_does_not_keep_the_previous_kernel(tmp_path):
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3", "import sys\nraise SystemExit(0)\n"
    )
    stats = tmp_path / "rocprof_round_1_stats.csv"
    pmc = tmp_path / "rocprof_round_1_pmc.csv"
    stats.with_name(stats.name + "_kernel_stats.csv").write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "old_kernel,1,5000000,5000000,100\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        "KERNEL_DISPATCH,old_kernel,0,5000000\n"
    )
    # Pass 2 choice 0 is TCC_EA0_RDREQ. Pass 4 is FETCH_SIZE.
    Path(str(pmc) + "_pass2_0_counter_collection.csv").write_text(
        "Counter_Name,Counter_Value\nTCC_EA0_RDREQ_sum,99\n"
    )
    Path(str(pmc) + "_pass4_0_counter_collection.csv").write_text(
        "Counter_Name,Counter_Value\nFETCH_SIZE,4194304\n"
    )
    shared = {
        "rocprof_bin": bin_path,
        "benchmark_script": tmp_path / "bench.py",
        "workdir": tmp_path,
        "python_executable": sys.executable,
        "env": {},
        "timeout": 30,
    }
    with pytest.raises(RuntimeError, match="did not write"):
        _run_rocprof_stats(out_csv=stats, **shared)
    with pytest.raises(RuntimeError, match="wrote no"):
        _run_rocprofv3_pmc_passes(out_csv=pmc, **shared)
    with pytest.raises(RuntimeError, match="without a usable CSV"):
        _merge_rocprof_outputs(stats, pmc)


def test_rocprof_stale_ea_file_does_not_skip_the_backup_name(tmp_path):
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3",
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('-o') + 1])\n"
        "text = Path(args[args.index('-i') + 1]).read_text()\n"
        "if 'TCC_EA0_' in text:\n"
        "    raise SystemExit(0)\n"
        "name, value = 'SQ_WAVES', '1'\n"
        "if 'TCC_EA_RDREQ_sum' in text:\n"
        "    name, value = 'TCC_EA_RDREQ_sum', '11'\n"
        "elif 'TCC_EA_WRREQ_sum' in text:\n"
        "    name, value = 'TCC_EA_WRREQ_sum', '7'\n"
        "elif 'FETCH_SIZE' in text:\n"
        "    name, value = 'FETCH_SIZE', '8'\n"
        "out.with_name(out.name + '_counter_collection.csv').write_text(\n"
        "    f'Counter_Name,Counter_Value\\n{name},{value}\\n'\n"
        ")\n",
    )
    pmc = tmp_path / "pmc.csv"
    Path(str(pmc) + "_pass2_0_counter_collection.csv").write_text(
        "Counter_Name,Counter_Value\nTCC_EA0_RDREQ_sum,99\n"
    )
    _run_rocprofv3_pmc_passes(
        rocprof_bin=bin_path,
        benchmark_script=tmp_path / "bench.py",
        workdir=tmp_path,
        out_csv=pmc,
        python_executable=sys.executable,
        env={},
        timeout=30,
    )
    text = Path(str(pmc) + "_counter_collection.csv").read_text()
    assert "TCC_EA_RDREQ_sum,11" in text
    assert "TCC_EA0_RDREQ_sum,99" not in text
    assert "FETCH_SIZE,8" in text


def test_hung_rocprof_command_stops_at_the_profile_budget(tmp_path):
    script = tmp_path / "bench.py"
    script.write_text("print('hi')\n")
    bin_path = _fake_rocprof(tmp_path / "rocprofv3", "import time\ntime.sleep(30)\n")
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        profile_triton_kernel_rocm(
            benchmark_script=script,
            workdir=tmp_path,
            rocprof_bin=bin_path,
            timeout=1,
        )
    assert time.monotonic() - started < 10
    assert not (tmp_path / "rocprof_input_pass0_0.txt").exists()


def test_profile_budget_is_shared_by_every_rocprof_command(tmp_path, monkeypatch):
    script = tmp_path / "bench.py"
    script.write_text("print('hi')\n")
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3",
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('-o') + 1])\n"
        "if '--stats' not in args:\n"
        "    raise SystemExit(0)\n"
        "out.with_name(out.name + '_kernel_stats.csv').write_text(\n"
        "    'Name,Calls,TotalDurationNs,AverageNs,Percentage\\n'\n"
        "    'gemm,1,100000,100000,100\\n'\n"
        ")\n"
        "out.with_name(out.name + '_kernel_trace.csv').write_text(\n"
        "    'Kind,Kernel_Name,Start_Timestamp,End_Timestamp\\n'\n"
        "    'KERNEL_DISPATCH,gemm,0,100000\\n'\n"
        ")\n",
    )
    reads = {"n": 0}

    def monotonic():
        reads["n"] += 1
        # Deadline, then the stats command. The counter passes see a spent budget.
        if reads["n"] <= 2:
            return 1_000.0
        return 2_000.0

    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocprof_profiler.time.monotonic",
        monotonic,
    )
    with pytest.raises(subprocess.TimeoutExpired):
        profile_triton_kernel_rocm(
            benchmark_script=script,
            workdir=tmp_path,
            rocprof_bin=bin_path,
            timeout=600,
        )
    assert (tmp_path / "rocprof_output_stats.csv_kernel_stats.csv").is_file()
    assert not (tmp_path / "rocprof_input_pass0_0.txt").exists()


def test_counter_pass_does_not_start_after_the_budget(tmp_path):
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3", "import sys\nraise SystemExit(0)\n"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        _run_rocprofv3_pmc_passes(
            rocprof_bin=bin_path,
            benchmark_script=tmp_path / "bench.py",
            workdir=tmp_path,
            out_csv=tmp_path / "pmc.csv",
            python_executable=sys.executable,
            env={},
            timeout=30,
            deadline=time.monotonic() - 1,
        )
    assert not (tmp_path / "rocprof_input_pass0_0.txt").exists()


def test_rocprof_timeout_is_not_retried(tmp_path, monkeypatch):
    import logging

    from triton_kernel_agent.opt_worker_component.profiling.rocm_kernel_profiler import (
        ROCmKernelProfiler,
    )

    calls = {"n": 0}

    def boom(**_kwargs):
        calls["n"] += 1
        raise subprocess.TimeoutExpired("rocprofv3", 600)

    monkeypatch.setattr(
        "triton_kernel_agent.opt_worker_component.profiling.rocm_kernel_profiler.profile_triton_kernel_rocm",
        boom,
    )
    profiler = ROCmKernelProfiler(
        logger=logging.getLogger("rocprof-timeout"),
        artifacts_dir=tmp_path,
        logs_dir=tmp_path,
        rocprof_bin_path="/fake/rocprofv3",
    )
    result = profiler._profile_kernel_impl(
        wrapper_file=tmp_path / "wrap.py",
        kernel_file=tmp_path / "kernel.py",
        problem_file=tmp_path / "problem.py",
        round_num=1,
        max_retries=2,
    )
    assert result is None
    assert calls["n"] == 1


def test_rocprofv3_uses_long_output_format(tmp_path):
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3",
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if '-f' in args or '--output-format' not in args:\n"
        "    raise SystemExit(2)\n"
        "out = Path(args[args.index('-o') + 1])\n"
        "if '--stats' in args:\n"
        "    out.with_name(out.name + '_kernel_stats.csv').write_text(\n"
        "        'Name,Calls,TotalDurationNs,AverageNs,Percentage\\n'\n"
        "        'gemm,1,100000,100000,100\\n'\n"
        "    )\n"
        "    out.with_name(out.name + '_kernel_trace.csv').write_text(\n"
        "        'Kind,Kernel_Name,Start_Timestamp,End_Timestamp\\n'\n"
        "        'KERNEL_DISPATCH,gemm,0,100000\\n'\n"
        "    )\n"
        "elif '-i' in args:\n"
        "    text = Path(args[args.index('-i') + 1]).read_text()\n"
        "    if 'TCC_EA0_' in text:\n"
        "        raise SystemExit(0)\n"
        "    name = text.split()[1]\n"
        "    value = '4' if name == 'SQ_WAVES' else '1'\n"
        "    if 'TCC_EA_RDREQ_sum' in text:\n"
        "        name, value = 'TCC_EA_RDREQ_sum', '11'\n"
        "    elif 'TCC_EA_WRREQ_sum' in text:\n"
        "        name, value = 'TCC_EA_WRREQ_sum', '7'\n"
        "    out.with_name(out.name + '_counter_collection.csv').write_text(\n"
        "        f'Counter_Name,Counter_Value\\n{name},{value}\\n'\n"
        "    )\n"
        "else:\n"
        "    raise SystemExit(2)\n",
    )
    stats = tmp_path / "rocprof_v3_stats.csv"
    pmc = tmp_path / "rocprof_v3_pmc.csv"
    shared = {
        "rocprof_bin": bin_path,
        "benchmark_script": tmp_path / "bench.py",
        "workdir": tmp_path,
        "python_executable": sys.executable,
        "env": {},
        "timeout": 30,
    }
    _run_rocprof_stats(out_csv=stats, **shared)
    _run_rocprof_pmc(out_csv=pmc, **shared)
    metrics = _merge_rocprof_outputs(stats, pmc)
    assert metrics["duration_ms"] == pytest.approx(0.1)
    # The gfx942 EA names write nothing, so the gfx90a names are collected
    # instead.
    assert metrics["sq_waves"] == 4.0
    assert metrics["tcc_ea_rdreq"] == 11.0
    assert metrics["tcc_ea_wrreq"] == 7.0


def test_rocprofv3_retries_ea_counter_after_nonzero_exit(tmp_path):
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3",
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('-o') + 1])\n"
        "text = Path(args[args.index('-i') + 1]).read_text()\n"
        "if 'TCC_EA0_' in text:\n"
        "    raise SystemExit(1)\n"
        "name, value = 'SQ_WAVES', '1'\n"
        "if 'TCC_EA_RDREQ_sum' in text:\n"
        "    name, value = 'TCC_EA_RDREQ_sum', '11'\n"
        "elif 'TCC_EA_WRREQ_sum' in text:\n"
        "    name, value = 'TCC_EA_WRREQ_sum', '7'\n"
        "out.with_name(out.name + '_counter_collection.csv').write_text(\n"
        "    f'Counter_Name,Counter_Value\\n{name},{value}\\n'\n"
        ")\n",
    )
    pmc = tmp_path / "pmc.csv"
    _run_rocprofv3_pmc_passes(
        rocprof_bin=bin_path,
        benchmark_script=tmp_path / "bench.py",
        workdir=tmp_path,
        out_csv=pmc,
        python_executable=sys.executable,
        env={},
        timeout=30,
    )
    assert (tmp_path / "rocprof_input_pass2_1.txt").read_text() == (
        "pmc: TCC_EA_RDREQ_sum\n"
    )
    assert (tmp_path / "rocprof_input_pass3_1.txt").read_text() == (
        "pmc: TCC_EA_WRREQ_sum\n"
    )


_PROFILER_MODULE = (
    "triton_kernel_agent.opt_worker_component.profiling.rocm_kernel_profiler"
)


class _Semaphore:
    def __init__(self, acquired: bool) -> None:
        self.acquired = acquired
        self.timeouts: list[int] = []
        self.released = 0

    def acquire(self, timeout: int) -> bool:
        self.timeouts.append(timeout)
        return self.acquired

    def release(self) -> None:
        self.released += 1


def _rocm_profiler(tmp_path, monkeypatch, outcomes, semaphore=None):
    """A ROCmKernelProfiler whose rocprof runs return or raise ``outcomes`` in turn.

    Returns the profiler, the keyword arguments of each rocprof run, and the
    attempt numbers it backed off after.
    """
    from triton_kernel_agent.opt_worker_component.profiling.rocm_kernel_profiler import (
        ROCmKernelProfiler,
    )

    runs: list[dict] = []
    waits: list[int] = []

    def run(**kwargs):
        runs.append(kwargs)
        outcome = outcomes[len(runs) - 1]
        if isinstance(outcome, BaseException):
            raise outcome
        metrics_json = tmp_path / f"metrics_{len(runs)}.json"
        metrics_json.write_text(json.dumps(outcome))
        return metrics_json

    monkeypatch.setattr(f"{_PROFILER_MODULE}.profile_triton_kernel_rocm", run)
    profiler = ROCmKernelProfiler(
        logger=logging.getLogger("rocm-profiler-test"),
        artifacts_dir=tmp_path,
        logs_dir=tmp_path,
        rocprof_bin_path="/fake/rocprofv3",
        rocprof_timeout_seconds=123,
        profiling_semaphore=semaphore,
    )
    profiler._wait_with_backoff = waits.append  # type: ignore[method-assign]
    profiler.wrapper_factory = SimpleNamespace(  # type: ignore[assignment]
        create_rocprof_wrapper=lambda *_args: tmp_path / "wrap.py"
    )
    return profiler, runs, waits


def _profile(profiler, tmp_path, round_num=1, max_retries=2):
    return profiler.profile_kernel(
        tmp_path / "kernel.py", tmp_path / "problem.py", round_num, max_retries
    )


def test_profile_kernel_returns_and_saves_the_metrics(tmp_path, monkeypatch):
    profiler, runs, waits = _rocm_profiler(
        tmp_path, monkeypatch, [{"duration_ms": 1.5}]
    )
    result = _profile(profiler, tmp_path, round_num=3)

    assert result.metrics == {"duration_ms": 1.5}
    assert result.metadata.round_num == 3
    assert result.metadata.rocprof_bin == "/fake/rocprofv3"
    assert waits == []
    assert len(runs) == 1
    assert runs[0]["out_prefix"] == "rocprof_round_3"
    assert runs[0]["rocprof_bin"] == "/fake/rocprofv3"
    assert runs[0]["timeout"] == 123
    saved = json.loads((tmp_path / "round003_rocprof_metrics.json").read_text())
    assert saved["metrics"] == {"duration_ms": 1.5}


def test_unexpected_profiling_error_is_retried_after_a_backoff(tmp_path, monkeypatch):
    profiler, runs, waits = _rocm_profiler(
        tmp_path, monkeypatch, [RuntimeError("boom"), {"duration_ms": 1.0}]
    )
    result = _profile(profiler, tmp_path)

    assert result.metrics == {"duration_ms": 1.0}
    assert len(runs) == 2
    assert waits == [1]


def test_profiling_gives_up_after_the_last_attempt_without_waiting(
    tmp_path, monkeypatch
):
    profiler, runs, waits = _rocm_profiler(
        tmp_path, monkeypatch, [RuntimeError("one"), RuntimeError("two")]
    )

    assert _profile(profiler, tmp_path, max_retries=2) is None
    assert len(runs) == 2
    assert waits == [1]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(RuntimeError("rocprofv3 died with signal 11"), id="signal"),
        pytest.param(RuntimeError("Segfault in rocprofv3"), id="segfault"),
        pytest.param(RuntimeError("terminated by SIGSEGV"), id="sigsegv"),
        pytest.param(FileNotFoundError("rocprofv3 not found"), id="not-found"),
    ],
)
def test_crash_or_missing_binary_is_not_retried(tmp_path, monkeypatch, error):
    profiler, runs, waits = _rocm_profiler(tmp_path, monkeypatch, [error])

    assert _profile(profiler, tmp_path, max_retries=3) is None
    assert len(runs) == 1
    assert waits == []


def test_backoff_doubles_with_each_attempt(tmp_path, monkeypatch):
    from triton_kernel_agent.opt_worker_component.profiling.rocm_kernel_profiler import (
        ROCmKernelProfiler,
    )

    sleeps: list[float] = []
    monkeypatch.setattr(f"{_PROFILER_MODULE}.time.sleep", sleeps.append)
    profiler = ROCmKernelProfiler(
        logger=logging.getLogger("rocm-profiler-test"),
        artifacts_dir=tmp_path,
        logs_dir=tmp_path,
    )
    for attempt in (1, 2, 3):
        profiler._wait_with_backoff(attempt)

    assert sleeps == [2, 4, 8]


def test_profiling_is_skipped_when_the_semaphore_is_never_acquired(
    tmp_path, monkeypatch
):
    from triton_kernel_agent.opt_worker_component.profiling.rocm_kernel_profiler import (
        DEFAULT_SEMAPHORE_TIMEOUT_SECONDS,
    )

    semaphore = _Semaphore(acquired=False)
    profiler, runs, _waits = _rocm_profiler(
        tmp_path, monkeypatch, [{"duration_ms": 1.0}], semaphore
    )

    assert _profile(profiler, tmp_path) is None
    assert runs == []
    assert semaphore.timeouts == [DEFAULT_SEMAPHORE_TIMEOUT_SECONDS]
    assert semaphore.released == 0


@pytest.mark.parametrize(
    "outcome",
    [
        pytest.param({"duration_ms": 1.0}, id="success"),
        pytest.param(FileNotFoundError("rocprofv3 not found"), id="failure"),
    ],
)
def test_acquired_semaphore_is_released_after_profiling(tmp_path, monkeypatch, outcome):
    semaphore = _Semaphore(acquired=True)
    profiler, _runs, _waits = _rocm_profiler(
        tmp_path, monkeypatch, [outcome], semaphore
    )

    _profile(profiler, tmp_path)

    assert semaphore.released == 1
