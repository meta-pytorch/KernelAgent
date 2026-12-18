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

"""ROCm platform wiring that must hold without an AMD GPU."""

import logging
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import ROCmRooflineAnalyzer
from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
    OptimizationOrchestrator,
    profiler_is_rocm,
    should_disable_profiling,
    should_profile_final_kernel,
)
from triton_kernel_agent.platform.registry import registry
from triton_kernel_agent.platform.rocm import ROCmKernelProfilerWrapper
from rocm_helpers import _clear_visible_cus_cache  # noqa: F401


_ROCM_COMPONENTS = (
    "verifier",
    "benchmarker",
    "worker_runner",
    "specs_provider",
    "profiler",
    "roofline_analyzer",
    "bottleneck_analyzer",
    "rag_prescriber",
)


def test_registry_lists_rocm_for_every_component():
    for component in _ROCM_COMPONENTS:
        assert "rocm" in registry.list_implementations(component)


def test_registry_profiler_is_the_wrapper():
    profiler = registry.create("profiler", "rocm")
    assert isinstance(profiler, ROCmKernelProfilerWrapper)
    assert profiler.platform == "rocm"
    assert profiler_is_rocm(profiler)
    assert profiler_is_rocm(SimpleNamespace(platform="cuda")) is False


def test_ncu_bin_path_is_accepted_as_rocprof_binary():
    profiler = ROCmKernelProfilerWrapper(ncu_bin_path="/opt/rocm/bin/rocprofv3")
    assert profiler._rocprof_bin_path == "/opt/rocm/bin/rocprofv3"
    explicit = ROCmKernelProfilerWrapper(
        rocprof_bin_path="/usr/bin/rocprof",
        ncu_bin_path="/usr/bin/ncu",
    )
    assert explicit._rocprof_bin_path == "/usr/bin/rocprof"


def test_synthetic_mode_is_rocm_only():
    rocm = SimpleNamespace(platform="rocm")
    cuda = SimpleNamespace(platform="nvidia")
    assert should_disable_profiling(rocm, profiling_available=False)
    assert should_disable_profiling(rocm, profiling_available=True) is False
    assert should_disable_profiling(cuda, profiling_available=False) is False


def test_failed_rocm_baseline_disables_profiling(tmp_path):
    import logging

    problem = tmp_path / "problem.py"
    problem.write_text("def problem():\n    return 1\n")
    calls = {"n": 0}

    def profile_kernel(*_args, **_kwargs):
        calls["n"] += 1

    def run(platform: str) -> int:
        calls["n"] = 0
        orchestrator = OptimizationOrchestrator(
            profiler=SimpleNamespace(platform=platform, profile_kernel=profile_kernel),
            benchmarker=SimpleNamespace(),
            bottleneck_analyzer=SimpleNamespace(),
            verification_worker=SimpleNamespace(),
            prompt_manager=SimpleNamespace(
                render_kernel_optimization_prompt=lambda **_kwargs: "prompt"
            ),
            provider=SimpleNamespace(),
            model="m",
            high_reasoning_effort=False,
            kernel_file=tmp_path / "kernel.py",
            gpu_specs={},
            pytorch_baseline_time=1.0,
            artifact_dir=tmp_path,
            output_dir=tmp_path,
            logger=logging.getLogger(f"baseline-{platform}"),
            roofline_analyzer=SimpleNamespace(reset_history=lambda: None),
        )
        orchestrator._generate_optimized_kernel = lambda *_a, **_k: None  # type: ignore[method-assign]
        orchestrator._finalize_results = lambda *_a, **_k: (False, "", {})  # type: ignore[method-assign]
        orchestrator.optimize_kernel(
            "def kernel_function():\n    return 1\n",
            problem,
            ["def test():\n    pass\n"],
            known_kernel_time=1.0,
            max_opt_rounds=1,
        )
        return calls["n"]

    assert run("rocm") == 1
    assert run("nvidia") == 2


def test_strategy_all_skips_vendor_configs():
    from examples.run_opt_manager import _all_strategies, _discover_strategies

    discovered = _discover_strategies()
    selected = _all_strategies()
    assert "beam_search" in selected
    assert "greedy" in selected
    assert "amd" not in selected
    assert "nvidia" not in selected
    assert "amd" in discovered
    assert "nvidia" in discovered


def test_yaml_platform_kwargs_select_rocprof_binary(tmp_path, monkeypatch):
    gpu_name = "AMD Instinct MI300X"
    rocprof_bin_path = "/path/to/rocprofv3"
    monkeypatch.setattr(
        "triton_kernel_agent.opt_manager._select_gpus",
        lambda requested=None: ("rocm", [0]),
    )
    monkeypatch.setattr(
        "triton_kernel_agent.opt_worker.get_model_provider",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm.ROCmAcceleratorSpecsProvider.get_specs",
        lambda _self, device_name=None: {"name": device_name},
    )
    cfg = tmp_path / "amd.yaml"
    cfg.write_text(
        f"""\
strategy: greedy
num_workers: 1
gpu_name: {gpu_name}
target_platform: rocm
platform:
  verifier: noop
  benchmarker: noop
  worker_runner: noop
  profiler: rocm
  specs_provider: rocm
platform_kwargs:
  rocprof_bin_path: {rocprof_bin_path}
"""
    )
    from triton_kernel_agent.opt_manager import OptimizationManager
    from triton_kernel_agent.opt_worker import OptimizationWorker

    manager = OptimizationManager(
        config=str(cfg),
        log_dir=tmp_path / "logs",
        gpu_ids=[0],
    )
    assert manager.worker_kwargs["gpu_name"] == gpu_name
    assert manager._mgr_profiler._rocprof_bin_path == rocprof_bin_path

    # OptimizationWorker always constructs Benchmark, and that module imports
    # torch. CI does not install torch, so stand in for the class.
    benchmark_mod = ModuleType(
        "triton_kernel_agent.opt_worker_component.benchmarking.benchmark"
    )

    class _Benchmark:
        def __init__(self, *_args, **_kwargs):
            pass

    benchmark_mod.Benchmark = _Benchmark
    monkeypatch.setitem(
        sys.modules,
        "triton_kernel_agent.opt_worker_component.benchmarking.benchmark",
        benchmark_mod,
    )

    worker = OptimizationWorker(
        worker_id=0,
        workdir=tmp_path / "worker",
        log_dir=tmp_path / "worker-logs",
        **manager.worker_kwargs,
    )
    assert worker.gpu_name == gpu_name
    assert worker.profiler._rocprof_bin_path == rocprof_bin_path


def test_rocm_worker_process_pins_and_forces_target_platform(monkeypatch, tmp_path):
    from triton_kernel_agent.platform.worker_runner import rocm_worker_process

    constructed: dict = {}

    class FakeWorker:
        def __init__(self, **kwargs):
            constructed.update(kwargs)

        def optimize_kernel(self, **kwargs):
            return True, "kernel", {"best_time_ms": 1.0}

    monkeypatch.setattr("triton_kernel_agent.opt_worker.OptimizationWorker", FakeWorker)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,0")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    shared = {"target_platform": "cuda"}
    problem = tmp_path / "problem.py"
    problem.write_text("def ref():\n    return 0\n")
    workdir = tmp_path / "work"
    queued: list = []

    rocm_worker_process(
        0,
        "def kernel():\n    return 0\n",
        1.0,
        "parent",
        problem,
        [],
        workdir,
        workdir / "logs",
        SimpleNamespace(put=queued.append),
        None,
        None,
        1.0,
        0,
        "model",
        False,
        None,
        shared,
        [],
        [],
        None,
        3,
    )

    assert shared["target_platform"] == "cuda"
    assert constructed["target_platform"] == "rocm"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert "ROCR_VISIBLE_DEVICES" not in os.environ
    assert os.environ["HIP_VISIBLE_DEVICES"] == "3"
    assert queued and queued[0]["success"] is True


def test_baseline_specs_come_from_detection(tmp_path, monkeypatch):
    import logging

    from triton_kernel_agent.opt_manager import (
        OptimizationManager,
        _specs_for_baseline,
    )

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm.detect_amd_gpu_name",
        lambda: "AMD Instinct MI350X",
    )
    detected = _specs_for_baseline(None, rocm=True)
    assert detected is not None
    assert detected["name"] == "AMD Instinct MI350X"

    class MemoryOnlyProfiler:
        def profile_kernel(self, kernel_file, problem_file, round_num):
            return SimpleNamespace(
                metrics={
                    "valu_utilization_pct": 20.0,
                    "memory_bound_pct": 80.0,
                }
            )

    messages: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    logger = logging.getLogger("baseline-specs-test")
    handler = _Capture()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    manager = SimpleNamespace(
        worker_kwargs={"target_platform": "rocm"},
        _hide_caller_cuda_mask=True,
        log_dir=tmp_path,
        _baseline_profile_cache={},
        logger=logger,
        _mgr_profiler=MemoryOnlyProfiler(),
        _mgr_roofline=ROCmRooflineAnalyzer(),
    )
    parent = SimpleNamespace(
        program_id="parent", kernel_code="def kernel():\n    pass\n"
    )
    try:
        OptimizationManager._populate_baseline_cache_uncached(
            manager, [{"parent": parent}], tmp_path / "problem.py", 1
        )
    finally:
        logger.removeHandler(handler)
    assert manager._baseline_profile_cache["parent"]["bottleneck"] == "unknown"
    assert any("SOL not measured" in message for message in messages)
    assert not any("0.0% SOL" in message for message in messages)


def test_unknown_device_id_stops_baseline_cache(tmp_path, monkeypatch):
    import logging

    from triton_kernel_agent.opt_manager import OptimizationManager
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(
        rocm,
        "_run_amd_smi",
        lambda args: "GPU: 0\n    DEVICE_ID: 0x738e\n",
    )
    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )

    class Profiler:
        def profile_kernel(self, kernel_file, problem_file, round_num):
            return SimpleNamespace(
                metrics={"fetch_size_kb": 4194304, "duration_ms": 2.4}
            )

    manager = SimpleNamespace(
        worker_kwargs={"target_platform": "rocm"},
        _hide_caller_cuda_mask=False,
        log_dir=tmp_path,
        _baseline_profile_cache={},
        logger=logging.getLogger("unknown-device-test"),
        _mgr_profiler=Profiler(),
        _mgr_roofline=ROCmRooflineAnalyzer(),
    )
    parent = SimpleNamespace(
        program_id="parent", kernel_code="def kernel():\n    pass\n"
    )
    with pytest.raises(ValueError, match="0x738e"):
        OptimizationManager._populate_baseline_cache_uncached(
            manager, [{"parent": parent}], tmp_path / "problem.py", 1
        )
    assert manager._baseline_profile_cache == {}


def test_pin_rocm_worker_unsets_cuda_visible_devices(monkeypatch):
    from triton_kernel_agent.platform.rocm import _pin_rocm_visible_devices

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,0")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    _pin_rocm_visible_devices(2)
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert "ROCR_VISIBLE_DEVICES" not in os.environ
    assert os.environ["HIP_VISIBLE_DEVICES"] == "2"


def test_vendor_runners_share_the_process_pool(tmp_path):
    import logging

    from triton_kernel_agent.platform.nvidia import NvidiaWorkerRunner
    from triton_kernel_agent.platform.rocm import ROCmWorkerRunner
    from triton_kernel_agent.platform.worker_runner import (
        nvidia_worker_process,
        rocm_worker_process,
    )

    def runner(cls):
        return cls(
            log_dir=tmp_path,
            logger=logging.getLogger("worker-target"),
            benchmark_lock=None,
            profiling_semaphore=None,
            openai_model="model",
            high_reasoning_effort=False,
            bottleneck_override=None,
            worker_kwargs={},
        )

    assert runner(ROCmWorkerRunner).worker_target is rocm_worker_process
    assert runner(NvidiaWorkerRunner).worker_target is nvidia_worker_process


def test_final_profile_runs_on_nvidia_when_sol_profile_failed():
    nvidia = SimpleNamespace(platform="nvidia")
    rocm = SimpleNamespace(platform="rocm")
    assert should_profile_final_kernel(nvidia, 1, True)
    assert should_profile_final_kernel(rocm, 1, True)
    assert should_profile_final_kernel(rocm, 1, False) is False
    assert should_profile_final_kernel(nvidia, 0, True) is False


def _stub_module(monkeypatch, name: str, **attrs) -> ModuleType:
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.mark.parametrize("success", [True, False])
def test_verifier_runs_one_unrefined_rocm_verification(
    tmp_path, monkeypatch, caplog, success
):
    from triton_kernel_agent.platform.rocm import ROCmVerifier

    seen: dict = {}

    class FakeWorker:
        def __init__(self, **kwargs):
            seen["init"] = kwargs

        def verify_with_refinement(self, **kwargs):
            seen["verify"] = kwargs
            return success, "kernel", "E" * 500

    _stub_module(
        monkeypatch, "triton_kernel_agent.worker", VerificationWorker=FakeWorker
    )
    problem = tmp_path / "problem.py"
    problem.write_text("def problem():\n    return 1\n")
    verifier = ROCmVerifier(tmp_path / "logs", logging.getLogger("rocm-verifier"))

    with caplog.at_level("INFO", logger="rocm-verifier"):
        assert verifier.verify("kernel", problem, ["test"]) is success

    verify_dir = tmp_path / "logs" / "initial_verify"
    assert (verify_dir / "problem.py").read_text() == problem.read_text()
    assert seen["init"]["target_platform"] == "rocm"
    assert seen["init"]["worker_id"] == -1
    assert seen["init"]["workdir"] == verify_dir
    assert seen["verify"]["test_code"] == ["test"]
    assert seen["verify"]["problem_description"] == problem.read_text()
    assert seen["verify"]["max_refine_attempts"] == 0
    if success:
        assert "passed correctness verification" in caplog.text
    else:
        assert "failed correctness verification: " + "E" * 200 in caplog.text
        assert "E" * 201 not in caplog.text


def _stub_benchmark(monkeypatch, results: dict):
    built: list[dict] = []
    kernel_sources: list[str] = []

    class FakeBenchmark:
        def __init__(self, **kwargs):
            built.append(kwargs)

        def benchmark_kernel(self, kernel_file, problem_file):
            kernel_sources.append(kernel_file.read_text(encoding="utf-8"))
            return results["kernel"]

        def benchmark_pytorch(self, problem_file):
            return results["reference"]

        def benchmark_pytorch_compile(self, problem_file):
            return results["compiled"]

    _stub_module(
        monkeypatch,
        "triton_kernel_agent.opt_worker_component.benchmarking.benchmark",
        Benchmark=FakeBenchmark,
    )
    return built, kernel_sources


def test_benchmarker_times_the_kernel_it_writes_to_artifacts(tmp_path, monkeypatch):
    from triton_kernel_agent.platform.rocm import ROCmBenchmarker

    results = {"kernel": {"time_ms": 2.5}, "reference": {}, "compiled": {}}
    built, sources = _stub_benchmark(monkeypatch, results)
    lock = object()
    benchmarker = ROCmBenchmarker(
        tmp_path, logging.getLogger("rocm-bench"), lock, warmup=3, repeat=7
    )

    assert (
        benchmarker.benchmark_kernel("def k():\n    pass\n", tmp_path / "p.py") == 2.5
    )

    assert sources == ["def k():\n    pass\n"]
    assert (tmp_path / "artifacts" / "initial_kernel.py").is_file()
    assert built[0]["warmup"] == 3
    assert built[0]["repeat"] == 7
    assert built[0]["worker_id"] == -1
    assert built[0]["benchmark_lock"] is lock

    results["kernel"] = {}
    assert benchmarker.benchmark_kernel("", tmp_path / "p.py") == float("inf")


@pytest.mark.parametrize(
    "method, key",
    [
        ("benchmark_reference", "reference"),
        ("benchmark_reference_compiled", "compiled"),
    ],
)
def test_benchmarker_reference_times_and_failures(tmp_path, monkeypatch, method, key):
    from triton_kernel_agent.platform.rocm import ROCmBenchmarker

    results = {
        "kernel": {},
        "reference": {"time_ms": 4.0},
        "compiled": {"time_ms": 3.0},
    }
    _stub_benchmark(monkeypatch, results)
    benchmarker = ROCmBenchmarker(tmp_path, logging.getLogger("rocm-bench"), None)

    assert getattr(benchmarker, method)(tmp_path / "p.py") == results[key]["time_ms"]

    results[key] = {}
    assert getattr(benchmarker, method)(tmp_path / "p.py") == float("inf")


def _stub_bottleneck_analyzer(monkeypatch) -> dict:
    built: dict = {}

    class FakeAnalyzer:
        def __init__(self, **kwargs):
            built.update(kwargs)

        def analyze(self, *args):
            built["analyze_args"] = args
            return ["bottleneck"]

    _stub_module(
        monkeypatch,
        "triton_kernel_agent.opt_worker_component.prescribing.bottleneck_analyzer",
        BottleneckAnalyzer=FakeAnalyzer,
    )
    _stub_module(
        monkeypatch,
        "utils.providers",
        get_model_provider=lambda model: f"provider:{model}",
    )
    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm.fit_specs_to_visible_gpu",
        lambda specs: {**specs, "fitted": True},
    )
    return built


def test_bottleneck_analyzer_gets_fitted_specs_and_forwards_the_analysis(monkeypatch):
    from triton_kernel_agent.platform.rocm import ROCmBottleneckAnalyzer

    built = _stub_bottleneck_analyzer(monkeypatch)
    analyzer = ROCmBottleneckAnalyzer(
        gpu_name="AMD Instinct MI300X", openai_model="model-x", num_bottlenecks=0
    )

    assert analyzer.analyze("kernel", {"m": 1}, 2, None) == ["bottleneck"]

    assert built["gpu_specs"]["name"] == "AMD Instinct MI300X"
    assert built["gpu_specs"]["fitted"] is True
    assert built["provider"] == "provider:model-x"
    assert built["model"] == "model-x"
    assert built["num_bottlenecks"] == 1
    assert built["analyze_args"] == ("kernel", {"m": 1}, 2, None)


def test_bottleneck_analyzer_detects_the_gpu_when_no_name_is_given(monkeypatch):
    from triton_kernel_agent.platform.rocm import ROCmBottleneckAnalyzer

    built = _stub_bottleneck_analyzer(monkeypatch)
    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm.detect_amd_gpu_name",
        lambda: "AMD Instinct MI350X",
    )

    ROCmBottleneckAnalyzer().analyze("kernel", {})

    assert built["gpu_specs"]["name"] == "AMD Instinct MI350X"


def test_bottleneck_analyzer_needs_a_gpu_name(monkeypatch):
    from triton_kernel_agent.platform.rocm import ROCmBottleneckAnalyzer

    _stub_bottleneck_analyzer(monkeypatch)
    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm.detect_amd_gpu_name", lambda: None
    )

    with pytest.raises(ValueError, match="gpu_name is required"):
        ROCmBottleneckAnalyzer().analyze("kernel", {})


def test_bottleneck_analyzer_runs_without_specs_for_an_unknown_gpu(monkeypatch):
    from triton_kernel_agent.platform.rocm import ROCmBottleneckAnalyzer

    built = _stub_bottleneck_analyzer(monkeypatch)

    ROCmBottleneckAnalyzer(gpu_name="AMD Instinct MI999").analyze("kernel", {})

    assert built["gpu_specs"] is None


@pytest.mark.parametrize("database", [None, Path("/data/rag")])
def test_rag_prescriber_builds_one_delegate_and_forwards_calls(monkeypatch, database):
    from triton_kernel_agent.platform.rocm import ROCmRAGPrescriber

    built: list[dict] = []

    class FakeRAG:
        def __init__(self, **kwargs):
            built.append(kwargs)

        def retrieve(self, query):
            return query.upper(), "extra"

        def build_context(self, opt_node, **kwargs):
            return f"{opt_node}:{sorted(kwargs)}"

    _stub_module(
        monkeypatch,
        "triton_kernel_agent.opt_worker_component.prescribing.RAG_based_prescriber",
        RAGPrescriber=FakeRAG,
    )
    prescriber = ROCmRAGPrescriber(database_path=database)

    assert prescriber.retrieve("q") == ("Q", "extra")
    assert prescriber.build_context("node", top_k=3) == "node:['top_k']"

    assert len(built) == 1
    assert built[0].get("database_path") == database
    assert ("database_path" in built[0]) is (database is not None)


@pytest.mark.parametrize("timeout", [None, 900])
def test_profiler_wrapper_builds_one_delegate_and_forwards_retries(
    tmp_path, monkeypatch, timeout
):
    built: list[dict] = []
    profiled: list[tuple] = []

    class FakeProfiler:
        def __init__(self, **kwargs):
            built.append(kwargs)

        def profile_kernel(self, kernel_file, problem_file, round_num, max_retries):
            profiled.append((round_num, max_retries))
            return "results"

    monkeypatch.setattr(
        "triton_kernel_agent.opt_worker_component.profiling.rocm_kernel_profiler."
        "ROCmKernelProfiler",
        FakeProfiler,
    )
    semaphore = object()
    wrapper = ROCmKernelProfilerWrapper(
        log_dir=tmp_path,
        rocprof_bin_path="/fake/rocprofv3",
        rocprof_timeout_seconds=timeout,
        profiling_semaphore=semaphore,
    )

    assert wrapper.profile_kernel(Path("k.py"), Path("p.py"), 1) == "results"
    wrapper.profile_kernel(Path("k.py"), Path("p.py"), 2, max_retries=5)

    assert profiled == [(1, 2), (2, 5)]
    assert len(built) == 1
    assert built[0]["artifacts_dir"] == tmp_path / "artifacts"
    assert (tmp_path / "artifacts").is_dir()
    assert built[0]["logs_dir"] == tmp_path
    assert built[0]["rocprof_bin_path"] == "/fake/rocprofv3"
    assert built[0]["profiling_semaphore"] is semaphore
    assert ("rocprof_timeout_seconds" in built[0]) is (timeout is not None)
    assert built[0].get("rocprof_timeout_seconds") == timeout
