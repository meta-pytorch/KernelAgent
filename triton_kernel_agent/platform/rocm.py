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

"""AMD ROCm / HIP implementations of platform interfaces.

These wrap the ROCm-specific code (rocprof profiling, AMD GPU specs,
ROCm roofline analysis) behind the same abstract interfaces used by the
NVIDIA CUDA path in ``triton_kernel_agent/platform/nvidia.py``.

ROCm-specific notes
-------------------
- ``torch.cuda`` works on ROCm via the HIP compatibility layer, so CUDA
  event timing, ``torch.cuda.synchronize()``, etc. all work unchanged.
- Profiling uses ``rocprof`` instead of NVIDIA NCU.
- GPU names come from ``amd-smi``, not torch. Workers are forked after HIP
  is already initialized, and a forked child cannot re-initialize it.
- Wavefront size is 64 (vs 32 for NVIDIA warps).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, NamedTuple

from kernel_perf_agent.kernel_opt.profiler.rocm_tools import find_rocm_tool
from triton_kernel_agent.platform.interfaces import (
    AcceleratorSpecsProvider,
    BottleneckAnalyzerBase,
    KernelBenchmarker,
    KernelProfilerBase,
    KernelVerifier,
    RAGPrescriberBase,
    RooflineAnalyzerBase,
)
from triton_kernel_agent.platform.worker_runner import ROCmWorkerRunner  # noqa: F401

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# GPU name detection helper
# ---------------------------------------------------------------------------


def detect_amd_gpu_name() -> str | None:
    """Name of the first visible HIP device, from its PCI device id.

    Does not import torch. The manager initializes HIP before it forks
    workers, and a forked child cannot re-initialize HIP.

    The device id selects the row. A device id with no row raises
    ``ValueError`` and names the specs database. No device id returns
    ``None``. ``MARKET_NAME`` and ``TARGET_GRAPHICS_VERSION`` are not read.

    Returns:
        GPU name string. ``None`` when no AMD GPU is visible, or when
        ``amd-smi`` is missing, fails, or prints no device id. Other
        exceptions propagate.
    """
    found = _visible_asic_or_none()
    if found is None:
        return None
    asic, listed, hip_id = found
    chip = _amd_smi_device_id(listed, asic, hip_id)
    if chip is None:
        return None
    revision = _amd_smi_revision(listed, asic, hip_id)
    sku = _sku_for_chip(chip, _amd_smi_cu_count(listed, asic, hip_id), revision)
    if sku is None:
        shown = f"0x{chip:04x}"
        if revision is not None:
            shown += f" revision 0x{revision:02x}"
        raise ValueError(
            f"Unknown AMD device id {shown}. Add a row to "
            "kernel_perf_agent/kernel_opt/diagnose_prompt/gpu_specs_database.py "
            "and map the id to that row's name in _CHIP_ID_TO_SKU in "
            "triton_kernel_agent/platform/rocm.py, or in _CHIP_AND_REVISION_TO_SKU "
            "when the id is shared between products."
        )
    return sku


# libdrm data/amdgpu.ids, limited to products that have a spec row.
# 0x740C is shared by MI250 and MI250X. It maps to MI250 here, and
# _sku_for_chip picks MI250X when the device reports that board's CU count.
# Virtual function ids map to their parent SKU. fit_specs_to_visible_gpu
# adjusts the row to the CU count the guest actually sees.
_CHIP_ID_TO_SKU = {
    0x738C: "AMD Instinct MI100",
    0x7408: "AMD Instinct MI250X",
    0x740C: "AMD Instinct MI250",
    0x740F: "AMD Instinct MI210",
    0x7410: "AMD Instinct MI210",
    0x74A0: "AMD Instinct MI300A",
    0x74A1: "AMD Instinct MI300X",
    0x74A5: "AMD Instinct MI325X",
    0x74A9: "AMD Instinct MI300X",
    0x74B5: "AMD Instinct MI300X",
    0x74B9: "AMD Instinct MI325X",
    0x74BD: "AMD Instinct MI300X",
    0x75A0: "AMD Instinct MI350X",
    0x75A3: "AMD Instinct MI355X",
    0x75B0: "AMD Instinct MI350X",
    0x75B3: "AMD Instinct MI355X",
}

_CHIP_AND_CUS_TO_SKU = {(0x740C, 110): "AMD Instinct MI250X"}

# 0x74A2 and 0x74B6 are MI308X at revision 0x00 and MI300X at revision 0xA1.
# MI308X has no spec row, so revision 0x00 is left unmapped on purpose.
_CHIP_AND_REVISION_TO_SKU = {
    (0x74A2, 0xA1): "AMD Instinct MI300X",
    (0x74B6, 0xA1): "AMD Instinct MI300X",
}


def _sku_for_chip(
    chip: int, cu_count: int | None, revision: int | None = None
) -> str | None:
    """Spec row name for a device id, refined by CU count or revision if shared."""
    return (
        _CHIP_AND_CUS_TO_SKU.get((chip, cu_count))
        or _CHIP_AND_REVISION_TO_SKU.get((chip, revision))
        or _CHIP_ID_TO_SKU.get(chip)
    )


def _parse_amd_smi_gpu_ids(text: str) -> list[int]:
    """HIP ordinals from ``amd-smi list``. Prefer ``HIP_ID`` over the tool index."""
    hip_ids = [int(match) for match in re.findall(r"(?m)^\s*HIP_ID:\s*(\d+)\s*$", text)]
    if hip_ids:
        return hip_ids
    return [int(match) for match in re.findall(r"(?m)^GPU:\s*(\d+)\s*$", text)]


def _parse_amd_smi_hip_index(text: str) -> dict[int, int]:
    """Map ``HIP_ID`` to the ``amd-smi`` GPU index."""
    index = None
    mapping: dict[int, int] = {}
    for line in text.splitlines():
        gpu = re.match(r"^GPU:\s*(\d+)\s*$", line)
        if gpu:
            index = int(gpu.group(1))
            continue
        hip = re.match(r"^\s*HIP_ID:\s*(\d+)\s*$", line)
        if hip is not None and index is not None:
            mapping[int(hip.group(1))] = index
    return mapping


def _parse_amd_smi_field(text: str, field: str, base: int) -> dict[int, int]:
    """Map an ``amd-smi`` GPU index to an integer field."""
    index = None
    parsed: dict[int, int] = {}
    for line in text.splitlines():
        gpu = re.match(r"^GPU:\s*(\d+)\s*$", line)
        if gpu:
            index = int(gpu.group(1))
            continue
        value = re.search(rf"\b{field}:\s*(?:0x)?([0-9a-fA-F]+)\b", line)
        if value and index is not None:
            parsed[index] = int(value.group(1), base)
    return parsed


def _parse_amd_smi_device_ids(text: str) -> dict[int, int]:
    """Map an ``amd-smi`` GPU index to its ``DEVICE_ID``."""
    return _parse_amd_smi_field(text, "DEVICE_ID", 16)


def _amd_smi_device_id(list_text: str, asic_text: str, hip_id: int) -> int | None:
    """``DEVICE_ID`` of the GPU torch exposes as ``hip_id``."""
    index = _parse_amd_smi_hip_index(list_text).get(hip_id, hip_id)
    return _parse_amd_smi_device_ids(asic_text).get(index)


def _amd_smi_cu_count(list_text: str, asic_text: str, hip_id: int) -> int | None:
    """``NUM_COMPUTE_UNITS`` of the GPU torch exposes as ``hip_id``."""
    index = _parse_amd_smi_hip_index(list_text).get(hip_id, hip_id)
    return _parse_amd_smi_field(asic_text, "NUM_COMPUTE_UNITS", 10).get(index)


def _amd_smi_revision(list_text: str, asic_text: str, hip_id: int) -> int | None:
    """``REV_ID`` of the GPU torch exposes as ``hip_id``."""
    index = _parse_amd_smi_hip_index(list_text).get(hip_id, hip_id)
    return _parse_amd_smi_field(asic_text, "REV_ID", 16).get(index)


def _find_amd_smi() -> str | None:
    """Find ``amd-smi`` with the same search order as ``rocprofv3``."""
    return find_rocm_tool("amd-smi")


def _run_amd_smi(args: list[str]) -> str | None:
    binary = _find_amd_smi()
    if not binary:
        return None
    try:
        out = subprocess.run(
            [binary, *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0 or not out.stdout:
        return None
    return out.stdout


def _visibility_indexes(name: str) -> list[int] | None:
    """Integer indexes from a visibility variable, or None when it is unset.

    An empty value is a mask that selects nothing. Non-integer tokens are
    skipped. The caller decides which list those indexes address.
    """
    raw = os.environ.get(name)
    if raw is None:
        return None
    indexes: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if part.isdigit():
            indexes.append(int(part))
    return indexes


def visible_hip_ids(
    hip_ids: list[int], cuda_mask: list[int] | None = None
) -> list[int]:
    """HIP ids that remain after the ROCm visibility masks.

    Index ``i`` is the device whose ``HIP_ID`` is ``i``. ``ROCR_VISIBLE_DEVICES``
    selects from that full list, in the order written. ``HIP_VISIBLE_DEVICES``
    then indexes the ROCR result. With ``ROCR_VISIBLE_DEVICES`` unset, it
    indexes the full list. With neither variable set, ``hip_ids`` is returned
    in the order ``amd-smi`` printed them. ``cuda_mask`` replaces both
    variables with a list that indexes the full list, for a host where
    ``CUDA_VISIBLE_DEVICES`` is the only mask.
    """
    rocr = _visibility_indexes("ROCR_VISIBLE_DEVICES")
    hip = _visibility_indexes("HIP_VISIBLE_DEVICES")
    if cuda_mask is not None:
        rocr, hip = None, cuda_mask
    if rocr is None and hip is None:
        return list(hip_ids)

    present = set(hip_ids)
    # Slot i is HIP id i. A missing id is a hole, so index 0 is not "the
    # first id amd-smi printed".
    full: list[int | None] = [None] * (max(present) + 1 if present else 0)
    for hip_id in present:
        full[hip_id] = hip_id

    def choose(indexes: list[int], items: list[int | None]) -> list[int]:
        chosen: list[int] = []
        for index in indexes:
            if index < 0 or index >= len(items):
                continue
            item = items[index]
            if item is None or item in chosen:
                continue
            chosen.append(item)
        return chosen

    if rocr is None:
        return choose(hip or [], full)
    rocr_items: list[int | None] = list(choose(rocr, full))
    if hip is None:
        return [item for item in rocr_items if item is not None]
    return choose(hip, rocr_items)


def _pin_rocm_visible_devices(gpu_id: int) -> None:
    """Show one HIP device inside a ROCm worker.

    ``CUDA_VISIBLE_DEVICES`` is removed, not set to an empty string. An empty
    value is still a device list and conflicts with the ROCm lists.
    ``ROCR_VISIBLE_DEVICES`` is removed so ``HIP_VISIBLE_DEVICES`` indexes the
    full device list. ``gpu_id`` is that full-list index.
    """
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.environ.pop("ROCR_VISIBLE_DEVICES", None)
    os.environ["HIP_VISIBLE_DEVICES"] = str(gpu_id)


def _visible_hip_listing() -> tuple[str, int]:
    """``amd-smi`` text and the first HIP id from that same text.

    ``list -e`` is used when it contains ids. Otherwise ``list`` is used.
    A mask that selects nothing, or a listing with no ids, raises.
    ``CUDA_VISIBLE_DEVICES`` is not a HIP id.
    """
    for args in (["list", "-e"], ["list"]):
        listed = _run_amd_smi(args)
        if not listed:
            continue
        hip_ids = _parse_amd_smi_gpu_ids(listed)
        if not hip_ids:
            continue
        visible = visible_hip_ids(hip_ids)
        if not visible:
            raise RuntimeError("no GPU visible")
        return listed, visible[0]
    raise RuntimeError("no GPU visible")


def _visible_asic() -> tuple[str, str, int] | None:
    """ASIC text, device list, and the first visible HIP id.

    ``None`` when ``amd-smi`` writes no ASIC output. A visibility mask that
    selects nothing raises from :func:`_visible_hip_listing`.
    """
    asic = _run_amd_smi(["static", "--asic"])
    if not asic:
        return None
    listed, hip_id = _visible_hip_listing()
    return asic, listed, hip_id


def _visible_asic_or_none() -> tuple[str, str, int] | None:
    """:func:`_visible_asic`, with ``None`` when the mask selects no GPU."""
    try:
        return _visible_asic()
    except RuntimeError as exc:
        if str(exc) != "no GPU visible":
            raise
        return None


_ROCM_VISIBILITY_VARS = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


class _VisibleGpu(NamedTuple):
    chip: int | None = None
    revision: int | None = None
    cus: int | None = None
    vram_mb: int | None = None
    bandwidth_gbps: int | None = None


# The first visible GPU per visibility mask. Workers pin a different
# HIP_VISIBLE_DEVICES, so the masks are the key.
_VISIBLE_GPU_CACHE: dict[tuple[str | None, ...], _VisibleGpu] = {}


def _visible_gpu() -> _VisibleGpu:
    """Device id, CU count and memory of the first visible GPU.

    Each miss runs ``amd-smi``. A missing ``amd-smi`` or an empty visible
    list is not cached, so a later call can still succeed.
    """
    key = tuple(os.environ.get(name) for name in _ROCM_VISIBILITY_VARS)
    cached = _VISIBLE_GPU_CACHE.get(key)
    if cached is not None:
        return cached
    found = _visible_asic_or_none()
    if found is None:
        return _VisibleGpu()
    asic, listed, hip_id = found
    index = _parse_amd_smi_hip_index(listed).get(hip_id, hip_id)
    vram = _run_amd_smi(["static", "--vram"]) or ""
    gpu = _VisibleGpu(
        chip=_amd_smi_device_id(listed, asic, hip_id),
        revision=_amd_smi_revision(listed, asic, hip_id),
        cus=_amd_smi_cu_count(listed, asic, hip_id),
        vram_mb=_parse_amd_smi_field(vram, "SIZE", 10).get(index),
        bandwidth_gbps=_parse_amd_smi_field(vram, "MAX_BANDWIDTH", 10).get(index),
    )
    _VISIBLE_GPU_CACHE[key] = gpu
    return gpu


# Compute peaks scale with the CU count at a fixed clock.
_CU_SCALED_PEAK_KEYS = (
    "peak_fp32_tflops",
    "peak_fp64_tflops",
    "peak_fp16_vector_tflops",
    "peak_fp16_tflops",
    "peak_bf16_tflops",
    "fp32_packed_tflops",
)

# A reported memory size or bandwidth below this share of the row is a shortfall.
_PARTITION_SHARE = 0.95


def _scale_compute_to_cus(specs: dict[str, Any], cus: int | None) -> dict[str, Any]:
    expected = specs.get("cu_count")
    if not expected or not cus or cus >= expected:
        return specs
    ratio = cus / expected
    scaled = dict(specs)
    for key in _CU_SCALED_PEAK_KEYS:
        if scaled.get(key) is not None:
            scaled[key] = round(scaled[key] * ratio, 1)
    scaled["cu_count"] = scaled["sm_count"] = cus
    logger.warning(
        "%s reports %d compute units, the spec row has %d (virtual function "
        "or compute partition). Compute peaks are scaled by %.3f.",
        specs["name"],
        cus,
        expected,
        ratio,
    )
    return scaled


def _fit_memory_to_gpu(specs: dict[str, Any], gpu: _VisibleGpu) -> dict[str, Any]:
    memory_gb = specs.get("memory_gb")
    peak_bw = specs.get("peak_memory_bw_gbps")
    reported_gb = gpu.vram_mb / 1024 if gpu.vram_mb else None
    low_memory = bool(
        memory_gb and reported_gb and reported_gb < _PARTITION_SHARE * memory_gb
    )
    low_bandwidth = bool(
        peak_bw
        and gpu.bandwidth_gbps
        and gpu.bandwidth_gbps < _PARTITION_SHARE * peak_bw
    )
    if not (low_memory or low_bandwidth):
        return specs

    fitted = dict(specs)
    if low_bandwidth:
        logger.warning(
            "%s reports %d GB/s peak memory bandwidth, the spec row has %d. "
            "Keeping the spec row value.",
            specs["name"],
            gpu.bandwidth_gbps,
            peak_bw,
        )
    if low_memory:
        fitted["memory_gb"] = round(reported_gb)
        if not low_bandwidth:
            fitted["peak_memory_bw_gbps"] = None
            logger.warning(
                "%s reports %d GB of memory, the spec row has %d (virtual "
                "function or memory partition), and amd-smi reports the "
                "full-device bandwidth. The bandwidth share of this device is "
                "unknown, so memory SOL is not measured.",
                specs["name"],
                round(reported_gb),
                memory_gb,
            )
    return fitted


def fit_specs_to_visible_gpu(specs: dict[str, Any]) -> dict[str, Any]:
    """Fit a spec row to the compute units and memory the visible GPU reports.

    A virtual function or a compute partition exposes fewer CUs than the full
    device, so compute peaks scale with the CU count. Its memory share is not
    proportional to that, so memory comes from what ``amd-smi`` reports:
    a smaller VRAM size replaces ``memory_gb``. A lower reported bandwidth is
    logged and the row's peak is kept. When the VRAM is smaller but the
    reported bandwidth is the full-device value, the share is unknown and
    ``peak_memory_bw_gbps`` is ``None``, which leaves memory SOL unmeasured.

    Specs are returned unchanged when no GPU is visible, when it is not the
    row's SKU, or when it reports at least the row's CUs and memory.
    """
    gpu = _visible_gpu()
    if gpu.chip is None:
        return specs
    if _sku_for_chip(gpu.chip, gpu.cus, gpu.revision) != specs.get("name"):
        return specs
    return _fit_memory_to_gpu(_scale_compute_to_cus(specs, gpu.cus), gpu)


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------


class ROCmVerifier(KernelVerifier):
    """Verifies kernel correctness on AMD GPUs.

    Uses the same ``VerificationWorker`` as the NVIDIA path — ROCm exposes
    ``torch.cuda`` via HIP so no changes are needed at the verification level.
    """

    def __init__(self, log_dir: Path, logger: logging.Logger) -> None:
        self.log_dir = log_dir
        self.logger = logger

    def verify(
        self,
        kernel_code: str,
        problem_file: Path,
        test_code: list[str],
    ) -> bool:
        from triton_kernel_agent.worker import VerificationWorker

        verify_dir = self.log_dir / "initial_verify"
        verify_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy(problem_file, verify_dir / "problem.py")

        worker = VerificationWorker(
            worker_id=-1,
            workdir=verify_dir,
            log_dir=verify_dir,
            target_platform="rocm",
        )

        success, _, error = worker.verify_with_refinement(
            kernel_code=kernel_code,
            test_code=test_code,
            problem_description=problem_file.read_text(),
            max_refine_attempts=0,
        )

        if not success:
            self.logger.error(
                f"Initial kernel failed correctness verification: {error[:200]}"
            )
        else:
            self.logger.info("Initial kernel passed correctness verification")

        return success


# ---------------------------------------------------------------------------
# Benchmarker
# ---------------------------------------------------------------------------


class ROCmBenchmarker(KernelBenchmarker):
    """Benchmarks Triton kernels on AMD GPUs.

    Uses ``triton.testing.do_bench`` / ``torch.cuda.Event`` timing, which
    works on ROCm via the HIP compatibility layer.
    """

    def __init__(
        self,
        log_dir: Path,
        logger: logging.Logger,
        benchmark_lock: Any,
        warmup: int = 25,
        repeat: int = 100,
    ) -> None:
        self.log_dir = log_dir
        self.logger = logger
        self.benchmark_lock = benchmark_lock
        self.warmup = warmup
        self.repeat = repeat

    def _get_benchmarker(self):
        from triton_kernel_agent.opt_worker_component.benchmarking.benchmark import (
            Benchmark,
        )

        artifacts_dir = self.log_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        return Benchmark(
            logger=self.logger,
            artifacts_dir=artifacts_dir,
            benchmark_lock=self.benchmark_lock,
            worker_id=-1,
            warmup=self.warmup,
            repeat=self.repeat,
        )

    def benchmark_kernel(self, kernel_code: str, problem_file: Path) -> float:
        benchmarker = self._get_benchmarker()
        artifacts_dir = self.log_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        kernel_file = artifacts_dir / "initial_kernel.py"
        kernel_file.write_text(kernel_code, encoding="utf-8")

        result = benchmarker.benchmark_kernel(kernel_file, problem_file)
        kernel_time = result.get("time_ms", float("inf"))

        if kernel_time != float("inf"):
            self.logger.info(f"Initial kernel time: {kernel_time:.4f}ms")

        return kernel_time

    def benchmark_reference(self, problem_file: Path) -> float:
        benchmarker = self._get_benchmarker()
        result = benchmarker.benchmark_pytorch(problem_file)
        pytorch_time = result.get("time_ms", float("inf"))

        if pytorch_time != float("inf"):
            self.logger.info(f"PyTorch baseline: {pytorch_time:.4f}ms")

        return pytorch_time

    def benchmark_reference_compiled(self, problem_file: Path) -> float:
        benchmarker = self._get_benchmarker()
        result = benchmarker.benchmark_pytorch_compile(problem_file)
        compile_time = result.get("time_ms", float("inf"))

        if compile_time != float("inf"):
            self.logger.info(f"PyTorch compile baseline: {compile_time:.4f}ms")

        return compile_time


# ---------------------------------------------------------------------------
# Worker-level ROCm implementations
# ---------------------------------------------------------------------------


class ROCmAcceleratorSpecsProvider(AcceleratorSpecsProvider):
    """Looks up AMD GPU specs from the GPU specs database.

    Auto-detects the GPU name from ``amd-smi`` when ``device_name`` is
    not provided.
    """

    def get_specs(self, device_name: str | None = None) -> dict[str, Any]:
        from kernel_perf_agent.kernel_opt.diagnose_prompt.gpu_specs import (
            get_gpu_specs,
        )

        if not device_name:
            raw = detect_amd_gpu_name()
            if raw is None:
                raise ValueError(
                    "Could not detect AMD GPU name. Provide gpu_name explicitly."
                )
            device_name = raw

        specs = get_gpu_specs(device_name)
        if specs is None:
            raise ValueError(
                f"AMD GPU '{device_name}' not found in specs database. "
                "Use the full key form, such as 'AMD Instinct MI300X'. "
                "To detect the GPU automatically, omit gpu_name. "
                "To add a row, edit "
                "kernel_perf_agent/kernel_opt/diagnose_prompt/gpu_specs_database.py"
            )
        return fit_specs_to_visible_gpu(specs)


class ROCmKernelProfilerWrapper(KernelProfilerBase):
    """Wraps :class:`ROCmKernelProfiler` with lazy construction."""

    # Orchestrator checks this attribute. The class name is the wrapper, not
    # ROCmKernelProfiler, so a __class__.__name__ comparison misses the registry path.
    platform = "rocm"

    def __init__(
        self,
        logger: logging.Logger | None = None,
        log_dir: Path | None = None,
        artifacts_dir: Path | None = None,
        rocprof_bin_path: str | None = None,
        ncu_bin_path: str | None = None,
        rocprof_timeout_seconds: int | None = None,
        profiling_semaphore: Any | None = None,
    ) -> None:
        self._logger = logger or logging.getLogger(__name__)
        self._log_dir = Path(log_dir) if log_dir else Path(".")
        self._artifacts_dir = Path(artifacts_dir) if artifacts_dir else None
        # OptimizationWorker always forwards ncu_bin_path. On ROCm that slot
        # is the profiler binary, which is rocprof rather than ncu.
        self._rocprof_bin_path = rocprof_bin_path or ncu_bin_path
        self._rocprof_timeout_seconds = rocprof_timeout_seconds
        self._profiling_semaphore = profiling_semaphore
        self._delegate: Any | None = None

    def _get_delegate(self) -> Any:
        if self._delegate is None:
            from triton_kernel_agent.opt_worker_component.profiling.rocm_kernel_profiler import (
                ROCmKernelProfiler,
            )

            artifacts_dir = self._artifacts_dir or self._log_dir / "artifacts"
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            kwargs: dict[str, Any] = {
                "logger": self._logger,
                "artifacts_dir": artifacts_dir,
                "logs_dir": self._log_dir,
                "rocprof_bin_path": self._rocprof_bin_path,
                "profiling_semaphore": self._profiling_semaphore,
            }
            if self._rocprof_timeout_seconds is not None:
                kwargs["rocprof_timeout_seconds"] = self._rocprof_timeout_seconds
            self._delegate = ROCmKernelProfiler(**kwargs)
        return self._delegate

    def profile_kernel(
        self,
        kernel_file: Path,
        problem_file: Path,
        round_num: int,
        max_retries: int = 2,
    ) -> Any | None:
        return self._get_delegate().profile_kernel(
            kernel_file, problem_file, round_num, max_retries
        )


class ROCmRooflineAnalyzerWrapper(RooflineAnalyzerBase):
    """Wraps :class:`ROCmRooflineAnalyzer` with lazy construction."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
        roofline_config: Any | None = None,
    ) -> None:
        self._logger = logger
        self._roofline_config = roofline_config
        self._delegate: Any | None = None

    def _get_delegate(self) -> Any:
        if self._delegate is None:
            from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import (
                ROCmRooflineAnalyzer,
                ROCmRooflineConfig,
            )

            kwargs: dict[str, Any] = {"logger": self._logger}
            if isinstance(self._roofline_config, dict):
                kwargs["config"] = ROCmRooflineConfig(**self._roofline_config)
            elif isinstance(self._roofline_config, ROCmRooflineConfig):
                kwargs["config"] = self._roofline_config
            # OptimizationWorker always supplies the NVIDIA RooflineConfig
            # default. That object has no ROCm fields, so leave the ROCm
            # defaults in place instead of forwarding it.
            self._delegate = ROCmRooflineAnalyzer(**kwargs)
        return self._delegate

    def analyze(
        self,
        ncu_metrics: dict[str, Any] | None = None,
        rocm_metrics: dict[str, Any] | None = None,
    ) -> Any:
        # Callers shared with NVIDIA pass ``ncu_metrics=``. ``rocm_metrics``
        # remains accepted for direct ROCm call sites.
        return self._get_delegate().analyze(
            ncu_metrics=ncu_metrics, rocm_metrics=rocm_metrics
        )

    def should_stop(self, result: Any) -> tuple[bool, str]:
        return self._get_delegate().should_stop(result)

    @property
    def config(self) -> Any:
        # The orchestrator reads early_stop on the platform analyzer after
        # should_stop(). The flag lives on the inner ROCm analyzer.
        return self._get_delegate().config

    def reset_history(self) -> None:
        self._get_delegate().reset_history()


class ROCmBottleneckAnalyzer(BottleneckAnalyzerBase):
    """Bottleneck analyzer for AMD GPUs.

    Uses the same LLM-based ``BottleneckAnalyzer`` as the NVIDIA path but
    passes AMD GPU specs and ROCm-specific counter names in the context.
    """

    def __init__(
        self,
        logger: logging.Logger | None = None,
        log_dir: Path | None = None,
        openai_model: str = "gpt-5",
        gpu_name: str | None = None,
        roofline_config: Any | None = None,
        num_bottlenecks: int = 1,
    ) -> None:
        self._logger = logger or logging.getLogger(__name__)
        self._log_dir = Path(log_dir) if log_dir else None
        self._openai_model = openai_model
        self._gpu_name = gpu_name
        self._num_bottlenecks = max(1, int(num_bottlenecks))
        self._delegate: Any | None = None
        self.roofline = ROCmRooflineAnalyzerWrapper(
            logger=self._logger, roofline_config=roofline_config
        )

    def _get_delegate(self) -> Any:
        if self._delegate is None:
            from kernel_perf_agent.kernel_opt.diagnose_prompt.gpu_specs import (
                get_gpu_specs,
            )
            from triton_kernel_agent.opt_worker_component.prescribing.bottleneck_analyzer import (
                BottleneckAnalyzer,
            )
            from utils.providers import get_model_provider

            gpu_name = self._gpu_name
            if not gpu_name:
                raw = detect_amd_gpu_name()
                if raw:
                    gpu_name = raw
            if not gpu_name:
                raise ValueError("gpu_name is required for ROCmBottleneckAnalyzer")

            provider = get_model_provider(self._openai_model)
            gpu_specs = get_gpu_specs(gpu_name)
            if gpu_specs is not None:
                gpu_specs = fit_specs_to_visible_gpu(gpu_specs)

            self._delegate = BottleneckAnalyzer(
                provider=provider,
                model=self._openai_model,
                gpu_specs=gpu_specs,
                logs_dir=self._log_dir,
                logger=self._logger,
                num_bottlenecks=self._num_bottlenecks,
            )
        return self._delegate

    def analyze(
        self,
        kernel_code: str,
        rocm_metrics: dict[str, Any],
        round_num: int = 0,
        roofline_result: Any | None = None,
    ) -> list[Any]:
        return self._get_delegate().analyze(
            kernel_code, rocm_metrics, round_num, roofline_result
        )


class ROCmRAGPrescriber(RAGPrescriberBase):
    """RAG prescriber for ROCm — delegates to the same implementation as NVIDIA."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
        database_path: Path | None = None,
    ) -> None:
        self._logger = logger
        self._database_path = database_path
        self._delegate: Any | None = None

    def _get_delegate(self) -> Any:
        if self._delegate is None:
            from triton_kernel_agent.opt_worker_component.prescribing.RAG_based_prescriber import (
                RAGPrescriber,
            )

            kwargs: dict[str, Any] = {"logger": self._logger}
            if self._database_path is not None:
                kwargs["database_path"] = self._database_path
            self._delegate = RAGPrescriber(**kwargs)
        return self._delegate

    def retrieve(self, query: str) -> tuple[Any | None, Any]:
        return self._get_delegate().retrieve(query)

    def build_context(self, opt_node: Any, **kwargs: Any) -> str:
        return self._get_delegate().build_context(opt_node, **kwargs)
