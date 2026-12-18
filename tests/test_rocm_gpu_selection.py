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

"""GPU selection from NVIDIA and AMD visibility variables, and vendor checks."""

import os
import sys
from pathlib import Path

import pytest

from rocm_helpers import _clear_visible_cus_cache  # noqa: F401


def _hide_rocm_masks(monkeypatch) -> None:
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)


def test_select_gpus_skips_amd_devices_without_spec_row(monkeypatch, caplog):
    import logging

    from triton_kernel_agent.opt_manager import _select_gpus

    list_out = "GPU: 0\n    HIP_ID: 0\nGPU: 1\n    HIP_ID: 1\n"
    asic_out = (
        "GPU: 0\n    ASIC:\n        DEVICE_ID: 0x164e\n        NUM_COMPUTE_UNITS: 2\n"
        "GPU: 1\n    ASIC:\n        DEVICE_ID: 0x74a1\n        NUM_COMPUTE_UNITS: 304\n"
    )

    def query(argv):
        if argv[0] == "nvidia-smi":
            return None
        if argv[1:] == ["list", "-e"]:
            return list_out
        if argv[1:] == ["static", "--asic"]:
            return asic_out
        return None

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: "/usr/bin/amd-smi"
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _hide_rocm_masks(monkeypatch)

    with caplog.at_level(logging.WARNING, logger="triton_kernel_agent.opt_manager"):
        assert _select_gpus("rocm") == ("rocm", [1])
    assert "Skipping AMD GPU 0 (device id 0x164e)" in caplog.text


def test_hip_visible_devices_is_ignored_with_a_warning_without_amd(monkeypatch, caplog):
    import logging

    from triton_kernel_agent.opt_manager import _detect_gpus

    def query(argv):
        if argv[0] == "nvidia-smi":
            return "0\n1\n"
        return None

    monkeypatch.setattr("triton_kernel_agent.platform.rocm._find_amd_smi", lambda: None)
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _hide_rocm_masks(monkeypatch)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    with caplog.at_level(logging.WARNING, logger="triton_kernel_agent.opt_manager"):
        assert _detect_gpus() == [0, 1]
    assert "HIP_VISIBLE_DEVICES=1 is ignored" in caplog.text

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert _detect_gpus() == [0]


def test_config_must_name_the_detected_vendor(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import (
        OptimizationManager,
        _check_config_matches_vendor,
    )

    _check_config_matches_vendor("rocm", {"target_platform": "rocm"})
    _check_config_matches_vendor("rocm", {})
    _check_config_matches_vendor(
        "nvidia", {"target_platform": "cuda", "gpu_name": "NVIDIA H100 NVL 94GB"}
    )
    with pytest.raises(RuntimeError, match="Detected rocm GPUs"):
        _check_config_matches_vendor("rocm", {"target_platform": "cuda"})
    with pytest.raises(RuntimeError, match="Detected rocm GPUs"):
        _check_config_matches_vendor("rocm", {"gpu_name": "NVIDIA H100 NVL 94GB"})
    with pytest.raises(RuntimeError, match="Detected nvidia GPUs"):
        _check_config_matches_vendor("nvidia", {"gpu_name": "AMD Instinct MI300X"})

    monkeypatch.setattr(
        "triton_kernel_agent.opt_manager._select_gpus",
        lambda requested=None: ("rocm", [0]),
    )
    greedy = Path(__file__).resolve().parents[1] / "examples/configs/greedy.yaml"
    with pytest.raises(RuntimeError, match="Detected rocm GPUs"):
        OptimizationManager(config=greedy, log_dir=tmp_path / "greedy-on-amd")
    with pytest.raises(RuntimeError, match="Detected rocm GPUs"):
        OptimizationManager(
            config=greedy, gpu_ids=[0], log_dir=tmp_path / "greedy-explicit-ids"
        )


@pytest.mark.parametrize(
    "selected, platform, error, gpu_ids",
    [
        pytest.param(
            ("nvidia", [0, 1]),
            "rocm",
            "ROCm platform was requested but NVIDIA devices were selected",
            None,
            id="rocm-request-on-nvidia",
        ),
        pytest.param(
            ("rocm", [0]),
            "nvidia",
            "NVIDIA platform was requested but ROCm devices were selected",
            None,
            id="nvidia-request-on-rocm",
        ),
        pytest.param(("rocm", [0]), "rocm", None, [0], id="rocm-request-on-rocm"),
        pytest.param(
            ("nvidia", []), "rocm", None, [0], id="rocm-request-nothing-listed"
        ),
        pytest.param(None, "noop", None, [0], id="dry-run-skips-detection"),
    ],
)
def test_explicit_gpu_ids_still_check_the_requested_platform(
    monkeypatch, tmp_path, selected, platform, error, gpu_ids
):
    from triton_kernel_agent.opt_manager import OptimizationManager

    def select(requested=None):
        if selected is None:
            raise AssertionError("a dry run must not detect GPUs")
        return selected

    monkeypatch.setattr("triton_kernel_agent.opt_manager._select_gpus", select)

    def build():
        return OptimizationManager(
            strategy="greedy",
            num_workers=1,
            platform=platform,
            gpu_ids=[0],
            log_dir=tmp_path / platform,
        )

    if error is None:
        assert build().gpu_ids == gpu_ids
    else:
        with pytest.raises(RuntimeError, match=error):
            build()


@pytest.mark.parametrize(
    "vendor, target_platform, hides_cuda_mask",
    [("rocm", "rocm", True), ("nvidia", "cuda", False)],
)
def test_explicit_gpu_ids_use_the_detected_vendor(
    monkeypatch, tmp_path, vendor, target_platform, hides_cuda_mask
):
    from triton_kernel_agent.opt_manager import OptimizationManager

    monkeypatch.setattr(
        "triton_kernel_agent.opt_manager._select_gpus",
        lambda requested=None: (vendor, [0, 1]),
    )
    manager = OptimizationManager(
        strategy="greedy", num_workers=1, gpu_ids=[1], log_dir=tmp_path / vendor
    )

    assert manager.gpu_ids == [1]
    assert manager.worker_kwargs["target_platform"] == target_platform
    assert manager._hide_caller_cuda_mask is hides_cuda_mask


def test_amd_strategy_config_omits_gpu_name():
    from omegaconf import OmegaConf

    config = Path(__file__).resolve().parents[1] / "examples/configs/amd.yaml"
    cfg = OmegaConf.load(config)
    assert cfg.get("gpu_name") in (None, "")


_VISIBILITY_VARS = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
)


def _set_visibility(monkeypatch, env: dict[str, str]) -> None:
    for name in _VISIBILITY_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def mixed_node(monkeypatch):
    from triton_kernel_agent.opt_manager import _detect_gpus

    launched: list[str] = []

    def query(argv):
        launched.append(argv[0])
        if argv[0] == "nvidia-smi":
            return "0\n1\n"
        if argv == ["amd-smi", "list", "-e"]:
            return (
                "GPU: 0\n    HIP_ID: 1\n"
                "GPU: 1\n    HIP_ID: 2\n"
                "GPU: 2\n    HIP_ID: 3\n"
                "GPU: 3\n    HIP_ID: 4\n"
            )
        return None

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: "amd-smi"
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)

    def run(env: dict[str, str]) -> tuple[list[int], list[str]]:
        launched.clear()
        _set_visibility(monkeypatch, env)
        return _detect_gpus(), list(launched)

    return run


@pytest.mark.parametrize(
    "env, gpus, launched",
    [
        pytest.param({}, [0, 1], ["nvidia-smi"], id="no-masks-nvidia-default"),
        pytest.param({"CUDA_VISIBLE_DEVICES": "3"}, [3], None, id="cuda-index"),
        pytest.param(
            {"HIP_VISIBLE_DEVICES": "4"},
            [4],
            ["nvidia-smi", "amd-smi", "amd-smi"],
            id="listed-hip-id-selects-amd",
        ),
        pytest.param(
            {"HIP_VISIBLE_DEVICES": "9"},
            [],
            ["nvidia-smi", "amd-smi"],
            id="unlisted-hip-id-stays-rocm-empty",
        ),
        pytest.param(
            {"HIP_VISIBLE_DEVICES": ""},
            [0, 1],
            ["nvidia-smi"],
            id="empty-hip-disables-amd",
        ),
        pytest.param(
            {"CUDA_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": ""},
            [0],
            None,
            id="empty-hip-keeps-cuda-list",
        ),
        pytest.param(
            {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "4"},
            [4],
            None,
            id="empty-cuda-disables-nvidia",
        ),
        pytest.param(
            {
                "CUDA_VISIBLE_DEVICES": "",
                "ROCR_VISIBLE_DEVICES": "1,2,3",
                "HIP_VISIBLE_DEVICES": "2",
            },
            [3],
            None,
            id="hip-index-into-rocr-list",
        ),
    ],
)
def test_mixed_node_uses_nvidia_unless_hip_visible_devices(
    mixed_node, env, gpus, launched
):
    found, queried = mixed_node(env)
    assert found == gpus
    if launched is not None:
        assert queried == launched


def test_cuda_and_hip_lists_conflict(mixed_node):
    with pytest.raises(RuntimeError, match="conflicts"):
        mixed_node({"CUDA_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "4"})


def test_path_binaries_use_nvidia_unless_hip_visible_devices(monkeypatch, tmp_path):
    """Run fake ``nvidia-smi`` and ``amd-smi`` from ``PATH``.

    The NVIDIA listing is the live output of
    ``nvidia-smi --query-gpu=index --format=csv,noheader`` on
    rocm-framework-h100-pcie.amd.com (two NVIDIA H100 PCIe GPUs). That host
    has no ``amd-smi``, so the HIP listing is synthetic and distinct.
    """
    from triton_kernel_agent.opt_manager import _detect_gpus

    bindir = tmp_path / "bin"
    bindir.mkdir()
    # Shebang is this test's interpreter. PATH below contains only bindir, so
    # ``#!/usr/bin/env python3`` cannot find Python. A bash wrapper is also
    # unsafe: the NVIDIA container sets BASH_ENV to a file that runs
    # ``nvidia-smi -q -d COMPUTE`` for every bash script, and a script of
    # that name then calls itself.
    shebang = f"#!{sys.executable}\n"
    nvidia = bindir / "nvidia-smi"
    nvidia.write_text(
        shebang
        + "import sys\n"
        + "if sys.argv[1:] == ['--query-gpu=index', '--format=csv,noheader']:\n"
        + "    sys.stdout.write('0\\n1\\n')\n"
        + "    raise SystemExit(0)\n"
        + "raise SystemExit(2)\n"
    )
    amd = bindir / "amd-smi"
    amd.write_text(
        shebang
        + "import sys\n"
        + "if sys.argv[1:] == ['list', '-e']:\n"
        + "    sys.stdout.write("
        + "'GPU: 0\\n    HIP_ID: 0\\n"
        + "GPU: 1\\n    HIP_ID: 1\\n"
        + "GPU: 2\\n    HIP_ID: 2\\n')\n"
        + "    raise SystemExit(0)\n"
        + "raise SystemExit(2)\n"
    )
    nvidia.chmod(0o755)
    amd.chmod(0o755)
    # Lookup checks beside this Python before PATH. Point it at a directory
    # with no sibling so the fakes above are the binaries under test.
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable",
        str(tmp_path / "python"),
    )
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _hide_rocm_masks(monkeypatch)

    assert _detect_gpus() == [0, 1]
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "2")
    assert _detect_gpus() == [2]


def test_no_listed_gpu_stops(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import OptimizationManager

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _hide_rocm_masks(monkeypatch)
    monkeypatch.setattr("triton_kernel_agent.platform.rocm._find_amd_smi", lambda: None)
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", lambda argv: None)
    with pytest.raises(RuntimeError, match="no GPU visible"):
        OptimizationManager(
            strategy="greedy",
            num_workers=1,
            log_dir=tmp_path / "no-gpu",
        )


def test_cuda_visible_devices_is_the_list_when_no_smi(monkeypatch):
    from triton_kernel_agent.opt_manager import _detect_gpus, _nvidia_gpu_ids

    launched: list[str] = []

    def query(argv):
        launched.append(argv[0])

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    _hide_rocm_masks(monkeypatch)
    monkeypatch.setattr("triton_kernel_agent.platform.rocm._find_amd_smi", lambda: None)
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    assert _nvidia_gpu_ids() == ([0, 1], False)
    assert launched == []
    assert _detect_gpus() == [0, 1]
    assert launched == []


def test_cuda_visible_devices_is_a_hip_mask_when_nvidia_smi_is_missing(monkeypatch):
    from triton_kernel_agent.opt_manager import _detect_gpus

    binary = "amd-smi"

    def query(argv):
        if argv == [binary, "list", "-e"]:
            return _amd_enum(2, 3, 0, 1)
        return None

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    _hide_rocm_masks(monkeypatch)
    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: binary
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    assert _detect_gpus() == [0, 1]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert _detect_gpus() == []


def _amd_enum(*hip_ids: int) -> str:
    lines = []
    for index, hip_id in enumerate(hip_ids):
        lines.append(f"GPU: {index}\n    HIP_ID: {hip_id}\n")
    return "".join(lines)


def test_amd_smi_print_order_is_kept_when_nvidia_is_absent(monkeypatch):
    from triton_kernel_agent.opt_manager import _detect_gpus

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _hide_rocm_masks(monkeypatch)
    binary = "amd-smi"
    enumerated = _amd_enum(2, 0, 1)

    def query(argv):
        if argv == [binary, "list", "-e"]:
            return enumerated
        return None

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: binary
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    assert _detect_gpus() == [2, 0, 1]


def test_unmatched_hip_visible_devices_disables_amd(monkeypatch):
    from triton_kernel_agent.opt_manager import _detect_gpus

    binary = "amd-smi"

    def amd_only(argv):
        if argv == [binary, "list", "-e"]:
            return _amd_enum(0)
        return None

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: binary
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", amd_only)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "9")
    assert _detect_gpus() == []


def test_visible_hip_id_uses_the_detected_list(monkeypatch):
    from triton_kernel_agent.platform.rocm import _visible_hip_listing

    def visible_hip_id() -> int:
        return _visible_hip_listing()[1]

    listing = "GPU: 0\n    HIP_ID: 2\nGPU: 1\n    HIP_ID: 0\nGPU: 2\n    HIP_ID: 1\n"

    def run(args):
        if args == ["list", "-e"]:
            return listing
        return None

    monkeypatch.setattr("triton_kernel_agent.platform.rocm._run_amd_smi", run)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert visible_hip_id() == 2

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "9")
    with pytest.raises(RuntimeError, match="no GPU visible"):
        visible_hip_id()

    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._run_amd_smi", lambda _args: None
    )
    with pytest.raises(RuntimeError, match="no GPU visible"):
        visible_hip_id()


def test_chip_lookup_uses_the_listing_that_produced_the_hip_id(monkeypatch):
    from triton_kernel_agent.platform.rocm import _amd_smi_device_id, _visible_asic

    listed = "GPU: 0\n    HIP_ID: 2\nGPU: 1\n    HIP_ID: 0\n"
    asic = "GPU: 0\n    DEVICE_ID: 0x7408\nGPU: 1\n    DEVICE_ID: 0x740c\n"

    def run(args):
        if args == ["list", "-e"]:
            return None
        if args == ["list"]:
            return listed
        if args == ["static", "--asic"]:
            return asic
        return None

    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("triton_kernel_agent.platform.rocm._run_amd_smi", run)
    # HIP id 2 is GPU 0. Using 2 as an ASIC index would miss both records.
    asic_text, listed_text, hip_id = _visible_asic()
    assert hip_id == 2
    assert _amd_smi_device_id(listed_text, asic_text, hip_id) == 0x7408
    assert _amd_smi_device_id(listed_text, asic_text, 0) == 0x740C


@pytest.mark.parametrize(
    "env, kwargs, gpu_ids, error",
    [
        pytest.param(
            {"HIP_VISIBLE_DEVICES": "4"},
            {"platform": "nvidia"},
            None,
            "NVIDIA platform was requested but ROCm devices were selected",
            id="nvidia-request-hip-matches",
        ),
        pytest.param(
            {"HIP_VISIBLE_DEVICES": "4"},
            {},
            [4],
            None,
            id="no-request-hip-matches",
        ),
        pytest.param({}, {"platform": "rocm"}, [4], None, id="rocm-request-no-mask"),
        pytest.param(
            {"CUDA_VISIBLE_DEVICES": "1"},
            {"platform": "rocm"},
            [4],
            None,
            id="rocm-request-ignores-cuda-mask",
        ),
        pytest.param(
            {}, {"platform": "rocm", "gpu_ids": [1]}, [1], None, id="explicit-ids"
        ),
        pytest.param(
            {"HIP_VISIBLE_DEVICES": "4"},
            {"platform": "rocm", "target_platform": "cuda"},
            None,
            "Detected rocm GPUs",
            id="caller-target-names-other-vendor",
        ),
        pytest.param(
            {"HIP_VISIBLE_DEVICES": "9"},
            {"platform": "rocm"},
            None,
            "no devices are visible",
            id="rocm-request-mask-matches-nothing",
        ),
        pytest.param(
            {"HIP_VISIBLE_DEVICES": "9"},
            {},
            None,
            "no GPU visible",
            id="no-request-mask-matches-nothing",
        ),
    ],
)
def test_manager_runs_the_vendor_the_visibility_rules_choose(
    monkeypatch, tmp_path, env, kwargs, gpu_ids, error
):
    from triton_kernel_agent.opt_manager import OptimizationManager
    from triton_kernel_agent.platform.rocm import ROCmWorkerRunner

    def query(argv):
        if argv[0] == "nvidia-smi":
            return "0\n1\n"
        if argv == ["amd-smi", "list", "-e"]:
            return "GPU: 0\n    HIP_ID: 4\n"
        return None

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: "amd-smi"
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    _set_visibility(monkeypatch, env)

    def build():
        return OptimizationManager(
            strategy="greedy",
            num_workers=1,
            log_dir=tmp_path / "manager",
            **kwargs,
        )

    if error is not None:
        with pytest.raises(RuntimeError, match=error):
            build()
        return
    manager = build()
    assert isinstance(manager.worker_runner, ROCmWorkerRunner)
    assert manager.gpu_ids == gpu_ids
    assert manager.worker_kwargs["target_platform"] == "rocm"


def test_cuda_visible_devices_masks_amd_without_nvidia_smi(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import OptimizationManager
    from triton_kernel_agent.platform.rocm import ROCmWorkerRunner

    enumerated = _amd_enum(1, 3)

    def query(argv):
        if argv == ["amd-smi", "list", "-e"]:
            return enumerated
        return None

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: "amd-smi"
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    _hide_rocm_masks(monkeypatch)

    manager = OptimizationManager(
        strategy="greedy",
        num_workers=1,
        platform="rocm",
        log_dir=tmp_path / "amd-only",
    )
    assert isinstance(manager.worker_runner, ROCmWorkerRunner)
    assert manager.gpu_ids == [3]
    assert manager.worker_kwargs["target_platform"] == "rocm"
    # Construction leaves the caller's mask alone.
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
    with manager._without_caller_cuda_mask():
        assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"

    # HIP id 0 is not listed, so the mask selects nothing and AMD stops.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="no devices are visible"):
        OptimizationManager(
            strategy="greedy",
            num_workers=1,
            platform="rocm",
            log_dir=tmp_path / "amd-miss",
        )


def test_explicit_nvidia_without_listed_gpus_does_not_invent_one(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import OptimizationManager

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _hide_rocm_masks(monkeypatch)
    monkeypatch.setattr("triton_kernel_agent.platform.rocm._find_amd_smi", lambda: None)
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", lambda argv: None)
    with pytest.raises(
        RuntimeError, match="NVIDIA platform was requested but no devices are visible"
    ):
        OptimizationManager(
            strategy="greedy",
            num_workers=1,
            platform="nvidia",
            log_dir=tmp_path / "no-gpu",
        )


def test_noop_platform_does_not_need_a_gpu(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import OptimizationManager
    from triton_kernel_agent.platform.noop import (
        NoOpProfiler,
        NoOpVerifier,
        NoOpWorkerRunner,
    )
    from triton_kernel_agent.platform.nvidia import NvidiaVerifier

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _hide_rocm_masks(monkeypatch)
    monkeypatch.setattr("triton_kernel_agent.platform.rocm._find_amd_smi", lambda: None)
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", lambda argv: None)

    dry = OptimizationManager(
        strategy="greedy",
        num_workers=1,
        platform="noop",
        log_dir=tmp_path / "noop",
    )
    assert isinstance(dry.verifier, NoOpVerifier)
    assert isinstance(dry.worker_runner, NoOpWorkerRunner)
    assert isinstance(dry._mgr_profiler, NoOpProfiler)
    assert dry.gpu_ids == [0]

    def query(argv):
        if argv[0] == "nvidia-smi":
            return "0\n1\n"
        return None

    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    listed = OptimizationManager(
        strategy="greedy",
        num_workers=1,
        platform="noop",
        log_dir=tmp_path / "noop-listed",
    )
    assert isinstance(listed.verifier, NoOpVerifier)
    assert isinstance(listed._mgr_profiler, NoOpProfiler)
    assert listed.gpu_ids == [0]

    mixed = {
        "verifier": "nvidia",
        "benchmarker": "nvidia",
        "worker_runner": "nvidia",
        "specs_provider": "nvidia",
        "profiler": "noop",
        "roofline_analyzer": "noop",
        "bottleneck_analyzer": "noop",
        "rag_prescriber": "noop",
    }
    kept = OptimizationManager(
        strategy="greedy",
        num_workers=1,
        platform=mixed,
        log_dir=tmp_path / "mixed",
    )
    assert isinstance(kept.verifier, NvidiaVerifier)
    assert isinstance(kept._mgr_profiler, NoOpProfiler)
    assert kept.worker_kwargs["platform_config"]["profiler"] == "noop"
    assert kept.worker_kwargs["target_platform"] == "cuda"
    assert kept.gpu_ids == [0, 1]


def test_requested_rocm_on_nvidia_only_host_selects_nvidia(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import OptimizationManager

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: "amd-smi"
    )
    monkeypatch.setattr(
        "triton_kernel_agent.opt_manager._query_smi",
        lambda argv: "0\n1\n" if argv[0] == "nvidia-smi" else None,
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._amd_smi_hip_ids", list)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "9")
    with pytest.raises(
        RuntimeError,
        match="ROCm platform was requested but NVIDIA devices were selected",
    ):
        OptimizationManager(
            strategy="greedy",
            num_workers=1,
            platform="rocm",
            log_dir=tmp_path / "rocm-on-nvidia-only",
        )
