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

"""Lookup of ROCm command line tools beside Python, on PATH, and in /opt/rocm."""

from pathlib import Path

import pytest

from rocm_helpers import _clear_visible_cus_cache  # noqa: F401


def _tool_lookup_layout(
    monkeypatch,
    tmp_path,
    tool,
    *,
    sibling=False,
    resolved=False,
    on_path=False,
    opt_rocm=False,
) -> dict[str, str | None]:
    link_dir = tmp_path / "venv" / "bin"
    real_dir = tmp_path / "real"
    link_dir.mkdir(parents=True)
    real_dir.mkdir()
    real_python = real_dir / "python3"
    real_python.write_text("")
    python = link_dir / "python"
    python.symlink_to(real_python)
    if sibling:
        (link_dir / tool).write_text("")
    if resolved:
        (real_dir / tool).write_text("")
    path_hit = f"/usr/bin/{tool}"
    bundled = Path("/opt/rocm/bin") / tool
    real_is_file = Path.is_file

    def is_file(self):
        if self == bundled:
            return opt_rocm
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", is_file)
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which",
        lambda name: path_hit if on_path and name == tool else None,
    )
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable", str(python)
    )
    return {
        "sibling": str(link_dir / tool),
        "resolved": str(real_dir / tool),
        "path": path_hit,
        "opt_rocm": str(bundled),
        "none": None,
    }


@pytest.mark.parametrize("tool", ["amd-smi", "rocprofv3"])
@pytest.mark.parametrize(
    "layout, expected",
    [
        pytest.param(
            {"sibling": True, "resolved": True, "on_path": True},
            "sibling",
            id="beside-python-first",
        ),
        pytest.param(
            {"resolved": True, "on_path": True},
            "path",
            id="path-before-resolved-python",
        ),
        pytest.param({"resolved": True}, "resolved", id="resolved-python-last"),
        pytest.param(
            {"on_path": True, "opt_rocm": True},
            "path",
            id="path-before-opt-rocm",
        ),
        pytest.param({"opt_rocm": True}, "opt_rocm", id="opt-rocm-last-resort"),
        pytest.param({}, "none", id="missing"),
    ],
)
def test_rocm_tool_lookup_order(monkeypatch, tmp_path, tool, layout, expected):
    from kernel_perf_agent.kernel_opt.profiler.rocm_tools import find_rocm_tool

    paths = _tool_lookup_layout(monkeypatch, tmp_path, tool, **layout)
    assert find_rocm_tool(tool) == paths[expected]


def test_rocprof_missing_raises(monkeypatch, tmp_path):
    from kernel_perf_agent.kernel_opt.profiler.rocprof_profiler import _find_rocprof

    python = tmp_path / "python"
    python.write_text("")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which",
        lambda _name: None,
    )
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable",
        str(python),
    )
    monkeypatch.setattr(Path, "is_file", lambda _self: False)
    with pytest.raises(FileNotFoundError, match="rocprofv3 not found"):
        _find_rocprof()


def test_profiler_uses_the_rocprof_beside_python(monkeypatch, tmp_path):
    import logging

    from triton_kernel_agent.opt_worker_component.profiling.rocm_kernel_profiler import (
        ROCmKernelProfiler,
    )

    link_dir = tmp_path / "venv" / "bin"
    link_dir.mkdir(parents=True)
    python = link_dir / "python"
    python.write_text("")
    sibling = link_dir / "rocprofv3"
    sibling.write_text("")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which",
        lambda _name: "/usr/bin/rocprofv3",
    )
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable",
        str(python),
    )
    profiler = ROCmKernelProfiler(
        logger=logging.getLogger("test-rocprof"),
        artifacts_dir=tmp_path,
        logs_dir=tmp_path,
    )
    assert profiler.rocprof_bin == str(sibling)
    explicit = ROCmKernelProfiler(
        logger=logging.getLogger("test-rocprof"),
        artifacts_dir=tmp_path,
        logs_dir=tmp_path,
        rocprof_bin_path="/custom/bin/rocprofv3",
    )
    assert explicit.rocprof_bin == "/custom/bin/rocprofv3"
