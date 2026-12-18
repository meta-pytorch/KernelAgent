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

"""Test timeout defaults per platform, through the Fuser CLI and KernelAgent route."""

from types import SimpleNamespace

from triton_kernel_agent.platform_config import get_platform, resolve_test_timeout_s


def test_timeout_default_is_platform_specific():
    assert resolve_test_timeout_s(None, "cuda") == 30
    assert resolve_test_timeout_s(None, "xpu") == 30
    assert resolve_test_timeout_s(None, "rocm") == 300
    assert resolve_test_timeout_s(30, "rocm") == 30
    assert resolve_test_timeout_s(None, get_platform("rocm")) == 300


def test_omitted_cli_test_timeout_follows_the_platform(tmp_path, monkeypatch):
    subgraphs = tmp_path / "subgraphs.json"
    subgraphs.write_text("[]")
    problem = tmp_path / "problem.py"
    problem.write_text("def model():\n    return 1\n")
    dispatch_seen: dict = {}
    pipeline_seen: dict = {}
    router_seen: dict = {}

    def fake_dispatch(*_args, **kwargs):
        dispatch_seen.update(kwargs)
        return tmp_path / "summary.json"

    def fake_pipeline(**kwargs):
        pipeline_seen.update(kwargs)
        return {}

    class FakeRouter:
        def __init__(self, **kwargs):
            router_seen.update(kwargs)

        def solve(self, _path):
            return SimpleNamespace(
                route="kernelagent", success=True, details={}, kernel_code=None
            )

    monkeypatch.setattr("Fuser.dispatch_kernel_agent.run", fake_dispatch)
    monkeypatch.setattr("Fuser.pipeline.run_pipeline", fake_pipeline)
    monkeypatch.setattr("Fuser.auto_agent.AutoKernelRouter", FakeRouter)
    from Fuser.auto_agent import main as auto_main
    from Fuser.dispatch_kernel_agent import main as dispatch_main
    from Fuser.pipeline import main as pipeline_main

    assert (
        dispatch_main(
            [
                "--subgraphs",
                str(subgraphs),
                "--out-dir",
                str(tmp_path / "out"),
                "--target-platform",
                "rocm",
            ]
        )
        == 0
    )
    assert pipeline_main(["--problem", str(problem), "--target-platform", "rocm"]) == 0
    assert auto_main(["--problem", str(problem), "--target-platform", "rocm"]) == 0
    for seen in (dispatch_seen, pipeline_seen, router_seen):
        assert seen["test_timeout_s"] is None
        assert resolve_test_timeout_s(seen["test_timeout_s"], "rocm") == 300
        assert resolve_test_timeout_s(seen["test_timeout_s"], "cuda") == 30
    assert pipeline_seen["run_timeout_s"] == 1200
    assert router_seen["run_timeout_s"] == 1200

    assert (
        dispatch_main(
            [
                "--subgraphs",
                str(subgraphs),
                "--out-dir",
                str(tmp_path / "out"),
                "--target-platform",
                "rocm",
                "--test-timeout-s",
                "30",
            ]
        )
        == 0
    )
    assert dispatch_seen["test_timeout_s"] == 30
    assert resolve_test_timeout_s(30, "rocm") == 30


def test_kernelagent_route_uses_the_test_timeout(monkeypatch):
    from Fuser.auto_agent import AutoKernelRouter

    seen: dict = {}

    class FakeAgent:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def generate_kernel(self, **_kwargs):
            return {
                "success": True,
                "kernel_code": "def kernel_function():\n    return 1\n",
            }

        def cleanup(self):
            return None

    monkeypatch.setattr("Fuser.auto_agent.TritonKernelAgent", FakeAgent)
    router = AutoKernelRouter.__new__(AutoKernelRouter)
    router.ka_num_workers = 1
    router.ka_max_rounds = 1
    router.ka_model = "m"
    router.ka_high_reasoning = False
    router.platform_config = get_platform("rocm")
    router.no_cusolver = False
    router.test_timeout_s = None
    router.run_timeout_s = 1200
    router._solve_with_kernelagent("problem")
    assert seen["test_timeout_s"] is None
    assert resolve_test_timeout_s(seen["test_timeout_s"], "rocm") == 300
