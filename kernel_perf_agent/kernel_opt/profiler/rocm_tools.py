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

"""Locate ROCm command line tools such as ``rocprofv3`` and ``amd-smi``."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def find_rocm_tool(name: str) -> str | None:
    """Find a ROCm tool beside this Python, then on PATH, then ``/opt/rocm``.

    ROCm 10 and later install the tools beside the Python interpreter. That
    copy matches this PyTorch. A venv python is often a symlink, so the
    symlink's directory is checked first. The resolved interpreter is checked
    after PATH: on a system Python it can point at another ROCm's tools.
    ``/opt/rocm/bin`` is the layout from older ROCm.
    """
    sibling = Path(sys.executable).with_name(name)
    if sibling.is_file():
        return str(sibling)
    found = shutil.which(name)
    if found:
        return found
    resolved = Path(sys.executable).resolve().with_name(name)
    if resolved.is_file():
        return str(resolved)
    bundled = Path("/opt/rocm/bin") / name
    if bundled.is_file():
        return str(bundled)
    return None
