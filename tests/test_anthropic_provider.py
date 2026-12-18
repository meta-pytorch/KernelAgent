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

"""Anthropic provider request construction for temperature and reasoning effort."""

from types import SimpleNamespace


def test_create_kwargs_keep_temperature_in_extra_body():
    from utils.providers.anthropic_provider import AnthropicProvider

    params = AnthropicProvider._create_kwargs(
        SimpleNamespace(get_max_tokens_limit=lambda _name: 8192),
        "claude-opus-4-6",
        [{"role": "user", "content": "hi"}],
        0.0,
        high_reasoning_effort=True,
    )
    assert params["extra_body"] == {"temperature": 0.0}
    assert "output_config" not in params


def test_get_response_forwards_temperature_once():
    from utils.providers.anthropic_provider import AnthropicProvider

    captured = {}

    class _Messages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(content=[SimpleNamespace(text="ok")])

    provider = AnthropicProvider.__new__(AnthropicProvider)
    provider.client = SimpleNamespace(messages=_Messages())
    provider.is_available = lambda: True
    provider.get_max_tokens_limit = lambda _name: 8192
    response = provider.get_response(
        "claude-opus-4-6",
        [{"role": "user", "content": "hi"}],
        temperature=0.8,
        high_reasoning_effort=True,
    )
    assert response.content == "ok"
    assert captured["extra_body"] == {"temperature": 0.8}
    assert "temperature" not in captured
    assert "output_config" not in captured
