# Copyright 2026 The llm-d Authors.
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

"""Renderer service wrapping vLLM's OpenAIServingRender for chat completion preprocessing."""

import logging
import threading

from .model_env import (
    RENDERER_CAP_CHAT,
    RENDERER_CAP_COMPLETION,
    RENDERER_CAP_FULL,
    CompletionOnlyFallbackRender,
    configure_modelscope_env,
    resolve_local_model_path,
)

configure_modelscope_env()

from vllm.config import VllmConfig  # noqa: E402
from vllm.config.device import DeviceConfig  # noqa: E402
from vllm.engine.arg_utils import AsyncEngineArgs  # noqa: E402
from vllm.entrypoints.openai.chat_completion.protocol import (  # noqa: E402
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.completion.protocol import CompletionRequest  # noqa: E402
from vllm.entrypoints.openai.engine.protocol import ErrorResponse  # noqa: E402
from vllm.entrypoints.openai.models.protocol import BaseModelPath  # noqa: E402
from vllm.entrypoints.openai.models.serving import OpenAIModelRegistry  # noqa: E402
from vllm.entrypoints.serve.render.serving import OpenAIServingRender  # noqa: E402
from vllm.plugins.io_processors import get_io_processor  # noqa: E402
from vllm.renderers import renderer_from_config  # noqa: E402


class RendererError(Exception):
    pass


class RendererService:
    """Wraps OpenAIServingRender for CPU-only chat preprocessing.

    Lazily loads one OpenAIServingRender per model; thread-safe.
    """

    def __init__(self):
        self._renderers: dict = {}  # model_name -> OpenAIServingRender
        self._lock = threading.Lock()

    def load_renderer(self, model_name: str, chat_template: str | None = None) -> bool:
        """Load (or no-op if already loaded) a renderer for model_name."""
        with self._lock:
            if model_name in self._renderers:
                return True

            try:
                self._renderers[model_name] = self._build_serving_render(
                    model_name, chat_template
                )
                logging.info("Renderer loaded for model: %s", model_name)
                return True
            except Exception as e:
                logging.error(
                    "Failed to load renderer for model %s: %s",
                    model_name,
                    e,
                    exc_info=True,
                )
                return False

    @staticmethod
    def _compile_chat_template(template: str) -> None:
        try:
            from transformers.utils.chat_template_utils import _compile_jinja_template
        except ImportError:
            try:
                import jinja2.sandbox
            except ImportError:
                return
            jinja2.sandbox.ImmutableSandboxedEnvironment(
                extensions=["jinja2.ext.loopcontrols"]
            ).from_string(template)
            return
        _compile_jinja_template(template)

    @staticmethod
    def _load_fallback_chat_template(model_config, tokenizer) -> str | None:
        from vllm.transformers_utils.chat_templates import (
            get_chat_template_fallback_path,
        )

        fallback = get_chat_template_fallback_path(
            model_type=model_config.hf_config.model_type,
            tokenizer_name_or_path=tokenizer.name_or_path,
        )
        if fallback is None:
            return None
        try:
            from vllm.entrypoints.chat_utils import load_chat_template

            fallback_tpl = load_chat_template(fallback)
        except ImportError:
            from pathlib import Path

            fallback_tpl = Path(fallback).read_text(encoding="utf-8")
        if not isinstance(fallback_tpl, str) or not fallback_tpl.strip():
            raise ValueError(
                f"Cached model {model_config.model!r} fallback chat template is empty"
            )
        return fallback_tpl

    @staticmethod
    def _validate_cached_renderer(
        model_config,
        renderer,
        chat_template: str | None,
        *,
        require_chat_template: bool,
        require_tool_template: bool = False,
    ) -> bool:
        processor = None
        if getattr(model_config, "is_multimodal_model", False):
            mm_processor = getattr(renderer, "mm_processor", None)
            get_hf_processor = getattr(
                getattr(mm_processor, "info", None), "get_hf_processor", None
            )
            if callable(get_hf_processor):
                processor = get_hf_processor()
            else:
                from vllm.transformers_utils.processor import (
                    cached_processor_from_config,
                )

                processor = cached_processor_from_config(model_config)

        if not (require_chat_template or require_tool_template) or not callable(
            getattr(renderer, "get_tokenizer", None)
        ):
            return True

        tokenizer = None
        effective_template: str | None = None
        if require_chat_template:
            proc_tpl = getattr(processor, "chat_template", None)
            if proc_tpl is not None:
                if not isinstance(proc_tpl, str) or not proc_tpl.strip():
                    raise ValueError(
                        f"Cached model {model_config.model!r} processor has invalid "
                        f"default chat_template ({type(proc_tpl).__name__})"
                    )
                effective_template = proc_tpl
            else:
                tokenizer = renderer.get_tokenizer()
                try:
                    resolved = tokenizer.get_chat_template(chat_template, tools=None)
                except Exception:
                    resolved = None
                if isinstance(resolved, str) and resolved.strip():
                    effective_template = resolved
                elif resolved is not None:
                    raise ValueError(
                        f"Cached model {model_config.model!r} tokenizer has invalid "
                        f"default chat_template ({type(resolved).__name__})"
                    )
                else:
                    effective_template = RendererService._load_fallback_chat_template(
                        model_config, tokenizer
                    )
                    if effective_template is None:
                        raise ValueError(
                            f"Cached model {model_config.model!r} has no usable default chat template"
                        )
            RendererService._compile_chat_template(effective_template)

        # Match vllm/renderers/hf.py:109-140: tool requests skip processor.chat_template
        # and resolve directly from the tokenizer (preferring "tool_use") or fallbacks.
        if tokenizer is None:
            tokenizer = renderer.get_tokenizer()

        raw_tool_tpl: str | None = None
        raw_tok_ct = getattr(tokenizer, "chat_template", None)
        if raw_tok_ct is None:
            raw_tok_ct = getattr(
                getattr(tokenizer, "tokenizer", None), "chat_template", None
            )
        if isinstance(raw_tok_ct, dict) and "tool_use" in raw_tok_ct:
            candidate = raw_tok_ct["tool_use"]
            if not isinstance(candidate, str) or not candidate.strip():
                raise ValueError(
                    f"Cached model {model_config.model!r} has invalid tokenizer "
                    f"tool_use chat_template ({type(candidate).__name__})"
                )
            raw_tool_tpl = candidate
            if raw_tool_tpl != effective_template:
                RendererService._compile_chat_template(raw_tool_tpl)

        tool_probe = [{"type": "function", "function": {"name": "_probe"}}]
        try:
            tool_resolved = tokenizer.get_chat_template(chat_template, tools=tool_probe)
        except Exception:
            tool_resolved = None

        if tool_resolved is not None:
            if not isinstance(tool_resolved, str) or not tool_resolved.strip():
                raise ValueError(
                    f"Cached model {model_config.model!r} tokenizer has invalid "
                    f"tool chat_template ({type(tool_resolved).__name__})"
                )
            if tool_resolved != effective_template and tool_resolved != raw_tool_tpl:
                RendererService._compile_chat_template(tool_resolved)
            has_tokenizer_tool_template = True
        else:
            fallback_tpl = RendererService._load_fallback_chat_template(
                model_config, tokenizer
            )
            if fallback_tpl is not None:
                if fallback_tpl != effective_template and fallback_tpl != raw_tool_tpl:
                    RendererService._compile_chat_template(fallback_tpl)
                has_tokenizer_tool_template = True
            else:
                has_tokenizer_tool_template = False

        if require_tool_template and not has_tokenizer_tool_template:
            raise ValueError(
                f"Cached model {model_config.model!r} has no usable tokenizer "
                "chat template for tool requests"
            )
        return has_tokenizer_tool_template

    def _build_serving_render_for_path(
        self,
        model_name: str,
        model_path: str,
        chat_template: str | None,
        *,
        validate_cache: bool = False,
        require_chat_template: bool = True,
        require_tool_template: bool = False,
        validation_state: dict[str, bool] | None = None,
    ):
        engine_args = AsyncEngineArgs(model=model_path, trust_remote_code=True)
        model_config = engine_args.create_model_config()
        vllm_config = VllmConfig(
            model_config=model_config, device_config=DeviceConfig(device="cpu")
        )
        renderer = renderer_from_config(vllm_config)
        io_processor = get_io_processor(vllm_config, renderer)
        if validate_cache:
            has_tool_template = self._validate_cached_renderer(
                model_config,
                renderer,
                chat_template,
                require_chat_template=require_chat_template,
                require_tool_template=require_tool_template,
            )
            if validation_state is not None:
                validation_state["has_tokenizer_tool_template"] = has_tool_template

        model_registry = OpenAIModelRegistry(
            model_config=model_config,
            base_model_paths=[BaseModelPath(name=model_name, model_path=model_path)],
        )

        return OpenAIServingRender(
            model_config=model_config,
            renderer=renderer,
            io_processor=io_processor,
            model_registry=model_registry,
            request_logger=None,
            chat_template=chat_template,
            chat_template_content_format="auto",
            enable_auto_tools=True,
        )

    @staticmethod
    def _is_chat_template_resolution_error(exc: Exception) -> bool:
        try:
            from vllm.entrypoints.chat_utils import ChatTemplateResolutionError
        except ImportError:
            return type(exc).__name__ == "ChatTemplateResolutionError"
        return isinstance(exc, ChatTemplateResolutionError)

    def _build_native_upgrade_candidate(
        self, model_name: str, chat_template: str | None
    ) -> tuple[OpenAIServingRender, int]:
        validation_state: dict[str, bool] = {}
        serving_render = self._build_serving_render_for_path(
            model_name,
            model_name,
            chat_template,
            validate_cache=True,
            require_chat_template=True,
            validation_state=validation_state,
        )
        capability = (
            RENDERER_CAP_FULL
            if validation_state.get("has_tokenizer_tool_template", True)
            else RENDERER_CAP_CHAT
        )
        return serving_render, capability

    def _wrap_with_capability_upgrade(
        self,
        serving_render: OpenAIServingRender,
        capability: int,
        model_name: str,
        chat_template: str | None,
    ):
        if capability >= RENDERER_CAP_FULL:
            return serving_render
        return CompletionOnlyFallbackRender(
            serving_render,
            lambda: self._build_native_upgrade_candidate(model_name, chat_template),
            initial_capability=capability,
            is_template_resolution_error=self._is_chat_template_resolution_error,
        )

    def _build_serving_render(self, model_name: str, chat_template: str | None):
        require_chat_template = not (chat_template and chat_template.strip())
        resolved_model_path = resolve_local_model_path(
            model_name,
            require_chat_template=require_chat_template,
        )
        if resolved_model_path != model_name:
            try:
                validation_state: dict[str, bool] = {}
                serving_render = self._build_serving_render_for_path(
                    model_name,
                    resolved_model_path,
                    chat_template,
                    validate_cache=True,
                    require_chat_template=require_chat_template,
                    validation_state=validation_state,
                )
            except Exception as exc:
                logging.warning(
                    "Failed to initialize renderer for %s from cache %s (%s); "
                    "retrying native resolution.",
                    model_name,
                    resolved_model_path,
                    exc,
                )
                return self._build_serving_render_for_path(
                    model_name, model_name, chat_template
                )
            capability = (
                RENDERER_CAP_FULL
                if not require_chat_template
                or validation_state.get("has_tokenizer_tool_template", True)
                else RENDERER_CAP_CHAT
            )
            return self._wrap_with_capability_upgrade(
                serving_render, capability, model_name, chat_template
            )

        try:
            return self._build_serving_render_for_path(
                model_name, model_name, chat_template
            )
        except Exception as native_exc:
            if not require_chat_template:
                raise
            fallback_path = resolve_local_model_path(
                model_name, require_chat_template=False
            )
            if fallback_path == model_name:
                raise
            try:
                fallback_render = self._build_serving_render_for_path(
                    model_name,
                    fallback_path,
                    chat_template,
                    validate_cache=True,
                    require_chat_template=False,
                )
            except Exception:
                raise native_exc from None
            return self._wrap_with_capability_upgrade(
                fallback_render, RENDERER_CAP_COMPLETION, model_name, chat_template
            )

    def _get_renderer(self, model_name: str):
        if not self.load_renderer(model_name):
            raise RendererError(f"Failed to load renderer for model: {model_name}")
        return self._renderers[model_name]

    async def render_chat(self, request: ChatCompletionRequest, model_name: str):
        """Render an OpenAI chat completion request, returning a vLLM GenerateRequest."""
        serving_render = self._get_renderer(model_name)
        result = await serving_render.render_chat_request(request)
        if isinstance(result, ErrorResponse):
            raise RendererError(f"Render failed: {result.error.message}")
        return result

    async def render_completion(self, request: CompletionRequest, model_name: str):
        """Render an OpenAI completion request, returning a list of vLLM GenerateRequests."""
        serving_render = self._get_renderer(model_name)
        result = await serving_render.render_completion_request(request)
        if isinstance(result, ErrorResponse):
            raise RendererError(f"Render failed: {result.error.message}")
        return result
