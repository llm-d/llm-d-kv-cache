# Copyright 2025 The llm-d Authors.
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

"""Environment and local cache helpers for model resolution."""

import asyncio
import concurrent.futures
import contextlib
import json
import logging
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_TOKENIZERS_DIR = str(Path(__file__).resolve().parent.parent / "tokenizers")

MODEL_CACHE_ALLOW_PATTERNS: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "params.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "tekken.json",
    "chat_template.jinja",
    "chat_template.json",
    "additional_chat_templates/*.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "image_processor_config.json",
    "video_preprocessor_config.json",
    "feature_extractor_config.json",
)

_SINGLE_FILE_TOKENIZER_ARTIFACTS = (
    "tokenizer.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "tekken.json",
)
_BPE_TOKENIZER_ARTIFACTS = ("vocab.json", "merges.txt")
_REQUIRED_PROCESSOR_CONFIGS = ("preprocessor_config.json", "processor_config.json")
_PROCESSOR_CONFIG_FILES = (
    *_REQUIRED_PROCESSOR_CONFIGS,
    "image_processor_config.json",
    "video_preprocessor_config.json",
    "feature_extractor_config.json",
)
_MULTIMODAL_CONFIG_KEYS = (
    "vision_config",
    "visual",
    "vision_tower",
    "mm_vision_tower",
    "mm_projector_type",
    "audio_config",
    "video_config",
    "image_token_id",
    "image_token_index",
    "video_token_id",
    "audio_token_id",
    "image_grid_pinpoints",
    "vision_feature_layer",
    "perception_config",
    "vision_encoder_config",
    "audio_encoder_config",
    "projector_config",
    "num_mel_bins",
)
_MULTIMODAL_MODEL_TYPES = frozenset({"whisper", "qwen2_5_omni", "qwen2_audio"})
_MULTIMODAL_AUTO_MAP_KEYS = (
    "AutoProcessor",
    "AutoImageProcessor",
    "AutoVideoProcessor",
    "AutoFeatureExtractor",
)
_NESTED_MULTIMODAL_SECTIONS = ("thinker_config", "talker_config")
_HF_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_](?:[A-Za-z0-9._-]*[A-Za-z0-9_])?$")
_HF_MAX_REPO_NAME_LEN = 96
_warned_modelscope_conflicts: set[str] = set()


RENDERER_CAP_COMPLETION = 0  # template-free local cache: completions only
RENDERER_CAP_CHAT = 1  # processor-only renderer: completions + ordinary chat
RENDERER_CAP_FULL = 2  # full chat + tool-capable renderer: terminal state


def _default_is_template_resolution_error(exc: Exception) -> bool:
    return type(exc).__name__ == "ChatTemplateResolutionError"


class CompletionOnlyFallbackRender:
    """Wrap a partial local renderer with monotonic single-flight native upgrades."""

    def __init__(
        self,
        fallback_render: Any,
        upgrade_fn: Callable[[], tuple[Any, int] | Any],
        *,
        initial_capability: int = RENDERER_CAP_COMPLETION,
        is_template_resolution_error: Callable[[Exception], bool] | None = None,
    ) -> None:
        self._renderer = fallback_render
        self._upgrade_fn = upgrade_fn
        self._capability = initial_capability
        self._is_template_resolution_error = (
            is_template_resolution_error or _default_is_template_resolution_error
        )
        self._inflight: concurrent.futures.Future[tuple[Any | None, int]] | None = None
        self._state_lock = threading.Lock()

    def _start_or_join_upgrade(
        self, observed_cap: int
    ) -> tuple[
        Any | None, int, concurrent.futures.Future[tuple[Any | None, int]] | None
    ]:
        with self._state_lock:
            if self._capability > observed_cap:
                return self._renderer, self._capability, None
            if self._inflight is not None:
                return None, self._capability, self._inflight
            fut: concurrent.futures.Future[tuple[Any | None, int]] = (
                concurrent.futures.Future()
            )
            self._inflight = fut

        def _worker() -> None:
            cand_render: Any | None = None
            cand_cap = RENDERER_CAP_COMPLETION
            succeeded = False
            try:
                raw = self._upgrade_fn()
                if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], int):
                    cand_render, cand_cap = raw
                elif raw is not None:
                    cand_render, cand_cap = raw, RENDERER_CAP_FULL
                succeeded = cand_render is not None
            except Exception as exc:
                logger.debug("Chat renderer upgrade attempt failed: %s", exc)
            finally:
                with self._state_lock:
                    if (
                        succeeded
                        and cand_render is not None
                        and cand_cap > self._capability
                    ):
                        self._renderer = cand_render
                        self._capability = cand_cap
                    published: tuple[Any | None, int] = (
                        (self._renderer, self._capability)
                        if succeeded
                        else (None, self._capability)
                    )
                    if self._inflight is fut:
                        self._inflight = None
                if not fut.done():
                    fut.set_result(published)

        try:
            threading.Thread(
                target=_worker, name="renderer-upgrade", daemon=True
            ).start()
        except Exception as exc:
            logger.debug("Failed to start chat renderer upgrade thread: %s", exc)
            with self._state_lock:
                cap = self._capability
                if self._inflight is fut:
                    self._inflight = None
            if not fut.done():
                fut.set_result((None, cap))
        return None, observed_cap, fut

    @staticmethod
    async def _await_shared_future(
        fut: concurrent.futures.Future[tuple[Any | None, int]],
    ) -> tuple[Any | None, int]:
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[tuple[Any | None, int]] = loop.create_future()

        def _resolve(
            done_fut: concurrent.futures.Future[tuple[Any | None, int]],
        ) -> None:
            if waiter.done() or loop.is_closed():
                return
            try:
                res = done_fut.result()
            except Exception:
                res = (None, RENDERER_CAP_COMPLETION)
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    lambda: waiter.set_result(res) if not waiter.done() else None
                )

        fut.add_done_callback(_resolve)
        return await waiter

    async def _upgrade_from(self, observed_cap: int) -> tuple[Any | None, int]:
        target, new_cap, inflight = self._start_or_join_upgrade(observed_cap)
        if inflight is not None:
            return await self._await_shared_future(inflight)
        return target, new_cap

    async def render_completion_request(self, request: Any) -> Any:
        with self._state_lock:
            target = self._renderer
        return await target.render_completion_request(request)

    async def render_chat_request(self, request: Any) -> Any:
        with self._state_lock:
            target = self._renderer
            observed_cap = self._capability
        try:
            return await target.render_chat_request(request)
        except Exception as exc:
            if (
                observed_cap >= RENDERER_CAP_FULL
                or not self._is_template_resolution_error(exc)
            ):
                raise
            upgraded_render, new_cap = await self._upgrade_from(observed_cap)
            if upgraded_render is not None and new_cap > observed_cap:
                return await upgraded_render.render_chat_request(request)
            raise


def is_modelscope_enabled() -> bool:
    """Return True when USE_MODELSCOPE is enabled (case-insensitive, trimmed)."""
    return os.getenv("USE_MODELSCOPE", "false").strip().lower() == "true"


def configure_modelscope_env() -> None:
    """Propagate USE_MODELSCOPE to VLLM_USE_MODELSCOPE before vLLM is imported."""
    if not is_modelscope_enabled():
        return
    existing = os.getenv("VLLM_USE_MODELSCOPE")
    if existing is None or not existing.strip():
        os.environ["VLLM_USE_MODELSCOPE"] = "True"
        return
    if existing.lower() != "true" and existing not in _warned_modelscope_conflicts:
        _warned_modelscope_conflicts.add(existing)
        logger.warning(
            "USE_MODELSCOPE is true, but VLLM_USE_MODELSCOPE is explicitly set to %r; "
            "vLLM only treats 'true' (case-insensitive, without surrounding whitespace) as enabled, "
            "preserving explicit VLLM_USE_MODELSCOPE value.",
            existing,
        )


def _is_explicit_path_or_uri(model_name: str) -> bool:
    return (
        os.path.isabs(model_name)
        or model_name.startswith((".", "~"))
        or model_name.endswith(("/", "\\"))
        or "://" in model_name
        or os.path.isdir(model_name)
    )


def _is_within_base(base_real: str, target_real: str) -> bool:
    try:
        return (
            os.path.commonpath([base_real, target_real]) == base_real
            and target_real != base_real
        )
    except ValueError:
        return False


def _read_json_dict(path: str) -> dict[str, Any] | None:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _read_text(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except (OSError, UnicodeDecodeError):
        return None


def _list_confined_additional_templates(
    model_dir: str, base_real: str
) -> tuple[bool, list[str]]:
    """Confine every entry (including hidden) in additional_chat_templates/ and list *.jinja."""
    act_dir = os.path.join(model_dir, "additional_chat_templates")
    if not os.path.lexists(act_dir):
        return True, []
    act_real = os.path.realpath(act_dir)
    if not _is_within_base(base_real, act_real):
        logger.warning(
            "Escaping additional_chat_templates in %r; falling back.", model_dir
        )
        return False, []
    if not os.path.isdir(act_real):
        return True, []
    try:
        entries = os.listdir(act_real)
    except OSError:
        return False, []
    for entry in entries:
        target_real = os.path.realpath(os.path.join(act_real, entry))
        if not _is_within_base(base_real, target_real):
            logger.warning(
                "Entry %r in %r escapes TOKENIZERS_DIR %r; falling back.",
                entry,
                act_real,
                base_real,
            )
            return False, []
    return True, sorted(e for e in entries if e.endswith(".jinja"))


def _top_level_entries_confined(model_dir: str, base_real: str) -> bool:
    """Verify every non-hidden top-level entry in model_dir stays inside base_real."""
    try:
        entries = os.listdir(model_dir)
    except OSError:
        return False
    for entry in entries:
        if entry.startswith("."):
            continue
        target_real = os.path.realpath(os.path.join(model_dir, entry))
        if not _is_within_base(base_real, target_real):
            logger.warning(
                "Entry %r in %r escapes TOKENIZERS_DIR %r; falling back.",
                entry,
                model_dir,
                base_real,
            )
            return False
    return True


def _inspect_chat_template(value: Any) -> tuple[bool, bool]:
    """Return (valid_structure, has_usable_default) per transformers template rules."""
    if value is None:
        return True, False
    if isinstance(value, str):
        return True, bool(value.strip())
    if isinstance(value, dict):
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
            return False, False
        if "tool_use" in value and not value["tool_use"].strip():
            return False, False
        return True, "default" in value and bool(value["default"].strip())
    if isinstance(value, list):
        if not value:
            return False, False
        mapping: dict[str, str] = {}
        for item in value:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("name"), str)
                or not item["name"].strip()
                or not isinstance(item.get("template"), str)
            ):
                return False, False
            mapping[item["name"]] = item["template"]
        if "tool_use" in mapping and not mapping["tool_use"].strip():
            return False, False
        return True, "default" in mapping and bool(mapping["default"].strip())
    return False, False


def _has_truthy_indicator(value: Any) -> bool:
    if value is None or value is False:
        return False
    return True if isinstance(value, int | float) else bool(value)


def _is_multimodal_config(config_data: dict[str, Any]) -> bool:
    sections = [config_data]
    for key in _NESTED_MULTIMODAL_SECTIONS:
        nested = config_data.get(key)
        if isinstance(nested, dict):
            sections.append(nested)
    for section in sections:
        if any(_has_truthy_indicator(section.get(k)) for k in _MULTIMODAL_CONFIG_KEYS):
            return True
        if (
            str(section.get("model_type") or "").strip().lower()
            in _MULTIMODAL_MODEL_TYPES
        ):
            return True
        auto_map = section.get("auto_map")
        if isinstance(auto_map, dict) and any(
            _has_truthy_indicator(auto_map.get(k)) for k in _MULTIMODAL_AUTO_MAP_KEYS
        ):
            return True
    return False


def _is_valid_auto_map_ref(ref: Any, model_dir: str) -> bool:
    if (
        not isinstance(ref, str)
        or not ref
        or "\x00" in ref
        or any(ch.isspace() for ch in ref)
    ):
        return False
    if "--" in ref:
        if ref.count("--") != 1:
            return False
        repo_id, _, cls_ref = ref.partition("--")
        repo_parts = repo_id.split("/")
        if (
            not (1 <= len(repo_parts) <= 2)
            or len(repo_parts[-1]) > _HF_MAX_REPO_NAME_LEN
            or repo_id.endswith(".git")
            or not all(
                _HF_REPO_SEGMENT_RE.match(p) and ".." not in p for p in repo_parts
            )
        ):
            return False
        mod_parts = cls_ref.split(".")
        return len(mod_parts) == 2 and all(p.isidentifier() for p in mod_parts)
    mod_parts = ref.split(".")
    if len(mod_parts) != 2 or not all(p.isidentifier() for p in mod_parts):
        return False
    return os.path.isfile(os.path.join(model_dir, f"{mod_parts[0]}.py"))


def _validate_auto_map_modules(
    config_dict: dict[str, Any],
    model_dir: str,
    *,
    is_tokenizer_config: bool = False,
) -> bool:
    auto_map = config_dict.get("auto_map")
    if auto_map is None:
        return True
    if is_tokenizer_config and isinstance(auto_map, list | tuple):
        auto_map = {"AutoTokenizer": auto_map}
    if not isinstance(auto_map, dict):
        return False
    for key, value in auto_map.items():
        if key == "AutoTokenizer":
            if (
                not isinstance(value, list | tuple)
                or len(value) != 2
                or any(item is not None and not isinstance(item, str) for item in value)
            ):
                return False
            refs = [item for item in value if item is not None]
            if not refs or not all(
                _is_valid_auto_map_ref(ref, model_dir) for ref in refs
            ):
                return False
        elif not isinstance(value, str) or not _is_valid_auto_map_ref(value, model_dir):
            return False
    return True


def _check_chat_templates(
    model_dir: str,
    tok_cfg: dict[str, Any] | None,
    act_jinja: list[str],
    *,
    is_multimodal: bool,
    has_compat_processor: bool,
    require_chat_template: bool,
) -> bool:
    ct_json: dict[str, Any] | None = None
    ct_json_path = os.path.join(model_dir, "chat_template.json")
    if os.path.lexists(ct_json_path):
        ct_json = _read_json_dict(ct_json_path)
        if ct_json is None:
            return False

    file_templates: dict[str, str] = {}
    jinja_path = os.path.join(model_dir, "chat_template.jinja")
    if os.path.lexists(jinja_path):
        text = _read_text(jinja_path)
        if text is None:
            return False
        file_templates["default"] = text
    act_dir = os.path.join(model_dir, "additional_chat_templates")
    for entry in act_jinja:
        text = _read_text(os.path.join(act_dir, entry))
        if text is None:
            return False
        file_templates[entry[:-6]] = text

    if file_templates:
        if require_chat_template and is_multimodal and len(file_templates) > 1:
            logger.info(
                "Skipping cache %r: multimodal model has multiple file templates.",
                model_dir,
            )
            return False
        if "tool_use" in file_templates and not file_templates["tool_use"].strip():
            logger.info(
                "Skipping cache %r: blank tool_use chat template.",
                model_dir,
            )
            return False
        has_default = "default" in file_templates and bool(
            file_templates["default"].strip()
        )
    else:
        has_default = False
        if tok_cfg is not None:
            valid_inline, has_default = _inspect_chat_template(
                tok_cfg.get("chat_template")
            )
            if not valid_inline:
                return False
        if (
            not has_default
            and is_multimodal
            and has_compat_processor
            and ct_json is not None
        ):
            ct_val = ct_json.get("chat_template")
            if ct_val is not None:
                if not isinstance(ct_val, str):
                    return False
                has_default = bool(ct_val.strip())

    if require_chat_template and not has_default:
        logger.info(
            "Skipping partial cache %r: no usable default chat template.", model_dir
        )
        return False
    return True


def _has_usable_model_assets(
    model_dir: str, base_real: str, *, require_chat_template: bool = True
) -> bool:
    """Return True if model_dir contains confined, complete assets for rendering."""
    if not os.path.isdir(model_dir) or not _top_level_entries_confined(
        model_dir, base_real
    ):
        return False
    act_ok, act_jinja = _list_confined_additional_templates(model_dir, base_real)
    if not act_ok:
        return False

    config_data = _read_json_dict(os.path.join(model_dir, "config.json"))
    if config_data is None:
        return False

    has_tokenizer = any(
        os.path.isfile(os.path.join(model_dir, a))
        for a in _SINGLE_FILE_TOKENIZER_ARTIFACTS
    ) or all(
        os.path.isfile(os.path.join(model_dir, a)) for a in _BPE_TOKENIZER_ARTIFACTS
    )
    if not has_tokenizer:
        return False

    tok_cfg: dict[str, Any] | None = None
    tok_cfg_path = os.path.join(model_dir, "tokenizer_config.json")
    if os.path.lexists(tok_cfg_path):
        tok_cfg = _read_json_dict(tok_cfg_path)
        if tok_cfg is None:
            return False

    processor_configs: dict[str, dict[str, Any]] = {}
    for filename in _PROCESSOR_CONFIG_FILES:
        proc_path = os.path.join(model_dir, filename)
        if os.path.lexists(proc_path):
            parsed = _read_json_dict(proc_path)
            if parsed is None:
                return False
            processor_configs[filename] = parsed

    has_compat_processor = any(
        fn in processor_configs for fn in _REQUIRED_PROCESSOR_CONFIGS
    )
    is_multimodal = _is_multimodal_config(config_data)
    if is_multimodal and not has_compat_processor:
        logger.info(
            "Skipping partial multimodal cache %r: missing processor config.", model_dir
        )
        return False

    if not _check_chat_templates(
        model_dir,
        tok_cfg,
        act_jinja,
        is_multimodal=is_multimodal,
        has_compat_processor=has_compat_processor,
        require_chat_template=require_chat_template,
    ):
        return False

    if not all(
        _validate_auto_map_modules(cfg, model_dir)
        for cfg in (config_data, *processor_configs.values())
    ):
        return False
    return tok_cfg is None or _validate_auto_map_modules(
        tok_cfg, model_dir, is_tokenizer_config=True
    )


def resolve_local_model_path(
    model_name: str,
    tokenizers_dir: str | None = None,
    *,
    require_chat_template: bool = True,
) -> str:
    """Resolve model_name to a confined local cache directory when complete assets exist."""
    if not model_name or not model_name.strip() or "\x00" in model_name:
        return model_name
    if _is_explicit_path_or_uri(model_name):
        return model_name
    if any(part in (".", "..") for part in model_name.replace("\\", "/").split("/")):
        logger.warning("Ignoring traversal segments in model name %r.", model_name)
        return model_name

    if tokenizers_dir is None:
        env_dir = os.getenv("TOKENIZERS_DIR")
        if env_dir and "\x00" in env_dir:
            return model_name
        base_dir = env_dir if env_dir and env_dir.strip() else DEFAULT_TOKENIZERS_DIR
    else:
        if not tokenizers_dir.strip() or "\x00" in tokenizers_dir:
            return model_name
        base_dir = tokenizers_dir

    base_real = os.path.realpath(base_dir)
    cand_real = os.path.realpath(os.path.join(base_real, model_name))
    if not _is_within_base(base_real, cand_real):
        logger.warning(
            "Cache path for %r escapes %r; falling back.", model_name, base_real
        )
        return model_name
    if not _has_usable_model_assets(
        cand_real, base_real, require_chat_template=require_chat_template
    ):
        return model_name

    logger.info("Using cached model files for %s from %s", model_name, cand_real)
    return cand_real
