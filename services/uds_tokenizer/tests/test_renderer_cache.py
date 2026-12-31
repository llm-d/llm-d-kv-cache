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

"""Offline coverage of renderer cache resolution, upgrades and ModelScope."""

import asyncio
import importlib
import inspect
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

import pytest
from tokenizer_service import model_env

resolve = model_env.resolve_local_model_path
CompletionOnlyFallbackRender = model_env.CompletionOnlyFallbackRender
COMPLETION = model_env.RENDERER_CAP_COMPLETION
CHAT, FULL = model_env.RENDERER_CAP_CHAT, model_env.RENDERER_CAP_FULL
SERVICE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SERVICE_DIR.parent.parent
TEST_MODEL_FIXTURE_DIR = REPO_ROOT / "pkg" / "tokenization" / "testdata" / "test-model"
HAS_VLLM = find_spec("vllm") is not None
HAS_HF_HUB = find_spec("huggingface_hub") is not None
HAS_MODELSCOPE = find_spec("modelscope") is not None
_TPL = "{% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}"
_requires_vllm = pytest.mark.skipif(not HAS_VLLM, reason="vllm is not installed")
_TOOLS = [{"type": "function"}]
_JSON_TPL = {"chat_template.json": {"chat_template": _TPL}}
_GLM = "zai-org/GLM-4.5-Air"
_GLM_FILES = {
    "config.json": {"model_type": "glm4_moe"},
    "tokenizer.json": {},
    "tokenizer_config.json": {"tokenizer_class": "PreTrainedTokenizerFast"},
}
_BASE = ("config.json", "tokenizer.json", "chat_template.jinja")
_MM_CFG = {"model_type": "qwen2_vl", "vision_config": {"hidden_size": 64}}
_TINY_QWEN_CFG = (
    dict(architectures=["Qwen2ForCausalLM"], model_type="qwen2", vocab_size=30522)
    | dict(hidden_size=64, intermediate_size=128, max_position_embeddings=512)
    | dict(num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    | dict(bos_token_id=101, eos_token_id=102, pad_token_id=0)
)


def _has_modelscope_hub_legacy_api() -> bool:
    mods = ("modelscope_hub", "modelscope_hub._legacy_api", "modelscope_hub._download")
    try:
        return HAS_MODELSCOPE and all(find_spec(m) is not None for m in mods)
    except ModuleNotFoundError:
        return False


def _write_files(model_dir: Path, files: dict[str, str | dict | list]) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        target = model_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(data if isinstance(data, str) else json.dumps(data), "utf-8")
    return model_dir


def _populate_dir(model_dir: Path, files: tuple[str, ...] = _BASE) -> Path:
    assets = {f: _TPL if f.endswith(".jinja") else {} for f in files}
    return _write_files(model_dir, assets)


def _write_offline_chat_model(model_dir: Path, *, jinja_only: bool = False) -> Path:
    # The checked-in BertForMaskedLM config cannot serve generative chat.
    _write_files(model_dir, {"config.json": _TINY_QWEN_CFG})
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = TEST_MODEL_FIXTURE_DIR / name
        if name != "special_tokens_map.json" or src.is_file():
            shutil.copy2(src, model_dir)
    if jinja_only:
        cfg = json.loads((model_dir / "tokenizer_config.json").read_text("utf-8"))
        (model_dir / "chat_template.jinja").write_text(cfg.pop("chat_template"))
        _write_files(model_dir, {"tokenizer_config.json": cfg})
    return model_dir


def _run_service_python(code: str, *, timeout: float = 30, **env_overrides: str) -> str:
    paths = (str(SERVICE_DIR), os.getenv("PYTHONPATH"))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)))
    env.pop("VLLM_USE_MODELSCOPE", None)
    env.update(env_overrides)
    cmd = [sys.executable, "-c", code]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    return proc.stdout.strip()


class ChatTemplateResolutionError(Exception):
    pass


class _FakeErrorResponse:
    def __init__(self, message):
        self.message = message


def _req(*, tools=None, tpl=None, kw=None) -> NS:
    return NS(tools=tools, chat_template=tpl, chat_template_kwargs=kw)


def _make_tok(raw_ct, default_tpl, tool_tpl=None, *, raise_tool=False) -> NS:
    def get_ct(chat_tpl, tools=None):
        if tools is not None and raise_tool:
            raise ValueError("no tool template")
        return default_tpl if tools is None else tool_tpl

    return NS(name_or_path="t", chat_template=raw_ct, get_chat_template=get_ct)


class _FakeRender:
    def __init__(self, tag, cap=FULL, tokens=None):
        self.tag, self.cap, self.tokens = tag, cap, tokens

    async def render_completion_request(self, req):
        return self.tokens if self.tokens is not None else f"{self.tag}:cmpl:{req}"

    async def render_chat_request(self, req):
        if req == "untrusted":
            return _FakeErrorResponse("refused")
        if req == "boom":
            raise RuntimeError("bad request")
        if isinstance(req, NS):
            kw = req.chat_template_kwargs or {}
            if req.chat_template is not None or kw.get("chat_template") is not None:
                msg = "Refused request with untrusted chat template."
                return _FakeErrorResponse(msg)
            tools = kw.get("tools", req.tools)
            if self.cap == CHAT and tools is not None:
                raise ChatTemplateResolutionError("no tool template")
            req = repr(tools)
        if self.cap < CHAT:
            raise ChatTemplateResolutionError("no template")
        return self.tokens if self.tokens is not None else f"{self.tag}:chat:{req}"


def _renderer(tok, proc=_TPL, cap=FULL):
    info = NS(get_hf_processor=lambda: NS(chat_template=proc))
    return NS(mm_processor=NS(info=info), get_tokenizer=lambda: tok, cap=cap)


def _install_stub_pkg(monkeypatch, fullname: str, **attrs) -> ModuleType:
    parent = fullname.rpartition(".")[0]
    if parent and parent not in sys.modules:
        _install_stub_pkg(monkeypatch, parent)
    mod = ModuleType(fullname)
    vars(mod).update(__path__=[], **attrs)
    monkeypatch.setitem(sys.modules, fullname, mod)
    return mod


def _unload(name):
    sys.modules.pop(f"tokenizer_service.{name}", None)
    vars(sys.modules["tokenizer_service"]).pop(name, None)


@pytest.fixture
def stub_renderer(monkeypatch, tmp_path):
    monkeypatch.setenv("TOKENIZERS_DIR", str(tmp_path))
    monkeypatch.setenv("USE_MODELSCOPE", "false")
    monkeypatch.delenv("VLLM_USE_MODELSCOPE", raising=False)
    registry = Mock(side_effect=NS)
    renders = defaultdict(lambda: NS(cap=FULL))
    s = NS(root=tmp_path, calls=[], fail_models=set(), renderers=renders)
    s.registries = registry.call_args_list

    def engine(model, **kwargs):
        s.calls.append(dict(model=model, **kwargs))
        if model in s.fail_models:
            raise ValueError(model)
        mm = "vl" in Path(model).name
        cfg = NS(model=model, is_multimodal_model=mm, hf_config=NS(model_type="vl"))
        return NS(create_model_config=lambda: cfg)

    def serving(model_registry, renderer, **kwargs):
        path = model_registry.base_model_paths[0].model_path
        result = _FakeRender(path, renderer.cap, {"model": path})
        result.render_completion_request = AsyncMock(return_value=[result.tokens])
        return result

    stubs = {
        "config": ("VllmConfig", NS),
        "config.device": ("DeviceConfig", NS),
        "engine.arg_utils": ("AsyncEngineArgs", engine),
        "entrypoints.openai.models.protocol": ("BaseModelPath", NS),
        "entrypoints.openai.models.serving": ("OpenAIModelRegistry", registry),
        "entrypoints.serve.render.serving": ("OpenAIServingRender", serving),
        "entrypoints.openai.engine.protocol": ("ErrorResponse", _FakeErrorResponse),
        "plugins.io_processors": ("get_io_processor", lambda *_: None),
        "renderers": ("renderer_from_config", lambda c: renders[c.model_config.model]),
    }
    name = "tokenizer_service.renderer"
    cold = not HAS_VLLM and name not in sys.modules
    stub = partial(_install_stub_pkg, monkeypatch)
    if cold:
        for path, (key, value) in stubs.items():
            stub("vllm." + path, **{key: value})
        api = "vllm.entrypoints.openai."
        stub(api + "chat_completion.protocol", ChatCompletionRequest=NS)
        stub(api + "completion.protocol", CompletionRequest=NS)
    try:
        s.mod = importlib.import_module(name)
        if not cold:
            for key, value in stubs.values():
                monkeypatch.setattr(s.mod, key, value)
        s.ct_mod = stub("vllm.transformers_utils.chat_templates")
        s.ct_mod.get_chat_template_fallback_path = lambda **_: None
        s.proc_mod = stub("vllm.transformers_utils.processor")
        s.proc_mod.cached_processor_from_config = lambda cfg: NS(chat_template=_TPL)
        s.chat_utils_mod = stub("vllm.entrypoints.chat_utils")
        s.chat_utils_mod.ChatTemplateResolutionError = ChatTemplateResolutionError
        s.chat_utils_mod.load_chat_template = lambda p: Path(p).read_text("utf-8")
        yield s
    finally:
        if cold:
            _unload("renderer")


@pytest.fixture
def stub_tokenizer(monkeypatch, tmp_path):
    monkeypatch.setenv("TOKENIZERS_DIR", str(tmp_path))
    captured, seen = {}, []

    def download(src, model, local_dir, allow_patterns):
        captured[src] = allow_patterns
        seen.append(src)
        if src == "hf":
            _write_files(Path(local_dir), {**_GLM_FILES, "chat_template.jinja": _TPL})

    real = HAS_MODELSCOPE and HAS_HF_HUB and find_spec("transformers")
    try:
        with monkeypatch.context() as mp:
            if not real:
                stub = partial(_install_stub_pkg, mp)
                tf = stub("transformers", AutoTokenizer=NS(from_pretrained=None))
                tf.PreTrainedTokenizer = tf.PreTrainedTokenizerFast = object
                stub("transformers.tokenization_utils_base", BatchEncoding=dict)
                stub("modelscope", snapshot_download=None)
                stub("huggingface_hub", snapshot_download=None)
            mod = importlib.import_module("tokenizer_service.tokenizer")
        monkeypatch.setattr(mod, "snapshot_download", partial(download, "ms"))
        monkeypatch.setattr(mod, "hf_snapshot_download", partial(download, "hf"))
        monkeypatch.setattr(mod.AutoTokenizer, "from_pretrained", Mock())
        yield mod.TokenizerService(), captured, seen
    finally:
        if not real:
            _unload("tokenizer")


def _tc(ct):
    return {"tokenizer_config.json": {"chat_template": ct}}


def _mm(**extra):
    return {"config.json": _MM_CFG, "preprocessor_config.json": {}, **extra}


class TestResolveLocalModelPath:
    def test_basic_resolution_and_default_dir(self, tmp_path, monkeypatch):
        for name in ("org/model", "tiny-model"):
            model = _populate_dir(tmp_path / name)
            assert resolve(name, str(tmp_path)) == str(model.resolve())
        monkeypatch.setenv("TOKENIZERS_DIR", str(tmp_path))
        assert resolve("org/model") == str((tmp_path / "org/model").resolve())
        assert model_env.DEFAULT_TOKENIZERS_DIR == str(SERVICE_DIR / "tokenizers")

    def test_rejects_explicit_paths_uris_traversals_and_bad_roots(
        self, tmp_path, monkeypatch
    ):
        cache, uri = tmp_path / "cache", "s3://bucket/org/model"
        for name in ("local-model", "missing", "org/model", "real-model", uri):
            _populate_dir(cache / name)
        _populate_dir(tmp_path / "escape")
        local = _populate_dir(tmp_path / "cwd/local-model")
        monkeypatch.chdir(local.parent)
        monkeypatch.setenv("TOKENIZERS_DIR", str(cache))
        paths = (str(local), "local-model", "./local-model", "/does/not/exist")
        paths += ("./missing", "../missing", ".", "..", "~/missing", uri)
        paths += ("", "   ", "org/model\x00", "org/model/", "org/model\\")
        for name in paths + ("../escape", "org/../../escape", "org/../real-model"):
            assert resolve(name) == name
        for root in ("   ", "bad\x00base"):
            assert resolve("org/model", root) == "org/model"
        with patch.object(model_env.os, "getenv", return_value="bad\x00env"):
            assert resolve("org/model") == "org/model"

    def test_directory_and_symlink_confinement(self, tmp_path):
        cache = _populate_dir(tmp_path / "tok")
        real = _populate_dir(cache / "org/real-model")
        (cache / "org/evil").symlink_to(_populate_dir(tmp_path / "tok_evil/model"))
        (cache / "self").symlink_to(cache)
        (cache / "org/alias").symlink_to(real)
        for name in ("org/evil", "self"):
            assert resolve(name, str(cache)) == name
        assert resolve("org/alias", str(cache)) == str(real.resolve())
        linked = _populate_dir(cache / "org/linked", ())
        for asset in _populate_dir(cache / "shared").iterdir():
            (linked / asset.name).symlink_to(asset)
        assert resolve("org/linked", str(cache)) == str(linked.resolve())
        bpe = _populate_dir(cache / "org/broken-bpe", self.bpe_files)
        (bpe / "tokenizer.json").symlink_to(bpe / "missing.json")
        assert resolve("org/broken-bpe", str(cache)) == str(bpe.resolve())

    cfg, tok, primary = _BASE
    override = "additional_chat_templates/default.jinja"
    bpe_files = (cfg, primary, "vocab.json", "merges.txt")
    assets = (*_BASE, "tokenizer_config.json", "merges.txt")
    assets += ("chat_template.json", "processor_config.json", "params.json")
    assets += ("added_tokens.json", "special_tokens_map.json", "generation_config.json")
    assets += ("additional_chat_templates/escape.jinja", "additional_chat_templates")

    @pytest.mark.parametrize("asset", assets)
    def test_rejects_escaping_asset_symlinks(self, tmp_path, asset):
        cache = tmp_path / "tok"
        model = _populate_dir(cache / "org/model", (*self.bpe_files, self.tok))
        _write_files(tmp_path, {"outside/default.jinja": _TPL, "out.dat": {}})
        outside = "outside" if asset == "additional_chat_templates" else "out.dat"
        link = model / asset
        link.parent.mkdir(exist_ok=True)
        link.unlink(missing_ok=True)
        link.symlink_to(tmp_path / outside)
        assert resolve("org/model", str(cache)) == "org/model"

    @pytest.mark.parametrize("with_primary", [True, False])
    def test_hidden_additional_templates_confinement(self, tmp_path, with_primary):
        cache = tmp_path / "tok"
        template = self.primary if with_primary else self.override
        model = _populate_dir(cache / "org/model", (self.cfg, self.tok, template))
        extra = model / "additional_chat_templates"
        extra.mkdir(exist_ok=True)
        _write_files(tmp_path, {"outside.jinja": _TPL, "tok/shared.jinja": _TPL})
        (extra / ".evil.jinja").symlink_to(tmp_path / "outside.jinja")
        assert resolve("org/model", str(cache)) == "org/model"
        (extra / ".evil.jinja").unlink()
        (extra / ".ok.jinja").symlink_to(cache / "shared.jinja")
        assert resolve("org/model", str(cache)) == str(model.resolve())

    incomplete = [(), (cfg,), (tok,), (cfg, primary), (cfg, tok), (tok, primary)]
    incomplete += [(cfg, "vocab.json", primary), (cfg, "merges.txt", primary)]
    single = (tok, "tokenizer.model", "spiece.model")
    single += ("sentencepiece.bpe.model", "tekken.json")
    cases = [(files, False) for files in incomplete] + [(bpe_files, True)]
    cases += [(("config.json", "chat_template.jinja", f), True) for f in single]

    @pytest.mark.parametrize("files,hit", cases)
    def test_incomplete_and_alternate_tokenizer_artifacts(self, tmp_path, files, hit):
        name = "org/model"
        model = _populate_dir(tmp_path / name, files)
        if files == (self.tok, self.primary):
            (model / self.cfg).mkdir()
        assert resolve(name, str(tmp_path)) == (str(model.resolve()) if hit else name)

    nested = "[" * 10000 + "]" * 10000
    bad = ["{not-json", '{"x": ' + "8" * 5000 + "}", '{"x": ' + nested + "}", "[]"]

    @pytest.mark.parametrize("raw", bad, ids=["malformed", "large", "deep", "array"])
    def test_malformed_and_extreme_json_falls_back_safely(self, tmp_path, raw):
        _write_files(_populate_dir(tmp_path / "org/model"), {"config.json": raw})
        assert resolve("org/model", str(tmp_path)) == "org/model"

    default, tool = (dict(name=n, template=_TPL) for n in ("default", "tool_use"))
    blank_tool = dict(tool, template="   ")
    malformed = _tc([{"template": _TPL}])
    alt = "additional_chat_templates/alt.jinja"
    tool_file = "additional_chat_templates/tool_use.jinja"
    hits = [{primary: _TPL}, _tc(_TPL), _tc({"default": _TPL}), _tc([default])]
    hits += [{override: _TPL}, {primary: "   \n", override: _TPL}, _mm(**_JSON_TPL)]
    hits += [{**malformed, primary: _TPL}, _tc({"default": _TPL, "tool_use": _TPL})]
    hits += [_tc([default, blank_tool, tool]), {primary: _TPL, tool_file: _TPL}]
    misses = [_tc({"alt": _TPL}), _tc([dict(default, name="alt")]), malformed]
    misses += [{alt: _TPL}, {**_tc(_TPL), alt: _TPL}, {**_tc(_TPL), primary: "   \n"}]
    misses += [{primary: _TPL, override: "   \n"}, _mm(**{primary: _TPL, alt: _TPL})]
    nested_tpl = {"chat_template": {"default": _TPL}}
    misses += [_JSON_TPL, _mm(**{"chat_template.json": nested_tpl})]
    misses += [_tc([default, dict(default, template="   ")])]
    misses += [_tc({"default": _TPL, "tool_use": "   "})]
    misses += [_tc([default, tool, blank_tool]), {primary: _TPL, tool_file: "   \n"}]
    templates = [(f, True) for f in hits] + [(f, False) for f in misses]

    @pytest.mark.parametrize("extra,hit", templates)
    def test_chat_template_precedence_and_default_selection(self, tmp_path, extra, hit):
        name = "org/tpl-model"
        model = _write_files(tmp_path / name, {self.cfg: {}, self.tok: {}, **extra})
        assert resolve(name, str(tmp_path)) == (str(model.resolve()) if hit else name)
        if extra == self.malformed:
            assert resolve(name, str(tmp_path), require_chat_template=False) == name

    def test_legacy_glm_7_file_rejected_and_fixed_by_jinja(self, tmp_path):
        extra = ("special_tokens_map.json", "generation_config.json", "vocab.json")
        model = _populate_dir(tmp_path / _GLM, extra)
        _write_files(model, {**_GLM_FILES, "merges.txt": ""})
        assert resolve(_GLM, str(tmp_path)) == _GLM
        (model / "chat_template.jinja").write_text(_TPL)
        assert resolve(_GLM, str(tmp_path)) == str(model.resolve())

    vl, omni = "Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen2.5-Omni-3B"
    thinker = {"audio_config": {}, "vision_config": {}}
    processor = {"AutoProcessor": "org/repo--proc.Proc"}
    multimodal = [
        (vl, {"model_type": "qwen2_vl", "vision_config": {"hidden_size": 1280}}),
        (omni, {"model_type": "qwen2_5_omni", "thinker_config": thinker}),
        (omni, {"model_type": "qwen2_5_omni", "talker_config": {"audio_config": {}}}),
        ("org/mm", {"model_type": "whisper", "num_mel_bins": 80}),
        ("org/mm", {"model_type": "custom_mm", "auto_map": processor}),
        ("org/mm", {"thinker_config": {"image_token_id": 0}}),
        ("org/mm", {"talker_config": {"audio_token_id": 0}}),
    ]
    compatible = ["preprocessor_config.json", "processor_config.json"]
    sidecars = [None, "video_preprocessor_config.json", "image_processor_config.json"]
    sidecars += ["feature_extractor_config.json"] + compatible

    @pytest.mark.parametrize("name,cfg", multimodal)
    @pytest.mark.parametrize("sidecar", sidecars)
    def test_multimodal_detection_and_sidecars(self, tmp_path, name, cfg, sidecar):
        hit = sidecar in self.compatible
        assets = {sidecar: {}} if sidecar else {}
        files = {self.cfg: cfg, self.tok: {}, **_tc(_TPL), **assets}
        model = _write_files(tmp_path / name, files)
        assert resolve(name, str(tmp_path)) == (str(model.resolve()) if hit else name)
        if sidecar == "preprocessor_config.json":
            _write_files(model, {"video_preprocessor_config.json": "{bad"})
            assert resolve(name, str(tmp_path)) == name

    def test_auto_map_validation(self, tmp_path):
        cache, name, tok = tmp_path / "cache", "org/auto-map", "tok_mod.MyTok"
        model = _populate_dir(cache / name)
        module = model / "tok_mod.py"
        module.write_text("class MyTok: pass\n")
        shapes = [[], ["NoDot", None], [None, None], [tok], tok, [None, None, tok]]
        shapes += [{}, 12, False]
        refs = ["", "NoDot", "--", "org/repo--NoClass", "pkg.mod.Tok", "../escape.Cls"]
        refs += ["bad\x00name.Cls", "org/..repo--tok.T", "org/repo--a.b.c"]
        refs += ["-org/repo--tok.T", "org/.repo--tok.T", "org/name.git--tok.T"]
        long = "a" * 97 + "--tok.T"
        refs += ["name.git--tok.T", "org/" + long, long]
        # Also put each bad reference in a valid pair to reach module validation.
        for ref in shapes + refs + [[r, None] for r in refs]:
            cfg = {"auto_map": {"AutoTokenizer": ref}}
            _write_files(model, {"tokenizer_config.json": cfg})
            assert resolve(name, str(cache)) == name, ref

        config = {"auto_map": {"AutoConfig": "other-org/repo--mod.Cfg"}}
        valid = {"auto_map": {"AutoTokenizer": [tok, None]}}
        _write_files(model, {self.cfg: config, "tokenizer_config.json": valid})
        module.unlink()
        assert resolve(name, str(cache)) == name
        module.write_text("class MyTok: pass\n")
        assert resolve(name, str(cache)) == str(model.resolve())
        _write_files(model, {"tokenizer_config.json": {"auto_map": [None, tok]}})
        assert resolve(name, str(cache)) == str(model.resolve())
        for repo in ("org/" + "a" * 96, "a" * 96, "n" * 40 + "/" + "a" * 96):
            cfg = {"auto_map": {"AutoConfig": f"{repo}--mod.Cfg"}}
            _write_files(model, {"config.json": cfg})
            assert resolve(name, str(cache)) == str(model.resolve())
        outside = module.rename(tmp_path / "ext.py")
        module.symlink_to(outside)
        assert resolve(name, str(cache)) == name


def _upgrades(*steps):
    gate = NS(entered=threading.Event(), ready=threading.Event(), calls=0)

    def upgrade():
        gate.calls += 1
        gate.entered.set()
        gate.ready.wait(5)
        step = steps[gate.calls - 1]
        if isinstance(step, Exception):
            raise step
        return _FakeRender(f"native-{step}", step), step

    return CompletionOnlyFallbackRender(_FakeRender("local", COMPLETION), upgrade), gate


class TestRendererFallbackAndPatterns:
    def test_fallback_wrapper_single_flight_cancel_and_retry(self):
        w, gate = _upgrades(RuntimeError("offline"), ValueError("no template"), FULL)
        chat, complete = w.render_chat_request, w.render_completion_request

        async def burst():
            gate.entered.clear()
            gate.ready.clear()
            t1, t2 = (asyncio.create_task(chat(req)) for req in ("c1", "c2"))
            try:
                assert await asyncio.to_thread(gate.entered.wait, 5)
                assert await complete("p") == "local:cmpl:p"
                assert await asyncio.to_thread(lambda: "warm-ok") == "warm-ok"
                t1.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await t1
                assert not w._inflight.done()
            finally:
                gate.ready.set()
            return await t2

        with asyncio.Runner() as runner:
            runner.get_loop().set_default_executor(ThreadPoolExecutor(1))
            run = runner.run
            assert isinstance(run(chat("untrusted")), _FakeErrorResponse)
            pytest.raises(RuntimeError, run, chat("boom")).match("bad request")
            assert gate.calls == 0
            pytest.raises(ChatTemplateResolutionError, run, burst())
            assert gate.calls == 1 and w._inflight is None
            pytest.raises(ChatTemplateResolutionError, run, chat("c3"))
            assert gate.calls == 2
            with patch("threading.Thread.start", side_effect=RuntimeError("no thread")):
                pytest.raises(ChatTemplateResolutionError, run, chat("c4"))
            assert gate.calls == 2 and w._inflight is None
            assert run(burst()) == "native-2:chat:c2"
            assert gate.calls == 3 and w._capability == FULL
            assert run(chat("s3")) == "native-2:chat:s3"
            assert run(complete("p2")) == "native-2:cmpl:p2"
            assert gate.calls == 3

    @pytest.mark.parametrize("trigger_with_tools", [False, True])
    def test_monotonic_capability_promotion_0_to_1_to_2(self, trigger_with_tools):
        steps = (CHAT, FULL) if trigger_with_tools else (CHAT, CHAT, FULL)
        w, gate = _upgrades(*steps)
        chat, plain, tool = w.render_chat_request, _req(), _req(tools=_TOOLS)

        async def run():
            if trigger_with_tools:
                both = asyncio.gather(chat(tool), chat(tool), return_exceptions=True)
                assert await asyncio.to_thread(gate.entered.wait, 5)
                gate.ready.set()
                assert all(type(e) is ChatTemplateResolutionError for e in await both)
                assert gate.calls == 1 and w._capability == CHAT
            else:
                gate.ready.set()
            assert await chat(plain) == "native-1:chat:None"
            assert gate.calls == 1 and w._capability == CHAT
            if not trigger_with_tools:
                current = w._renderer
                with pytest.raises(ChatTemplateResolutionError):
                    await chat(tool)
                assert gate.calls == 2 and w._capability == CHAT
                assert w._renderer is current
            assert await chat(tool) == f"native-2:chat:{_TOOLS!r}"
            assert gate.calls == len(steps) and w._capability == FULL
            assert await chat(plain) == "native-2:chat:None"
            assert await w.render_completion_request("p") == "native-2:cmpl:p"
            assert gate.calls == len(steps)

        asyncio.run(run())

    _OTHER = [{"type": "other"}]
    tools = [
        (_req(tools=_TOOLS), [200] * 20),
        (_req(kw={"tools": _TOOLS}), f"native:chat:{_TOOLS!r}"),
        (_req(kw={"tools": []}), "native:chat:[]"),
        (_req(tools=_TOOLS, kw={"tools": _OTHER}), f"native:chat:{_OTHER!r}"),
    ]

    @pytest.mark.parametrize("tool_req,expected_out", tools)
    def test_kwargs_tools_and_untrusted_request_refusal(self, tool_req, expected_out):
        tokens = isinstance(expected_out, list)
        native = _FakeRender("native", tokens=[200] * 20 if tokens else None)
        upgrade = Mock(return_value=(native, FULL))
        local = _FakeRender("local", CHAT, tokens=[101] if tokens else None)
        w = CompletionOnlyFallbackRender(local, upgrade, initial_capability=CHAT)

        with asyncio.Runner() as runner:
            run, chat = runner.run, w.render_chat_request
            null, tpl = {"tools": None}, "{{ x }}"
            plain = [101] if tokens else "local:chat:None"
            for req in (_req(), _req(kw=null), _req(tools=_TOOLS, kw=null)):
                assert run(chat(req)) == plain and upgrade.call_count == 0
            for kw in ({}, {"tools": _TOOLS}):
                for req in (_req(tpl=tpl, **kw), _req(kw={"chat_template": tpl, **kw})):
                    assert isinstance(run(chat(req)), _FakeErrorResponse)
                    assert upgrade.call_count == 0 and w._capability == CHAT
                    assert w._renderer is local
            assert run(chat(_req())) == plain and upgrade.call_count == 0
            assert run(chat(tool_req)) == expected_out
            assert upgrade.call_count == 1 and w._capability == FULL

    def test_validate_cached_renderer_mm_priority_jinja_and_tools(self, stub_renderer):
        from jinja2 import TemplateSyntaxError

        validate = stub_renderer.mod.RendererService._validate_cached_renderer
        mm = NS(model="m", is_multimodal_model=True, hf_config=NS(model_type="vl"))
        txt = NS(model="t", is_multimodal_model=False, hf_config=NS(model_type="llama"))
        stub_renderer.proc_mod.cached_processor_from_config = Mock(side_effect=OSError)
        pytest.raises(OSError, validate, mm, None, None, require_chat_template=False)

        def check(cfg, tok, proc=_TPL, **kw):
            r = _renderer(tok, proc)
            return validate(cfg, r, None, require_chat_template=True, **kw)

        good = _make_tok(_TPL, _TPL, _TPL)
        for proc in ({"default": "x"}, "   "):
            pytest.raises(ValueError, check, mm, good, proc)
        bad = "{% if x %}"
        pytest.raises(ValueError, check, txt, _make_tok(None, None))
        pytest.raises(TemplateSyntaxError, check, txt, _make_tok(bad, bad))
        for cfg in (txt, mm):
            assert check(cfg, good) is True
            for tool, error in ((bad, TemplateSyntaxError), ("   ", ValueError)):
                raw = {"default": _TPL} if cfg is txt else {}
                tok = _make_tok(dict(raw, tool_use=tool), _TPL, tool)
                pytest.raises(error, check, cfg, tok)
        missing = _make_tok(None, None, raise_tool=True)
        assert check(mm, missing) is False
        pytest.raises(ValueError, check, mm, missing, require_tool_template=True)
        path = stub_renderer.root / "fallback.jinja"
        stub_renderer.ct_mod.get_chat_template_fallback_path = lambda **_: path
        path.write_text(_TPL)
        assert check(mm, missing) is True
        path.write_text("   ")
        pytest.raises(ValueError, check, mm, missing)

    def test_renderer_cache_wiring_overrides_retry_and_mm_upgrades(self, stub_renderer):
        s, svc = stub_renderer, stub_renderer.mod.RendererService()
        public, base, corrupt = "org/public-model", "org/no-tpl", "org/corrupt-tok"
        bad, vl, partial_vl = "org/bad-tool", "org/vl-json-only", "org/base-vl"

        def cache(name, extra):
            files = {"config.json": {}, "tokenizer.json": {}, **extra}
            return str(_write_files(s.root / name, files).resolve())

        jinja = {"chat_template.jinja": _TPL}
        full, invalid = cache(public, jinja), cache(corrupt, jinja)
        plain = cache(base, {})
        broken = {"default": _TPL, "tool_use": "{% if x %}"}
        bad_path = cache(bad, _tc(broken))
        s.renderers[bad_path] = _renderer(_make_tok(broken, _TPL, broken["tool_use"]))

        def expect(*paths):
            assert s.calls == [dict(model=p, trust_remote_code=True) for p in paths]
            s.calls.clear()

        assert svc.load_renderer(public) and svc.load_renderer(base)
        for template in ("   ", _TPL):
            assert svc._build_serving_render(base, template)
        s.fail_models.add(invalid)
        assert svc.load_renderer(corrupt)
        expect(full, base, base, plain, invalid, corrupt)
        assert list(svc._renderers) == [public, base, corrupt]
        for i, pair in ((0, (public, full)), (3, (base, plain))):
            path = s.registries[i].kwargs["base_model_paths"][0]
            assert (path.name, path.model_path) == pair
        s.fail_models.update((base, partial_vl))
        fb = svc._build_serving_render(base, None)
        assert isinstance(fb, CompletionOnlyFallbackRender)
        result = {"model": plain}
        assert asyncio.run(fb.render_completion_request("hi")) == [result]
        assert asyncio.run(fb.render_chat_request("hi")) == result
        expect(base, plain)
        assert svc.load_renderer(bad)
        expect(bad_path, bad)

        async def upgrade(name):
            local = cache(name, _mm(**_JSON_TPL) if name == vl else _mm())
            tok = _make_tok(None, None, raise_tool=True)
            s.renderers[name] = mm = _renderer(tok, _TPL, CHAT)
            s.renderers[local] = mm if name == vl else _renderer(tok, None, COMPLETION)
            assert svc.load_renderer(name)
            chat = svc._renderers[name].render_chat_request
            if name == vl:
                assert await chat(_req()) == {"model": local}
                refused = await chat(_req(tools=_TOOLS, tpl="{{ x }}"))
                assert isinstance(refused, s.mod.ErrorResponse)
                expect(local)
            else:
                expect(name, local)
                s.fail_models.remove(name)
            with pytest.raises(ChatTemplateResolutionError):
                await chat(_req(tools=_TOOLS))
            assert svc._renderers[name]._capability == CHAT
            assert await chat(_req()) == {"model": local if name == vl else name}
            expect(name)
            s.renderers[name] = _renderer(_make_tok(_TPL, _TPL, _TPL))
            req = _req(kw={"tools": _TOOLS}) if name == vl else _req(tools=_TOOLS)
            assert await chat(req) == {"model": name}
            assert svc._renderers[name]._capability == FULL
            assert await chat(_req()) == {"model": name}
            expect(name)

        for name in (vl, partial_vl):
            asyncio.run(upgrade(name))

    def test_allow_patterns_and_tokenizer_downloads(self, monkeypatch, stub_tokenizer):
        svc, captured, seen = stub_tokenizer
        tmp_path = Path(svc.tokenizers_dir)
        allow = list(model_env.MODEL_CACHE_ALLOW_PATTERNS)
        assert "additional_chat_templates/*.jinja" in allow
        assert "*.jinja" not in allow and "*.py" not in allow
        expected = """config.json generation_config.json params.json tokenizer.json tokenizer_config.json
            special_tokens_map.json added_tokens.json vocab.json merges.txt tokenizer.model
            spiece.model sentencepiece.bpe.model tekken.json chat_template.jinja chat_template.json
            additional_chat_templates/default.jinja preprocessor_config.json processor_config.json
            image_processor_config.json video_preprocessor_config.json feature_extractor_config.json""".split()
        excluded = """additional_chat_templates/model.safetensors additional_chat_templates/model.bin
            additional_chat_templates/large.zip additional_chat_templates/nested/readme.bin
            other/name.jinja x.jinja config.py pkg/tokenizer.py test/demo.py
            model.safetensors pytorch_model.bin README.md""".split()
        candidates = expected + excluded
        assert [n for n in candidates if any(fnmatch(n, p) for p in allow)] == expected
        if HAS_HF_HUB:
            from huggingface_hub.utils import filter_repo_objects

            hf = filter_repo_objects(candidates, allow_patterns=allow)
            assert sorted(hf) == sorted(expected)
        if _has_modelscope_hub_legacy_api():
            from modelscope import snapshot_download as snapshot
            from modelscope_hub._download import DownloadManager
            from modelscope_hub._legacy_api import LegacyClient

            if "endpoint" in inspect.signature(snapshot).parameters:
                blobs = [dict(Path=n, Type="blob", Size=10) for n in candidates]
                listing = Mock(return_value=blobs)
                download = Mock(return_value=tmp_path)
                monkeypatch.setattr(LegacyClient, "list_repo_files", listing)
                monkeypatch.setattr(DownloadManager, "download_file", download)
                opts = dict(cache_dir=str(tmp_path), local_dir=str(tmp_path / "ms"))
                opts["allow_patterns"] = allow
                snapshot("org/model", endpoint="https://example.invalid", **opts)
                paths = [c.kwargs["file_path"] for c in download.call_args_list]
                assert sorted(paths) == sorted(expected)

        local = tmp_path / _GLM
        svc._download_from_huggingface(_GLM, str(local))
        svc._download_from_modelscope(_GLM, str(tmp_path / "ms"))
        assert captured == {"hf": allow, "ms": allow}
        assert resolve(_GLM) == str(local.resolve())
        (local / "chat_template.jinja").unlink()
        assert resolve(_GLM) == _GLM
        seen.clear()
        monkeypatch.setenv("USE_MODELSCOPE", "  true  ")
        svc._create_tokenizer("org/padded-model")
        assert seen == ["ms"]


class TestConfigureModelScopeEnv:
    @pytest.fixture(autouse=True)
    def _isolate_modelscope_env(self, monkeypatch):
        with patch.dict(os.environ):
            monkeypatch.delenv("USE_MODELSCOPE", raising=False)
            monkeypatch.delenv("VLLM_USE_MODELSCOPE", raising=False)
            model_env._warned_modelscope_conflicts.clear()
            yield
            model_env._warned_modelscope_conflicts.clear()

    @pytest.mark.parametrize("use_ms", ["true", " True ", "  true  "])
    @pytest.mark.parametrize("existing", [None, "", "   "])
    def test_sets_vllm_use_modelscope_when_unset_or_blank(self, use_ms, existing):
        os.environ["USE_MODELSCOPE"] = use_ms
        if existing is not None:
            os.environ["VLLM_USE_MODELSCOPE"] = existing
        assert model_env.is_modelscope_enabled() is True
        model_env.configure_modelscope_env()
        assert os.environ["VLLM_USE_MODELSCOPE"] == "True"

    def test_explicit_vllm_use_modelscope_warning_dedup_and_disabled_noop(self, caplog):
        key = "VLLM_USE_MODELSCOPE"
        for updates in ({}, {"USE_MODELSCOPE": "false"}):
            os.environ.update(updates)
            model_env.configure_modelscope_env()
            assert key not in os.environ
        os.environ["USE_MODELSCOPE"] = "true"
        caplog.set_level(logging.WARNING, logger=model_env.__name__)
        values = ("true", "True", "TRUE", "false", "false", "0", "1", " TrU" + "e ")
        for value, warnings in zip(values, (0, 0, 0, 1, 1, 2, 3, 4), strict=True):
            os.environ[key] = value
            model_env.configure_modelscope_env()
            assert os.environ[key] == value
            assert [key in r.message for r in caplog.records] == [True] * warnings

    def test_renderer_and_server_set_env_before_imports(self):
        probe = """
import os, sys
class Probe:
    def find_spec(self, name, path, target=None):
        if name in ("vllm", "tokenizer_service.tokenizer", "tokenizer_grpc_service"):
            print(name, os.getenv("VLLM_USE_MODELSCOPE"))
            raise SystemExit
sys.meta_path.insert(0, Probe())
__import__(os.environ["ENTRY"])
"""
        check = partial(_run_service_python, probe, USE_MODELSCOPE="true")
        assert check(ENTRY="tokenizer_service.renderer") == "vllm True"
        assert check(ENTRY="run_grpc_server") == "tokenizer_service.tokenizer True"

    @_requires_vllm
    def test_real_vllm_sees_modelscope_enabled_on_renderer_import(self):
        code = "import tokenizer_service.renderer, vllm.envs\n"
        code += "assert vllm.envs.VLLM_USE_MODELSCOPE is True"
        _run_service_python(code, timeout=45, USE_MODELSCOPE="true")


def _run_offline_vllm(cache_dir: Path, body: str, **extra_env: str) -> dict:
    setup = """
import asyncio, json, pytest
from tokenizer_service.renderer import RendererError, RendererService
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
class Recorder(RendererService):
    def _build_serving_render_for_path(self, name, path, *args, **kwargs):
        self.calls.append((name, path, kwargs.get("validate_cache", False)))
        return super()._build_serving_render_for_path(name, path, *args, **kwargs)
async def main():
    rs = Recorder()
    rs.calls = []
    msg = {"role": "user", "content": "Hello world"}
    tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]
    def chat(model, **kwargs):
        return ChatCompletionRequest(model=model, messages=[msg], **kwargs)
"""
    code = setup + body + "\nprint(json.dumps(asyncio.run(main())))"
    env = dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_MODELSCOPE="false")
    env.update(TOKENIZERS_DIR=str(cache_dir), **extra_env)
    out = _run_service_python(code, timeout=45, **env)
    return json.loads(out.splitlines()[-1])


@_requires_vllm
class TestOfflineRendererServiceIntegration:
    def test_renders_offline_single_loop_and_rejects_raw_path(self, tmp_path):
        pub = "offline-org/tiny-chat"
        raw = str(_write_offline_chat_model(tmp_path / pub).resolve())
        body = f"""
    import tokenizerpb.tokenizer_pb2 as pb
    from tokenizer_grpc_service import TokenizationServiceServicer
    from tokenizer_service.tokenizer import TokenizerService
    pub, raw = {pub!r}, {raw!r}
    svc = TokenizationServiceServicer(TokenizerService(), rs)
    init = await svc.InitializeTokenizer(pb.InitializeTokenizerRequest(model_name=pub), None)
    assert init.success, init.error_message
    prompt = msg["content"]
    direct = await rs.render_chat(chat(pub), pub)
    cmpl = await rs.render_completion(CompletionRequest(model=pub, prompt=prompt), pub)
    gc = pb.RenderChatCompletionRequest(model_name=pub, messages=[pb.ChatMessage(**msg)])
    gp = pb.RenderCompletionRequest(model_name=pub, prompt=prompt)
    for result, ref in ((await svc.RenderChatCompletion(gc, None), direct),
                        (await svc.RenderCompletion(gp, None), cmpl[0])):
        assert result.success and ref.token_ids and list(result.token_ids) == list(ref.token_ids)
    for request in (rs.render_chat(chat(raw), pub),
                    rs.render_completion(CompletionRequest(model=raw, prompt=prompt), pub)):
        with pytest.raises(RendererError):
            await request
    return dict(keys=list(rs._renderers))
"""
        assert _run_offline_vllm(tmp_path, body)["keys"] == [pub]

    def test_renders_jinja_only_and_completion_only_offline(self, tmp_path):
        jinja, base = "offline-org/jinja-only", "offline-org/base-only"
        j_dir = _write_offline_chat_model(tmp_path / jinja, jinja_only=True)
        b_dir = _write_offline_chat_model(tmp_path / base, jinja_only=True)
        (b_dir / "chat_template.jinja").unlink()
        body = """
    from vllm.entrypoints.chat_utils import ChatTemplateResolutionError
    jinja, base = "offline-org/jinja-only", "offline-org/base-only"
    assert (await rs.render_chat(chat(jinja), jinja)).token_ids
    request = CompletionRequest(model=base, prompt=msg["content"])
    assert (await rs.render_completion(request, base))[0].token_ids
    before = rs.calls.copy()
    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}"
    for extra in ({}, {"tools": tools}):
        fields = dict(chat_template=tpl, **extra)
        for kwargs in (fields, dict(chat_template_kwargs=fields)):
            with pytest.raises(RendererError):
                await rs.render_chat(chat(base, **kwargs), base)
            assert rs.calls == before
    with pytest.raises(ChatTemplateResolutionError):
        await rs.render_chat(chat(base), base)
    assert rs.calls == before + [(base, base, True)]
    return dict(calls=before)
"""
        assert resolve(jinja, str(tmp_path)) == str(j_dir.resolve())
        calls = _run_offline_vllm(tmp_path, body)["calls"]
        assert calls[0] == [jinja, str(j_dir.resolve()), True]
        assert calls[1:] == [[base, base, False], [base, str(b_dir.resolve()), True]]
        (j_dir / "chat_template.jinja").unlink()
        assert resolve(jinja, str(tmp_path)) == jinja

    def test_bad_tool_use_retries_native_offline(self, tmp_path):
        name, revision = "offline-org/bad-tool-use", "a" * 40
        repo = tmp_path / "hub" / f"models--{name.replace('/', '--')}"
        _write_offline_chat_model(repo / "snapshots" / revision)
        _write_files(repo, {"refs/main": revision})
        cached = _write_offline_chat_model(tmp_path / name)
        path = cached / "tokenizer_config.json"
        cfg = json.loads(path.read_text(encoding="utf-8"))
        tpl = {"default": cfg["chat_template"], "tool_use": "{% if true %}"}
        _write_files(cached, {path.name: dict(cfg, chat_template=tpl)})
        body = f"""
    name = {name!r}
    for req in (chat(name), chat(name, tools=tools)):
        assert (await rs.render_chat(req, name)).token_ids
    return dict(calls=[(path, validated) for _, path, validated in rs.calls])
"""
        result = _run_offline_vllm(tmp_path, body, HF_HOME=str(tmp_path))
        assert result["calls"] == [[str(cached.resolve()), True], [name, False]]
