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

import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.no_cuda_required

CONNECTOR_ROOT = Path(__file__).resolve().parents[2]
STORAGE_INCLUDE_DIR = CONNECTOR_ROOT / "csrc" / "storage"

_CPP_HARNESS = r"""
#include <cstddef>
#include <iostream>

#include "logger.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << std::endl;
    ++g_failures;
  }
}

struct Tracker {
  int calls = 0;

  [[nodiscard]] bool ret_bool(bool value) {
    ++calls;
    return value;
  }

  void ret_void() { ++calls; }
};

bool simulate_read(bool read_succeeds, int& read_calls, int& copy_calls) {
  auto read_fn = [&]() -> bool {
    ++read_calls;
    return read_succeeds;
  };
  auto copy_fn = [&]() { ++copy_calls; };

  bool ok = TIME_EXPR("read phase 1: read_buffer_from_file",
                      read_fn(),
                      "file:",
                      "missing.bin");
  if (!ok) {
    return false;
  }
  ok = TIME_EXPR("read phase 2: copy_cpu_tensor_to_gpu_tensors",
                 copy_fn(),
                 "file: ",
                 "missing.bin");
  return ok;
}

void run_macro_checks(const char* label,
                      std::size_t size_bytes,
                      const char* file_name,
                      int blocks) {
  Tracker t;

  check(!TIME_EXPR(label, t.ret_bool(false), "file:", file_name),
        "TIME_EXPR(false, args) must return false");
  check(t.calls == 1, "TIME_EXPR(false, args) must evaluate once");

  check(!TIME_EXPR(label, t.ret_bool(false)),
        "TIME_EXPR(false) must return false");
  check(t.calls == 2, "TIME_EXPR(false) must evaluate once");

  check(TIME_EXPR(label, t.ret_bool(true), "file:", file_name),
        "TIME_EXPR(true, args) must return true");
  check(t.calls == 3, "TIME_EXPR(true, args) must evaluate once");

  check(TIME_EXPR(label, t.ret_bool(true)),
        "TIME_EXPR(true) must return true");
  check(t.calls == 4, "TIME_EXPR(true) must evaluate once");

  check(TIME_EXPR(label, t.ret_void(), "file:", file_name),
        "TIME_EXPR(void, args) must return true");
  check(t.calls == 5, "TIME_EXPR(void, args) must evaluate once");

  check(TIME_EXPR(label, t.ret_void()), "TIME_EXPR(void) must return true");
  check(t.calls == 6, "TIME_EXPR(void) must evaluate once");

  check(!TIME_EXPR_THROUGHPUT(label,
                              t.ret_bool(false),
                              size_bytes,
                              "file:",
                              file_name,
                              " blocks:",
                              blocks),
        "TIME_EXPR_THROUGHPUT(false, args) must return false");
  check(t.calls == 7, "TIME_EXPR_THROUGHPUT(false, args) must evaluate once");

  check(!TIME_EXPR_THROUGHPUT(label, t.ret_bool(false), size_bytes),
        "TIME_EXPR_THROUGHPUT(false) must return false");
  check(t.calls == 8, "TIME_EXPR_THROUGHPUT(false) must evaluate once");

  check(TIME_EXPR_THROUGHPUT(label,
                             t.ret_bool(true),
                             size_bytes,
                             "file:",
                             file_name,
                             " blocks:",
                             blocks),
        "TIME_EXPR_THROUGHPUT(true, args) must return true");
  check(t.calls == 9, "TIME_EXPR_THROUGHPUT(true, args) must evaluate once");

  check(TIME_EXPR_THROUGHPUT(label, t.ret_bool(true), size_bytes),
        "TIME_EXPR_THROUGHPUT(true) must return true");
  check(t.calls == 10, "TIME_EXPR_THROUGHPUT(true) must evaluate once");

  check(TIME_EXPR_THROUGHPUT(label,
                             t.ret_void(),
                             size_bytes,
                             "file:",
                             file_name,
                             " blocks:",
                             blocks),
        "TIME_EXPR_THROUGHPUT(void, args) must return true");
  check(t.calls == 11, "TIME_EXPR_THROUGHPUT(void, args) must evaluate once");

  check(TIME_EXPR_THROUGHPUT(label, t.ret_void(), size_bytes),
        "TIME_EXPR_THROUGHPUT(void) must return true");
  check(t.calls == 12, "TIME_EXPR_THROUGHPUT(void) must evaluate once");

  int fail_read_calls = 0;
  int fail_copy_calls = 0;
  check(!simulate_read(false, fail_read_calls, fail_copy_calls),
        "simulate_read(false) must return false");
  check(fail_read_calls == 1, "simulate_read(false) must read once");
  check(fail_copy_calls == 0,
        "simulate_read(false) must skip copy_blocks when read fails");

  int ok_read_calls = 0;
  int ok_copy_calls = 0;
  check(simulate_read(true, ok_read_calls, ok_copy_calls),
        "simulate_read(true) must return true");
  check(ok_read_calls == 1, "simulate_read(true) must read once");
  check(ok_copy_calls == 1,
        "simulate_read(true) must run copy_blocks when read succeeds");
}

}  // namespace

int main() {
  run_macro_checks("op", 4096, "chunk.bin", 4);
  return g_failures == 0 ? 0 : 1;
}
"""


@pytest.fixture(scope="module")
def logger_macro_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("No C++ compiler found on PATH")

    build_dir = tmp_path_factory.mktemp("logger_macros")
    source_path = build_dir / "test_logger_macros.cpp"
    binary_path = build_dir / "test_logger_macros"
    source_path.write_text(_CPP_HARNESS, encoding="utf-8")

    result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{STORAGE_INCLUDE_DIR}",
            str(source_path),
            "-o",
            str(binary_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"Compilation failed with {compiler} (rc={result.returncode}):\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    return binary_path


@pytest.mark.parametrize("log_level", [None, "TRACE", "DEBUG", "INFO", "WARN", "ERROR"])
def test_time_expr_macros_preserve_return_value_and_eval_once(
    logger_macro_binary: Path, log_level: str | None
) -> None:
    env = os.environ.copy()
    env.pop("STORAGE_LOG_LEVEL", None)
    env.pop("STORAGE_CONNECTOR_DEBUG", None)
    if log_level is not None:
        env["STORAGE_LOG_LEVEL"] = log_level

    result = subprocess.run(
        [str(logger_macro_binary)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"Macro test binary failed for STORAGE_LOG_LEVEL={log_level!r} "
        f"(rc={result.returncode}):\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )

    if log_level in ("TRACE", "DEBUG"):
        assert "[TIME]" in result.stderr
    else:
        assert "[TIME]" not in result.stderr
