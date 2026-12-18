# Copyright The Kubeflow Authors.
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

"""Regression tests for S3 model discovery in the GRPO notebook."""

import contextlib
import gzip
import io
import json
import os
import socket
import sys
import tempfile
import time
import types
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest

MODEL_CONFIG = {"model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36}


@dataclass(frozen=True)
class ModelLocation:
    prefix: str
    directory: str


@pytest.fixture
def download(tmp_path):
    def run(objects, prefix="", existing_config=None):
        objects = {
            key: (
                json.dumps(value).encode() if isinstance(value, (dict, list)) else value
            )
            for key, value in objects.items()
        }
        calls = []

        class FS:
            def __init__(self, **kwargs):
                pass

            def find(self, path):
                return [key for key in objects if key.startswith(path)]

            def cat(self, key):
                return objects[key]

            def get(self, key, dest):
                Path(dest).write_bytes(objects[key])

        notebook = json.loads(Path(__file__).with_name("grpo.ipynb").read_text())
        cells = [
            "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
        ]
        source = next((c for c in cells if "HAS_S3FS =" in c))
        fallback = next(
            (c for c in cells if "from huggingface_hub import snapshot_download" in c)
        )
        with tempfile.TemporaryDirectory(dir=tmp_path) as tmp:
            source = source.replace(
                'PVC_NOTEBOOK_PATH = "/opt/app-root/src/"',
                f"PVC_NOTEBOOK_PATH = {tmp!r}",
            )
            env = {
                "AWS_DEFAULT_ENDPOINT": "https://s3.example.invalid",
                "AWS_STORAGE_BUCKET": "bucket",
                "AWS_STORAGE_BUCKET_GRPO_DIR": prefix,
            }
            modules = {
                "s3fs": types.SimpleNamespace(S3FileSystem=FS),
                "huggingface_hub": types.SimpleNamespace(
                    snapshot_download=lambda **kwargs: calls.append(kwargs)
                ),
            }
            scope = {"os": os, "time": time}
            with patch.dict(os.environ, env), patch.dict(
                sys.modules, modules
            ), patch.object(socket, "setdefaulttimeout"), contextlib.redirect_stdout(
                io.StringIO()
            ):
                exec(compile(source, "grpo:s3", "exec"), scope)
                model_dir = Path(scope["MODEL_DIR"])
                if existing_config is not None:
                    (model_dir / "config.json").write_text(json.dumps(existing_config))
                exec(compile(fallback, "grpo:fallback", "exec"), scope)
                files = {
                    str(p.relative_to(model_dir)): p.read_bytes()
                    for p in model_dir.rglob("*")
                    if p.is_file()
                }
                return files, calls

    return run


@pytest.mark.parametrize(
    "case",
    [
        ModelLocation("", "models/Qwen3-4B"),
        ModelLocation("custom", "custom"),
        ModelLocation("custom", "custom/arbitrary-model-name"),
        ModelLocation("", ""),
    ],
)
def test_custom_flat_and_nested_prefixes(download, case):
    prefix, directory = case.prefix, case.directory
    root = "bucket/" + (directory + "/" if directory else "")
    objects = {
        root + "config.json": MODEL_CONFIG,
        root + "weights/shard.safetensors": b"correct",
        root
        + "model.safetensors.index.json": {
            "weight_map": {"weight": "weights/shard.safetensors"}
        },
        "bucket/other/config.json": {"model_type": "qwen2"},
        "bucket/other/model.safetensors": b"wrong",
        "bucket/custom-sibling/config.json": MODEL_CONFIG,
    }
    if not prefix:
        objects.pop("bucket/custom-sibling/config.json")
    files, calls = download(objects, prefix)
    assert files["weights/shard.safetensors"] == b"correct"
    assert not any(key.startswith("other/") for key in files)
    assert calls == []


def test_explicit_model_prefix_with_nested_checkpoint(download):
    files, calls = download(
        {
            "bucket/model/config.json": MODEL_CONFIG,
            "bucket/model/model.safetensors": b"main",
            "bucket/model/checkpoint-100/config.json": MODEL_CONFIG,
            "bucket/model/checkpoint-100/model.safetensors": b"checkpoint",
        },
        "model",
    )
    assert files["model.safetensors"] == b"main"
    assert json.loads(files["config.json"]) == MODEL_CONFIG
    assert calls == []


def test_gzip_model_files(download):
    root = "bucket/custom/renamed-model/"
    objects = {
        root + "config.json.gz": gzip.compress(json.dumps(MODEL_CONFIG).encode()),
        root
        + "model.safetensors.index.json.gz": gzip.compress(
            json.dumps({"weight_map": {"weight": "weights/shard.safetensors"}}).encode()
        ),
        root + "weights/shard.safetensors.gz": gzip.compress(b"correct"),
    }
    files, calls = download(objects, "custom")
    assert files["weights/shard.safetensors"] == b"correct"
    assert json.loads(files["config.json"]) == MODEL_CONFIG
    assert calls == []


def test_duplicate_config_formats_are_one_model(download):
    config = json.dumps(MODEL_CONFIG).encode()
    files, calls = download(
        {
            "bucket/custom/config.json": config,
            "bucket/custom/config.json.gz": gzip.compress(config),
            "bucket/custom/model.safetensors": b"correct",
        },
        "custom",
    )
    assert files["model.safetensors"] == b"correct"
    assert calls == []


def test_unused_weight_indexes_do_not_block_model(download):
    for prefix in ("", "model"):
        for weight_name in ("model.safetensors", "pytorch_model.bin"):
            for compressed in (False, True):
                root = "bucket/" + (prefix + "/" if prefix else "")
                objects = {
                    root + "config.json": MODEL_CONFIG,
                    root
                    + weight_name
                    + (".gz" if compressed else ""): (
                        gzip.compress(b"weights") if compressed else b"weights"
                    ),
                    root + weight_name + ".index.json": b"invalid-json",
                }
                if weight_name == "model.safetensors":
                    objects[root + "pytorch_model.bin.index.json"] = b"invalid"
                files, calls = download(objects, prefix)
                assert files[weight_name] == b"weights"
                assert calls == []


def test_only_selected_shard_index_is_read(download):
    files, calls = download(
        {
            "bucket/config.json": MODEL_CONFIG,
            "bucket/model.safetensors.index.json": {
                "weight_map": {"weight": "weights/shard.safetensors"}
            },
            "bucket/weights/shard.safetensors": b"weights",
            "bucket/pytorch_model.bin.index.json": b"invalid-json",
        }
    )
    assert files["weights/shard.safetensors"] == b"weights"
    assert calls == []


def test_nested_auxiliary_assets_are_preserved(download):
    for directory in ("models/Qwen3-4B", "custom", ""):
        root = "bucket/" + (directory + "/" if directory else "")
        objects = {
            root + "config.json": MODEL_CONFIG,
            root + "model.safetensors": b"weights",
            root + "additional_chat_templates/tool_use.jinja": b"tool template",
            root
            + "additional_chat_templates/custom.jinja.gz": gzip.compress(
                b"custom template"
            ),
            "bucket/unrelated/large.bin": b"unrelated",
        }
        if directory:
            objects[root + "tokenizer/tokenizer.json"] = b"tokenizer asset"
        files, calls = download(objects, directory)
        assert files["additional_chat_templates/tool_use.jinja"] == b"tool template"
        assert files["additional_chat_templates/custom.jinja"] == b"custom template"
        if directory:
            assert files["tokenizer/tokenizer.json"] == b"tokenizer asset"
        assert not any(name.startswith("unrelated/") for name in files)
        assert calls == []


def test_malformed_unrelated_configs_do_not_block_model(download):
    configs = {
        "config.json": (b"invalid-json", b"\xff\xfeinvalid"),
        "config.json.gz": (
            b"notgzip",
            gzip.compress(b"{}")[:-4],
            bytes.fromhex("1f8b0800000000000003060000000000000000"),
        ),
    }
    for filename, payloads in configs.items():
        for payload in payloads:
            files, calls = download(
                {
                    "bucket/aaa/" + filename: payload,
                    "bucket/models/Qwen3-4B/config.json": MODEL_CONFIG,
                    "bucket/models/Qwen3-4B/model.safetensors": b"correct",
                }
            )
            assert files["model.safetensors"] == b"correct"
            assert calls == []


def test_wrong_model_directory_does_not_override_metadata(download):
    for config in (
        {"model_type": "qwen2"},
        {"model_type": "qwen3", "hidden_size": 1024, "num_hidden_layers": 28},
        [],
        b"invalid-json",
    ):
        files, calls = download(
            {
                "bucket/models/Qwen3-4B/config.json": config,
                "bucket/models/Qwen3-4B/model.safetensors": b"wrong",
            }
        )
        assert files == {}
        assert calls[0]["repo_id"] == "Qwen/Qwen3-4B"


def test_ambiguous_models_require_explicit_prefix(download):
    objects = {f"bucket/{name}/config.json": MODEL_CONFIG for name in ("one", "two")}
    with pytest.raises(ValueError, match="Multiple Qwen3-4B"):
        download(objects)
    assert download(objects, "one")[1] == []


def test_model_paths_cannot_escape_destination(download):
    with pytest.raises(ValueError, match="Unsafe model object path"):
        download(
            {
                "bucket/custom/config.json": MODEL_CONFIG,
                "bucket/custom/../outside.safetensors": b"wrong",
            }
        )


def test_invalid_cached_model_is_rejected(download):
    with pytest.raises(ValueError, match="Expected a Qwen3-4B"):
        download({}, existing_config={"model_type": "qwen2"})
