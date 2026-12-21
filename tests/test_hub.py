"""Local paths or the Hugging Face Hub, without network: local-looking specs never go to the Hub."""

import json
from pathlib import Path

import pytest

from toolicorn import hub
from toolicorn.errors import RouterFormatError, SourceNotFoundError
from toolicorn.hub import file_exists, looks_local, publishable_info, resolve_dir, resolve_file


@pytest.mark.parametrize(
    "spec",
    ["/abs/data.json", "~/data.json", "./data.json", "../x/data.json", "data.json", "runs/x.json", "C:/data.json"],
)
def test_local_looking_specs(spec: str) -> None:
    assert looks_local(spec)


@pytest.mark.parametrize(
    "spec", ["wizmoAI/toolicorn-dataset", "wizmoAI/toolicorn-dataset/hard_negatives.json", "BAAI/bge-m3"]
)
def test_hub_specs(spec: str) -> None:
    assert not looks_local(spec)


def test_existing_and_missing_local_files(tmp_path: Path) -> None:
    f = tmp_path / "d.json"
    f.write_text("{}")
    assert resolve_file(str(f), "x.json") == f and file_exists(str(f), "x.json")
    assert not file_exists(str(tmp_path / "missing.json"), "x.json") and not file_exists(None, "x.json")
    with pytest.raises(SourceNotFoundError, match="local file not found"):
        resolve_file(str(tmp_path / "missing.json"), "x.json")
    with pytest.raises(SourceNotFoundError, match="local folder not found"):
        resolve_dir(str(tmp_path / "runs" / "router"))


def test_publishable_info_has_no_local_paths() -> None:
    info = {
        "config": {
            "data": {
                "tools": "/Users/me/tools.json",
                "train": "me/toolicorn-dataset/train.jsonl",
                "val": "./val.jsonl",
                "hard_negatives": "~/hn.json",
            },
            "out": "/Users/me/runs/1",
        },
        "fingerprints": {"data": "aa"},
    }
    out = publishable_info(info)
    data = out["config"]["data"]
    assert data["tools"] is None and data["val"] is None and out["config"]["out"] is None
    assert data["train"] == "me/toolicorn-dataset/train.jsonl" and out["fingerprints"] == {"data": "aa"}
    assert info["config"]["data"]["tools"] == "/Users/me/tools.json"  # the original is untouched
    assert "Users" not in json.dumps(out)


ROUTER = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "toolicorn_config.json"]


def test_publish_uploads_only_the_router_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    router = tmp_path / "router"
    router.mkdir()
    for name in [*ROUTER, "spm.model", "validation.json", "validation_extra.json", "my_requests.jsonl"]:
        (router / name).write_text("{}")
    (router / "training_info.json").write_text(json.dumps({"config": {"out": "/Users/me/runs/1"}}))
    uploaded: dict[str, str] = {}

    def fake_upload(folder: Path, repo_id: str, **_: object) -> str:
        uploaded.update({p.name: p.read_text() for p in folder.iterdir()})
        return f"https://huggingface.co/{repo_id}"

    monkeypatch.setattr(hub, "upload_folder", fake_upload)
    hub.publish(router, "me/router")
    assert sorted(uploaded) == sorted([*ROUTER, "spm.model", "training_info.json"])
    assert "Users" not in uploaded["training_info.json"]


def test_an_incomplete_router_is_not_uploaded(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(RouterFormatError, match=r"model\.safetensors"):
        hub.router_files(tmp_path)
