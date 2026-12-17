"""Local files or the Hugging Face Hub: one rule for every input, and uploads.

    resolve_file("~/data/toolicorn.json")          -> that local file
    resolve_file("owner/name")                     -> owner/name/<default_filename> from the Hub
    resolve_file("owner/name/sub/file.json")       -> that file from the Hub
    resolve_dir("~/runs/.../router")               -> that local folder
    resolve_dir("owner/name")                      -> a snapshot of the Hub repo

A spec that looks like a local path (absolute, ~, ./, ../, a drive letter or a bare file name) and does not exist
raises SourceNotFoundError: it is never sent to the Hub by accident.
"""

import json
import logging
import re
import shutil
import tempfile
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Literal

from huggingface_hub import HfApi, hf_hub_download, snapshot_download, try_to_load_from_cache
from huggingface_hub import file_exists as hub_file_exists
from huggingface_hub.errors import (
    EntryNotFoundError,
    HfHubHTTPError,
    HFValidationError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from toolicorn.config.constants import CONFIG_FILE, TRAINING_INFO_FILE
from toolicorn.errors import HubError, RouterFormatError, SourceNotFoundError
from toolicorn.jsonfile import read_json_object

logger = logging.getLogger(__name__)

RepoType = Literal["dataset", "model"]

_HUB_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+(/.+)?$")
_LOCAL_SUFFIXES = (".json", ".jsonl", ".pt")

# The files a router needs: what Toolicorn.save_pretrained writes (model, tokenizer, toolicorn_config.json) plus
# training_info.json. Nothing else in a router folder is uploaded (validation reports, request files, ...).
_MODEL_FILES = ("config.json", "model.safetensors", "model-*-of-*.safetensors", "model.safetensors.index.json")
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.txt",
    "vocab.json",
    "merges.txt",
    "spm.model",
    "sentencepiece.bpe.model",
)
ROUTER_FILES = (*_MODEL_FILES, *_TOKENIZER_FILES, CONFIG_FILE, TRAINING_INFO_FILE)
# errors of the Hub client that mean "not there / not reachable": turned into HubError with a clear message
_HUB_ERRORS = (RepositoryNotFoundError, RevisionNotFoundError, EntryNotFoundError, HfHubHTTPError, HFValidationError)


def looks_local(spec: str) -> bool:
    """Whether spec looks like a local path rather than a Hugging Face repo id."""
    return (
        spec.startswith(("/", "~", "./", "../", "\\"))
        or ":" in spec[:3]  # a Windows drive letter
        or not _HUB_ID.match(spec)
        or spec.split("/")[1].endswith(_LOCAL_SUFFIXES)
    )


def _hub_error(spec: str, error: Exception) -> HubError:
    return HubError(
        f"{spec!r} is not a local path and could not be loaded from the Hugging Face Hub "
        f"({type(error).__name__}: {error}). Local: check that the path exists. Hub: check the repo id, and for "
        "private repos that HF_TOKEN is set or you ran `hf auth login`."
    )


def _repo_and_file(spec: str, default_filename: str) -> tuple[str, str]:
    parts = spec.split("/")
    return "/".join(parts[:2]), "/".join(parts[2:]) or default_filename


def resolve_file(
    spec: str, default_filename: str, *, repo_type: RepoType = "dataset", revision: str | None = None
) -> Path:
    """A local file, or the file downloaded from the Hub.

    Raises:
        SourceNotFoundError: a local-looking path that does not exist.
        HubError: the Hub has no such repo or file, or it cannot be reached.
    """
    path = Path(spec).expanduser()
    if path.is_file():
        return path
    if looks_local(spec):
        msg = f"local file not found: {path}"
        raise SourceNotFoundError(msg)
    repo, filename = _repo_and_file(spec, default_filename)
    try:
        return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type=repo_type, revision=revision))
    except _HUB_ERRORS as e:
        raise _hub_error(spec, e) from e


def resolve_dir(spec: str, *, repo_type: RepoType = "model", revision: str | None = None) -> Path:
    """A local folder, or a snapshot of the Hub repo.

    Raises:
        SourceNotFoundError: a local-looking path that does not exist.
        HubError: the Hub has no such repo, or it cannot be reached.
    """
    path = Path(spec).expanduser()
    if path.is_dir():
        return path
    if looks_local(spec) or spec.count("/") != 1:
        msg = f"local folder not found: {path}"
        raise SourceNotFoundError(msg)
    try:
        return Path(snapshot_download(spec, repo_type=repo_type, revision=revision))
    except _HUB_ERRORS as e:
        raise _hub_error(spec, e) from e


def file_exists(spec: str | None, default_filename: str, *, revision: str | None = None) -> bool:
    """Whether spec is a local file or a file on the Hub (checked without downloading it).

    Offline, a Hub file counts as existing if it is in the local cache.
    """
    if not spec:
        return False
    if Path(spec).expanduser().is_file():
        return True
    if looks_local(spec):
        return False
    repo, filename = _repo_and_file(spec, default_filename)
    try:
        return hub_file_exists(repo, filename, repo_type="dataset", revision=revision)
    except _HUB_ERRORS:
        cached = try_to_load_from_cache(repo, filename, repo_type="dataset", revision=revision)
        return isinstance(cached, str)


def dataset_commit(spec: str, *, revision: str | None = None) -> str | None:
    """The commit of a Hub dataset (to pin it), or None for a local file or when the Hub cannot be reached.

    Args:
        spec: the dataset as configured: a local file or "owner/name[/file.json]".
        revision: a branch, tag or commit to resolve (default: the main branch).
    """
    if looks_local(spec) or Path(spec).expanduser().is_file():
        return None
    repo, _ = _repo_and_file(spec, "")
    try:
        return str(HfApi().dataset_info(repo, revision=revision).sha)
    except _HUB_ERRORS as e:
        logger.warning("could not resolve the commit of the dataset %s (%s): the split is not pinned", repo, e)
        return None


def publishable_info(info: dict[str, Any]) -> dict[str, Any]:
    """training_info without local paths (they mean nothing elsewhere and reveal your folders).

    Local data files are dropped (Hub specs stay); the stored fingerprints tell anyone validating the router
    whether their data is the one it was trained on.
    """
    out: dict[str, Any] = json.loads(json.dumps(info))
    config = out.get("config", {})
    data = config.get("data", {})
    keys = [(data, k) for k in ("tools", "train", "val", "hard_negatives")] + [(config, "out")]
    for group, key in keys:
        value = group.get(key)
        if isinstance(value, str) and looks_local(value):
            group[key] = None
    return out


def router_files(folder: Path) -> list[Path]:
    """The files of a router folder that the router needs (ROUTER_FILES); all others are left out.

    Raises:
        RouterFormatError: the folder lacks the model, the tokenizer or toolicorn_config.json.
    """
    files = [p for p in sorted(folder.iterdir()) if p.is_file() and any(fnmatch(p.name, n) for n in ROUTER_FILES)]
    names = {p.name for p in files}
    missing = [n for n in ("config.json", "tokenizer_config.json", CONFIG_FILE) if n not in names]
    if not any(fnmatch(n, "model*.safetensors") for n in names):
        missing.append("model.safetensors")
    if missing:
        msg = f"{folder} is not a complete router: {', '.join(missing)} missing"
        raise RouterFormatError(msg)
    return files


def upload_folder(folder: Path, repo_id: str, *, private: bool, commit_message: str) -> str:
    """Upload a folder as a model repo (created if needed); returns the repo URL."""
    api = HfApi()
    try:
        api.create_repo(repo_id, private=private, exist_ok=True)
        api.upload_folder(repo_id=repo_id, folder_path=str(folder), commit_message=commit_message)
    except _HUB_ERRORS as e:
        raise _hub_error(repo_id, e) from e
    return f"https://huggingface.co/{repo_id}"


def publish(router: str | Path, repo_id: str, *, private: bool = True) -> str:
    """Upload the files a router needs (router_files) to the Hub, training_info with local paths removed.

    Others can then validate it on the same split and evaluation protocol. Everything else in the folder
    (validation reports, request files) stays local.

    Returns:
        The repo URL.
    """
    router_dir = resolve_dir(str(router), repo_type="model")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "router"
        folder.mkdir()
        files = router_files(router_dir)
        for f in files:
            shutil.copy2(f, folder / f.name)
        skipped = sorted(p.name for p in router_dir.iterdir() if p.is_file() and p not in files)
        if skipped:
            logger.info("not uploaded (not part of the router): %s", ", ".join(skipped))
        info_path = folder / TRAINING_INFO_FILE
        if info_path.exists():
            info = read_json_object(info_path, error=RouterFormatError)
            info_path.write_text(json.dumps(publishable_info(info), indent=2), encoding="utf-8")
        url = upload_folder(folder, repo_id, private=private, commit_message="Upload Toolicorn router")
    logger.info("uploaded to %s (%s)", url, "private" if private else "public")
    return url
