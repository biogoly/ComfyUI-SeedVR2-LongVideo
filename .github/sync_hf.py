"""Publish the current Git tree to the existing Hugging Face model repository."""

from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import quote, unquote

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

REPO = "Biogoly/ComfyUI-SeedVR2-LongVideo"
HUB = f"https://huggingface.co/{REPO}"
GITHUB = "https://github.com/biogoly/ComfyUI-SeedVR2-LongVideo"
METADATA = """---
license: mit
language:
- en
tags:
- comfyui
- comfyui-workflow
- custom-nodes
- seedvr2
- video-upscaling
- frame-interpolation
- rife
- multi-gpu
---
"""


def git(*args):
    return subprocess.check_output(["git", *args])


def tree(revision):
    """Only tracked, regular files. Keep CI and the Hub's LFS rules separate."""
    files = {}
    for item in git("ls-tree", "-rz", revision).split(b"\0"):
        if not item:
            continue
        attrs, path = item.decode().split("\t", 1)
        if path.startswith(".github/") or path == ".gitattributes":
            continue
        mode, _, oid = attrs.split()
        if mode not in {"100644", "100755"}:
            raise ValueError(f"Unsupported link or submodule in mirror: {path}")
        files[path] = oid
    return files


def card(readme, files, revision):
    title, body = readme.split("\n", 1)
    if not title.startswith("# "):
        raise ValueError("Expected a level-one title in README.md")
    downloads = {}

    def direct_link(match):
        name = unquote(match[1])
        if name not in files:
            kind = "media" if name.startswith("media/") else "workflow"
            raise ValueError(f"Missing {kind} referenced by README: {name}")
        url = f"{HUB}/resolve/main/{quote(name)}"
        if name.startswith("media/"):
            return f"]({url})"
        downloads[name] = f"{url}?download=true"
        return f"]({downloads[name]})"

    body = re.sub(r"\]\((?:\./)?(workflows/[^)\n]+\.json)\)", direct_link, body)
    body = re.sub(r"\]\((?:\./)?(media/[^)\n?]+\.(?:png|mp4))(?:\?raw=true)?\)", direct_link, body)
    body = body.replace(f"git clone {GITHUB}.git", f"git clone {HUB}")
    # The first SeedVR2 + RIFE entry in the GitHub table is the recommended one.
    featured = next((name for name in downloads
                     if name.startswith("workflows/SeedVR2_LongVideo_RIFE")), None)
    links = [f"[GitHub source]({GITHUB}/tree/{revision})"]
    if featured:
        version = re.search(r"_(v[0-9.]+)\.json$", featured)
        prefix = f"**{version[1]}** · " if version else ""
        links.insert(0, f"{prefix}[Download the SeedVR2 + RIFE workflow]({downloads[featured]})")
    if "CHANGELOG.md" in files:
        links.append(f"[Changelog]({HUB}/blob/main/CHANGELOG.md)")
    intro = (f"Mirrored automatically from [GitHub commit {revision[:7]}]"
             f"({GITHUB}/commit/{revision}). Install the ComfyUI custom nodes before opening a workflow.")
    return METADATA + title + "\n\n" + " · ".join(links) + "\n\n" + intro + "\n" + body


def previous_tree(remote_card):
    # Use the last successful sync, even if several pushes were coalesced.
    match = re.search(re.escape(GITHUB) + r"/commit/([0-9a-f]{40})\)", remote_card)
    if match:
        revision = match[1]
        if subprocess.run(["git", "merge-base", "--is-ancestor", revision, "HEAD"]).returncode == 0:
            return tree(revision)
    print("::warning::Previous source revision unavailable. Skipping removals.")
    return {}


def operations(files, previous, remote, readme, remote_card, *, lfs_hashes=None):
    for name, oid in files.items():
        if name == "README.md":
            if readme == remote_card:
                continue
            data = readme.encode()
        else:
            if remote.get(name) == oid:
                continue
            data = git("cat-file", "blob", oid)
            if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError(f"Refusing to publish an unexpanded LFS pointer: {name}")
            # The Hub may store a regular Git video as LFS. Its pointer has a
            # different blob ID, so compare the content before uploading again.
            if lfs_hashes and name in lfs_hashes and sha256(data).hexdigest() == lfs_hashes[name]:
                continue
        yield CommitOperationAdd(path_in_repo=name, path_or_fileobj=data)

    # Never prune Hub-only additions or independently modified retired files.
    for name in previous.keys() - files.keys():
        if remote.get(name) == previous[name]:
            yield CommitOperationDelete(path_in_repo=name)


def main():
    if os.environ.get("HF_OIDC_RESOURCE") != REPO:
        raise RuntimeError("Expected the repo's GitHub Actions trusted publisher")
    api = HfApi()
    revision = git("rev-parse", "HEAD").decode().strip()
    files = tree(revision)
    readme = card(git("cat-file", "blob", files["README.md"]).decode(), files, revision)
    info = api.model_info(REPO, files_metadata=True)
    remote = {entry.rfilename: entry.blob_id for entry in info.siblings}
    lfs_hashes = {entry.rfilename: entry.lfs.sha256 for entry in info.siblings if entry.lfs}
    current = Path(api.hf_hub_download(REPO, "README.md", revision=info.sha)).read_text(encoding="utf-8")
    updates = list(operations(files, previous_tree(current), remote, readme, current, lfs_hashes=lfs_hashes))
    if not updates:
        print(f"Already synchronized at {revision}")
        return
    result = api.create_commit(
        repo_id=REPO, repo_type="model", operations=updates, parent_commit=info.sha,
        commit_message=f"Sync GitHub main at {revision[:7]}",
        commit_description=f"{GITHUB}/commit/{revision}",
    )
    print(f"Published {len(updates)} changes to {result.commit_url}")


if __name__ == "__main__":
    main()
