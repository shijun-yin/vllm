import json
import re
import struct
import subprocess
from pathlib import Path

ROOT = Path("/root/qwen35-9b-deploy/models/Muse-Glimmer-1.5-30B")
BASE = "https://modelscope.cn/api/v1/models/meta-models/Muse-Glimmer-1.5-30B/repo?Revision=master&FilePath="
HF_BASE = "https://hf-mirror.com/meta-models/Muse-Glimmer-1.5-30B/resolve/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
DOWNLOAD = ROOT / ".cache/huggingface/download"
TREE = json.loads(next((ROOT / ".cache/huggingface/trees").glob("*.json")).read_text())["files"]
MAP_PATH = ROOT / ".cache/huggingface/curl-resume-map.json"
RESUME_MAP = json.loads(MAP_PATH.read_text()) if MAP_PATH.is_file() else {}


def curl(url, *args):
    subprocess.run(
        [
            "curl",
            "--fail",
            "-L",
            "--connect-timeout",
            "15",
            "--speed-time",
            "45",
            "--speed-limit",
            "10240",
            "--retry",
            "5",
            "--retry-all-errors",
            "--retry-delay",
            "2",
            *args,
            url,
        ],
        check=True,
    )


for relative, metadata in TREE.items():
    destination = ROOT / relative
    if destination.is_file() and destination.stat().st_size == metadata["size"]:
        continue
    url = f"{BASE}{relative}"
    partial = DOWNLOAD / f"curl-{Path(relative).name}.incomplete"
    if relative in RESUME_MAP:
        partial = DOWNLOAD / RESUME_MAP[relative]
    else:
        try:
            headers = subprocess.check_output(
                ["curl", "-fsSIL", "--connect-timeout", "15", "--max-time", "45", f"{HF_BASE}/{relative}"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            etags = [value.strip().removeprefix("W/").strip('"') for value in re.findall(r"(?im)^(?:x-linked-)?etag:\s*(\S+)", headers)]
            candidates = [
                path
                for path in DOWNLOAD.glob("*.incomplete")
                if any(etag and etag in path.name for etag in etags)
            ]
            if candidates:
                partial = max(candidates, key=lambda path: path.stat().st_size)
        except subprocess.CalledProcessError:
            pass
    RESUME_MAP[relative] = partial.name
    MAP_PATH.write_text(json.dumps(RESUME_MAP, sort_keys=True))
    partial.parent.mkdir(parents=True, exist_ok=True)
    print(f"DOWNLOAD {relative} resume={partial.stat().st_size if partial.exists() else 0} target={metadata['size']} partial={partial.name}", flush=True)
    curl(url, "-C", "-", "-o", str(partial))
    assert partial.stat().st_size == metadata["size"], (
        relative,
        partial.stat().st_size,
        metadata["size"],
    )
    if relative.endswith(".safetensors"):
        with partial.open("rb") as handle:
            header_size = struct.unpack("<Q", handle.read(8))[0]
            json.loads(handle.read(header_size))
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial.replace(destination)
    print(f"COMPLETE {relative}", flush=True)

for relative, metadata in TREE.items():
    path = ROOT / relative
    assert path.is_file(), relative
    assert path.stat().st_size == metadata["size"], relative
print("MUSE_TARGET_COMPLETE", flush=True)
