import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://wheels.vllm.ai/f7096899436ed16da368e23166aa175aab414acc/vllm-0.36.0rc1.dev902%2Bgf70968994-cp311-abi3-manylinux_2_28_x86_64.whl"
ROOT = Path("/root/qwen35-9b-deploy/wheels")
OUTPUT = ROOT / "vllm-f709689943.whl"
SIZE = 236320404
CHUNK = 16 * 1024 * 1024


def download(index):
    start = index * CHUNK
    end = min(SIZE - 1, start + CHUNK - 1)
    path = ROOT / f"vllm-f709689943.part{index:03d}"
    expected = end - start + 1
    if path.is_file() and path.stat().st_size == expected:
        return path
    for _ in range(12):
        current = path.stat().st_size if path.exists() else 0
        if current == expected:
            break
        with path.open("ab") as output:
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "-L",
                    "--connect-timeout",
                    "20",
                    "--speed-time",
                    "45",
                    "--speed-limit",
                    "10240",
                    "--range",
                    f"{start + current}-{end}",
                    URL,
                ],
                stdout=output,
                check=True,
            )
    assert path.stat().st_size == expected, (index, path.stat().st_size, expected)
    print(f"WHEEL_PART_OK {index} {expected}", flush=True)
    return path


ROOT.mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(max_workers=8) as executor:
    parts = list(executor.map(download, range((SIZE + CHUNK - 1) // CHUNK)))
with OUTPUT.open("wb") as output:
    for path in parts:
        output.write(path.read_bytes())
assert OUTPUT.stat().st_size == SIZE
with zipfile.ZipFile(OUTPUT) as wheel:
    assert wheel.testzip() is None
    assert any(name.startswith("vllm/") and name.endswith(".so") for name in wheel.namelist())
print(f"WHEEL_OK {OUTPUT} {SIZE}", flush=True)
