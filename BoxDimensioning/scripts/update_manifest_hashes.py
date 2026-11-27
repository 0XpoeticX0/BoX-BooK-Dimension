import hashlib
import json
from pathlib import Path

p = Path("BoxDimensioning/data/benchmark_20/manifest.json")
with open(p) as f:
    manifest = json.load(f)

for item in manifest:
    file_path = Path("BoxDimensioning/data/benchmark_20") / item["relative_path"]
    data = file_path.read_bytes()
    size = len(data)
    sha = hashlib.sha256(data).hexdigest()[:16]
    item["file_size_bytes"] = size
    item["sha256_prefix"] = sha
    print(f"[{item['sample_id']:02d}] {item['file_name']:28s} | size: {size:8d} | sha: {sha}")

with open(p, "w") as f:
    json.dump(manifest, f, indent=2)
print("Updated manifest with size and hash!")
