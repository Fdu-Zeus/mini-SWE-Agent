"""Pinned official small-model downloads, bounded parallel ranges, final SHA256 verification."""
import argparse
import concurrent.futures
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "Qwen2.5-Coder-1.5B-Instruct": {"model.safetensors": "c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8"},
    "Qwen3-1.7B": {
        "model-00001-of-00002.safetensors": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
        "model-00002-of-00002.safetensors": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"},
}
CONFIG_FILES = {"LICENSE","README.md","config.json","generation_config.json","merges.txt",
    "tokenizer.json","tokenizer_config.json","vocab.json","model.safetensors.index.json"}

def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8*1024**2):
            checksum.update(chunk)
    return checksum.hexdigest()

def download(entry: dict, repository: str, destination: Path) -> None:
    path = destination/entry["Path"]
    if path.exists() and digest(path) == entry["Sha256"]:
        return
    url = repository+"?Revision="+entry["Revision"]+"&FilePath="+entry["Path"]
    temporary = path.with_suffix(path.suffix+".download")
    if entry["Size"] < 256*1024**2:
        with urllib.request.urlopen(url,timeout=90) as response,temporary.open("wb") as target:
            shutil.copyfileobj(response,target,length=4*1024**2)
    else:
        previous = path.with_suffix(path.suffix+".part")
        prefix = previous.stat().st_size if previous.exists() else 0
        if prefix > entry["Size"]:
            raise ValueError("Unexpected old partial file size")
        with temporary.open("wb") as target:
            if prefix:
                with previous.open("rb") as source:
                    shutil.copyfileobj(source,target,length=4*1024**2)
            target.truncate(entry["Size"])
        step = (entry["Size"]-prefix+3)//4
        def segment(bounds: tuple[int,int]) -> None:
            first,last = bounds
            request = urllib.request.Request(url,headers={"Range":f"bytes={first}-{last}"})
            with urllib.request.urlopen(request,timeout=90) as response,temporary.open("r+b") as target:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {first}-{last}/{entry['Size']}":
                    raise ValueError("Server did not honor exact download range")
                target.seek(first)
                remaining = last-first+1
                while remaining:
                    chunk = response.read(min(4*1024**2,remaining))
                    if not chunk:
                        raise ValueError("Incomplete model range")
                    target.write(chunk)
                    remaining -= len(chunk)
            print(f"completed range {path.name} {first}-{last}",flush=True)
        ranges = [(first,min(first+step,entry["Size"])-1) for first in range(prefix,entry["Size"],step)] if step else []
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(segment,ranges))
    if digest(temporary) != entry["Sha256"]:
        raise ValueError("Full model file hash mismatch: "+path.name)
    temporary.replace(path)
    print("SHA256 verified "+path.name,flush=True)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=list(MODELS),default="Qwen3-1.7B")
    args = parser.parse_args()
    destination = ROOT/".runtime/models"/args.model
    destination.mkdir(parents=True,exist_ok=True)
    repository = "https://modelscope.cn/api/v1/models/Qwen/"+args.model+"/repo"
    raw = urllib.request.urlopen(repository+"/files?Revision=master&Recursive=true",timeout=30).read()
    entries = [x for x in json.loads(raw)["Data"]["Files"] if x["Path"] in CONFIG_FILES|set(MODELS[args.model])]
    weights = {x["Path"]:x["Sha256"] for x in entries if x["Path"].endswith(".safetensors")}
    if weights != MODELS[args.model] or sum(x["Size"] for x in entries)>4_500_000_000:
        raise ValueError("Pinned small-model weights or resource limit changed")
    (destination/"modelscope_files.json").write_bytes(raw)
    for entry in entries:
        download(entry,repository,destination)
    (destination/"verified_files.json").write_text(json.dumps(entries,indent=2))
    print("MODEL_DOWNLOAD_COMPLETE",flush=True)

if __name__ == "__main__":
    main()
