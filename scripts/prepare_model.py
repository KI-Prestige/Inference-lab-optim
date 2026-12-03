import argparse, hashlib, json, os, shutil, time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_MODEL = "ELVISIO/Qwen3-30B-A3B-AWQ"
ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def manifest(directory):
    return {str(p.relative_to(directory)): {"size": p.stat().st_size, "sha256": digest(p)}
            for p in directory.rglob("*") if p.is_file()
            and ".cache" not in p.relative_to(directory).parts and p.name != "manifest.json"}

def valid(directory):
    try:
        data = json.loads((directory / "manifest.json").read_text())
        if "config.json" not in data or not any(k.endswith(".safetensors") for k in data):
            return False
        index = directory / "model.safetensors.index.json"
        if index.exists() and not set(json.loads(index.read_text())["weight_map"].values()) <= data.keys():
            return False
        return all((directory/k).is_file() and (directory/k).stat().st_size == v["size"]
                   and digest(directory/k) == v["sha256"] for k,v in data.items())
    except (OSError, ValueError, KeyError, TypeError):
        return False

def copy_checkpoint(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "manifest.json").unlink(missing_ok=True)
    for k in json.loads((src / "manifest.json").read_text()):
        target = dst / k
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.stat().st_size != (src/k).stat().st_size or digest(target) != digest(src/k):
            shutil.copy2(src/k, target)
    shutil.copy2(src / "manifest.json", dst / "manifest.json")

def main():
    from huggingface_hub import HfApi, snapshot_download
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--revision", default=None)
    p.add_argument("--drive", type=Path, default=Path(os.getenv("INFERENCE_DRIVE", "/content/drive/MyDrive/inference-lab")))
    args = p.parse_args()
    drive = args.drive
    if str(drive).startswith("/content/drive/") and not Path("/content/drive/MyDrive").is_dir():
        raise SystemExit("Mount Google Drive from the Colab notebook first.")
    if not drive.is_dir():
        raise SystemExit(f"Persistent root missing: {drive}")
    name = args.model.replace("/", "--")
    registry = drive / "registry" / (name + ".json")
    previous = json.loads(registry.read_text()) if registry.exists() else {}
    revision = args.revision or previous.get("revision")
    if not revision or len(revision) != 40:
        revision = HfApi().model_info(args.model, revision=revision or "main").sha
    local = ROOT / "models" / name / revision
    persistent = drive / "checkpoints" / name / revision
    start = time.perf_counter()
    if valid(local):
        source = "local"
    elif valid(persistent):
        source = "google_drive"
        copy_checkpoint(persistent, local)
    else:
        source = "hugging_face"
        local.mkdir(parents=True, exist_ok=True)
        snapshot_download(args.model, revision=revision, local_dir=str(local))
        (local / "manifest.json").write_text(json.dumps(manifest(local), indent=2))
    if not valid(local): raise RuntimeError("Local checkpoint validation failed")
    if source != "google_drive" and not valid(persistent):
        copy_checkpoint(local, persistent)
        if not valid(persistent): raise RuntimeError("Drive backup validation failed")
    data = dict(model_id=args.model, revision=revision, source=source, local_path=str(local), persistent_path=str(persistent), checkpoint_size_bytes=sum(v['size'] for v in json.loads((local/'manifest.json').read_text()).values()), preparation_time_seconds=time.perf_counter()-start, timestamp=datetime.now(timezone.utc).isoformat())
    registry.parent.mkdir(parents=True, exist_ok=True)
    for path in [registry, ROOT / "model_registry.json"]:
        path.write_text(json.dumps(data, indent=2))
    backup = drive / 'scripts'; backup.mkdir(exist_ok=True)
    shutil.copy2(__file__, backup / 'prepare_model.py')
    print(json.dumps(data, indent=2))

if __name__ == "__main__": main()
