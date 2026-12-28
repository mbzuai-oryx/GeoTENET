"""Download the Earth-Bench data (Hugging Face Sssunset/Earth-Bench, Apache-2.0, ~16 GB) at a pinned commit and restore two questions' files."""
import filecmp
import json
import shutil
import sys
import time
from pathlib import Path

REPO_ID = "Sssunset/Earth-Bench"
COMMIT = "49ce6b784c038b63b0817cbfa8211eb053b47e37"
RESTORE = Path(__file__).resolve().parent / "data/data_restore.json"


def download(out):
    from huggingface_hub import snapshot_download
    for attempt in range(60):
        try:
            snapshot_download(repo_id=REPO_ID, repo_type="dataset", revision=COMMIT, local_dir=str(out), max_workers=4)
            print("download done", flush=True)
            return
        except Exception as error:   # a 429 arrives as HfHubHTTPError or, from the HEAD call, LocalEntryNotFoundError
            print(f"attempt {attempt}: {type(error).__name__} ({str(error)[:120]}), waiting 330 s", flush=True)
            time.sleep(330)
    raise SystemExit("download did not finish after 60 attempts")


def restore(out):
    plan = json.loads(RESTORE.read_text())["copy"]
    for question, item in plan.items():
        target, source = out / f"question{question}", out / item["from"]
        copied = 0
        for name in item["files"]:
            if (target / name).exists():
                if not filecmp.cmp(target / name, source / name, shallow=False):
                    raise SystemExit(f"{target / name} exists and differs from {source / name}")
                continue
            shutil.copy2(source / name, target / name)
            copied += 1
        print(f"question{question}: {copied} files copied from {item['from']} ({len(item['files'])} listed)")


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    download(out)
    restore(out)


if __name__ == "__main__":
    main()
