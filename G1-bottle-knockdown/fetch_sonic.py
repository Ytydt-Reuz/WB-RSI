"""Fetch the six pinned SONIC files used by the native G1 replay."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def matches(path, record):
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == record["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = Path(__file__).with_name("evidence") / "sonic_assets.json"
    args.output.mkdir(parents=True, exist_ok=True)
    for name, record in json.loads(manifest.read_text()).items():
        destination = args.output / name
        if matches(destination, record):
            print(f"Verified {name}")
            continue
        with NamedTemporaryFile(dir=args.output, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with urlopen(record["url"], timeout=120) as source, temporary.open("wb") as stream:
                shutil.copyfileobj(source, stream)
            if not matches(temporary, record):
                raise ValueError(f"Downloaded file differs from the pinned asset: {name}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Installed {name}")


if __name__ == "__main__":
    main()
