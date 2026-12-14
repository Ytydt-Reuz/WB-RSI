"""Install and verify the public SONIC assets required by this simulation."""
import argparse
import hashlib
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent / 'assets'
REVISION = '6733128a3d8a523b1418b06bca3cdf61c8b0987f'
SOURCE = f'https://huggingface.co/nvidia/GEAR-SONIC/resolve/{REVISION}'
FILES = {
    'sonic_table4/model_encoder.onnx': (50100513, '013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3'),
    'sonic_table4/model_decoder.onnx': (40900688, 'c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed'),
    'sonic_table4/observation_config.yaml': (2336, '466d05947c78af6c76388adfb86e3a2a77b2a1d921a64883ed3d085ebf58de1b'),
    'sonic_native_planner/planner_sonic.onnx': (773952989, '39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea'),
    'sonic_table4/LICENSE': (8886, '24ab66be50d1aca4fc5e029ef76ce4ceaac6557ea21665caf4b140695a76ffee'),
}


def matches(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest() == digest


def install(existing_assets=None, *, check_only=False):
    for relative, (size, digest) in FILES.items():
        destination = ROOT / relative
        if matches(destination, size, digest):
            print(f'Verified {relative}', flush=True)
            continue
        if check_only:
            raise ValueError(f'Missing or mismatched SONIC asset: {relative}. Run python fetch_sonic.py.')
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, prefix='.download-', delete=False) as temporary:
            path = Path(temporary.name)
        try:
            source = (urlopen(f'{SOURCE}/{destination.name}', timeout=120) if existing_assets is None
                      else (existing_assets / relative).open('rb'))
            with source, path.open('wb') as handle:
                shutil.copyfileobj(source, handle, length=1024 * 1024)
            if not matches(path, size, digest):
                raise ValueError(f'Download differs from the pinned public asset: {relative}')
            path.replace(destination)
        finally:
            path.unlink(missing_ok=True)
        print(f'Installed {relative}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check', action='store_true', help='Verify the existing local files without downloading')
    group.add_argument('--from-assets', type=Path, help='Copy from an already downloaded assets directory')
    args = parser.parse_args()
    install(args.from_assets, check_only=args.check)
