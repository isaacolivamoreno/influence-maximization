"""Download the SNAP ego-Facebook data into data/raw/.

    python scripts/download_data.py

Files (from https://snap.stanford.edu/data/ego-Facebook.html):
    facebook.tar.gz          10 ego networks (.edges, .feat, .egofeat, .featnames, .circles)
    facebook_combined.txt.gz all ego networks merged into one graph

Existing files are kept unless --force is given. data/raw/ is git-ignored.
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
URLS = {
    "facebook.tar.gz": "https://snap.stanford.edu/data/facebook.tar.gz",
    "facebook_combined.txt.gz": "https://snap.stanford.edu/data/facebook_combined.txt.gz",
}


def download(url: str, dest: Path) -> None:
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    print(f"  saved {dest} ({dest.stat().st_size / 1e6:.2f} MB)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = ap.parse_args(argv)
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    for name, url in URLS.items():
        dest = args.raw_dir / name
        if dest.exists() and not args.force:
            print(f"exists, skipping: {dest}")
            continue
        try:
            download(url, dest)
        except Exception as e:  # network problems
            print(f"ERROR downloading {url}: {e}", file=sys.stderr)
            return 1

    fb_dir = args.raw_dir / "facebook"
    if not fb_dir.exists() or args.force:
        with tarfile.open(args.raw_dir / "facebook.tar.gz") as t:
            t.extractall(args.raw_dir, filter="data")
    egos = sorted(int(p.name.split(".")[0]) for p in fb_dir.glob("*.edges"))
    print(f"ego networks found: {egos}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
