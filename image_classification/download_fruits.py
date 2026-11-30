"""Download a diverse subset of the official Fruits-360 100x100 dataset.

Usage: python download_fruits.py
Optional: python download_fruits.py --train 120 --test 40
Optional: python download_fruits.py --single-variety

Counts are per fruit label, not per variety. The official training/test split
is preserved. Frames are sampled evenly by numeric index within each rotation
sequence and across several varieties. No extra Python libraries are needed.
"""

import argparse
import concurrent.futures
import json
import os
from collections import defaultdict
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

REPO = "fruits-360/fruits-360-100x100"
API = f"https://api.github.com/repos/{REPO}"
RAW = f"https://raw.githubusercontent.com/{REPO}"
ROOT = Path(__file__).resolve().parent / "fruits"
# Prefer different named varieties over multiple numbered sessions of one variety.
PREFERENCES = {
    "apple": ["Apple Red", "Apple Golden", "Apple Granny Smith",
              "Apple Pink Lady", "Apple Red Delicious", "Apple Braeburn"],
    "banana": ["Banana", "Banana Lady Finger", "Banana Red"],
}
SINGLE_CLASSES = {"apple": "Apple Red 1", "banana": "Banana 1"}
FRAME = re.compile(r"^(?:(r\d*)_)?(\d+)_100\.(?:jpg|jpeg|png)$", re.IGNORECASE)


def fetch(url, api=False):
    headers = {"User-Agent": "fruit-classification-tutorial"}
    if api:
        headers["Accept"] = "application/vnd.github+json"
        if os.environ.get("GITHUB_TOKEN"):
            headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=30) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code in (403, 429):
                raise RuntimeError(f"GitHub rate limit or access restriction: {url}. Try again later, or set GITHUB_TOKEN for API requests.") from exc
            if exc.code < 500 or attempt == 2:
                raise
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Could not download {url}")


def list_directory(path, ref):
    path = quote(path, safe="/")
    data = json.loads(fetch(f"{API}/contents/{path}?ref={quote(ref, safe='')}", api=True))
    if not isinstance(data, list):
        raise RuntimeError(f"Expected a directory: {path}")
    return data


def list_images(split, variety, ref):
    return sorted(item["name"] for item in list_directory(f"{split}/{variety}", ref)
                  if item["type"] == "file" and item["name"].lower().endswith((".jpg", ".jpeg", ".png")))


def natural_key(name):
    return tuple(int(part) if part.isdigit() else part.lower()
                 for part in re.split(r"(\d+)", name))


def choose_varieties(available, label, single=False):
    if single:
        variety = SINGLE_CLASSES[label]
        if variety not in available:
            raise RuntimeError(f"Could not find {variety} in both source splits")
        return [variety]
    selected = []
    for base in PREFERENCES[label]:
        # Match a named variety followed only by an optional numeric session suffix.
        matches = sorted((name for name in available
                          if re.fullmatch(re.escape(base) + r"(?: \d+)?", name, re.I)),
                         key=natural_key)
        if matches:
            selected.append(matches[0])
    if not selected:
        raise RuntimeError(f"No matching {label} varieties available")
    return selected


def distribute(count, capacities):
    """Allocate as equally as possible, never exceeding a group's capacity."""
    quotas = [0] * len(capacities)
    for _ in range(min(count, sum(capacities))):
        i = min((i for i in range(len(capacities)) if quotas[i] < capacities[i]),
                key=lambda i: (quotas[i], i))
        quotas[i] += 1
    return quotas


def spread(names, count):
    """Select one frame from the middle of each equal-sized interval."""
    count = min(count, len(names))
    if count == 0:
        return []
    # Integer arithmetic avoids rounding collisions, and does not oversample
    # the beginning/end of a rotation (which may show almost the same angle).
    return [names[((2 * i + 1) * len(names)) // (2 * count)]
            for i in range(count)]


def interleave(groups):
    """Alternate groups so that the first displayed images are also diverse."""
    return [group[i] for i in range(max(map(len, groups), default=0))
            for group in groups if i < len(group)]


def sample_rotations(names, count):
    groups = defaultdict(list)
    for name in names:
        match = FRAME.fullmatch(name)
        # Preserve unexpected filenames as their own fallback sequence.
        group = (match.group(1) or "") if match else "other"
        groups[group].append(name)
    sequences = [sorted(groups[k], key=natural_key) for k in sorted(groups, key=natural_key)]
    quotas = distribute(count, [len(g) for g in sequences])
    return interleave([spread(g, q) for g, q in zip(sequences, quotas)])


def local_name(variety, name):
    # Different varieties frequently contain identical source filenames.
    return f"{variety.replace(' ', '_')}__{name}"


def download_image(job):
    url, dest = job
    if dest.exists() and dest.stat().st_size > 0:
        return
    data = fetch(url)
    if not (data.startswith(b"\xff\xd8") or data.startswith(b"\x89PNG\r\n\x1a\n")):
        raise ValueError(f"Not an image: {url}")
    temp = dest.with_suffix(dest.suffix + ".part")
    temp.write_bytes(data)
    temp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=80, help="training images per fruit label (default: 80)")
    parser.add_argument("--test", type=int, default=30, help="test images per fruit label (default: 30)")
    parser.add_argument("--single-variety", action="store_true", help="use only Apple Red 1 and Banana 1, with even frame sampling")
    args = parser.parse_args()
    if min(args.train, args.test) < 1:
        parser.error("--train and --test must be positive")

    ROOT.mkdir(exist_ok=True)
    manifest_path = ROOT / "manifest.json"
    if manifest_path.exists():
        ref = json.loads(manifest_path.read_text(encoding="utf-8"))["revision"]
    else:
        ref = json.loads(fetch(f"{API}/commits/main", api=True))["sha"]

    # Discover exact class folder names at the pinned revision, not just at main.
    available = None
    for split in ("Training", "Test"):
        names = {item["name"] for item in list_directory(split, ref) if item["type"] == "dir"}
        available = names if available is None else available & names
    classes = {label: choose_varieties(available, label, args.single_variety)
               for label in PREFERENCES}
    manifest = {"source": f"https://github.com/{REPO}", "revision": ref,
                "license": "CC BY-SA 4.0", "credit": "Mihai Oltean, Fruits-360 dataset, 2017-",
                "classes": classes, "sampling": "balanced varieties; evenly spaced numeric frames per rotation",
                "files": {}, "source_files": {}}
    jobs = []
    for split, local, count in [("Training", "train", args.train), ("Test", "test", args.test)]:
        manifest["files"][local] = {}
        manifest["source_files"][local] = {}
        for label, varieties in classes.items():
            all_names = [list_images(split, v, ref) for v in varieties]
            quotas = distribute(count, [len(n) for n in all_names])
            by_variety = [[(v, name) for name in sample_rotations(names, quota)]
                          for v, names, quota in zip(varieties, all_names, quotas)]
            selected = interleave(by_variety)
            if not selected:
                raise RuntimeError(f"No images found for {split}/{label}")
            folder = ROOT / local / label
            folder.mkdir(parents=True, exist_ok=True)
            manifest["files"][local][label] = [local_name(v, n) for v, n in selected]
            manifest["source_files"][local][label] = {
                local_name(v, n): f"{split}/{v}/{n}" for v, n in selected}
            for variety, name in selected:
                path = quote(f"{split}/{variety}/{name}", safe="/")
                jobs.append((f"{RAW}/{ref}/{path}", folder / local_name(variety, name)))
            print(f"{local}/{label}: {len(selected)} images", flush=True)
            for v, q in zip(varieties, quotas):
                print(f"  {v}: {q}", flush=True)

    # Publish the manifest only after the selected files exist; the old manifest
    # remains usable if a replacement download fails. Existing extras are safe:
    # the notebook reads the selected filenames from manifest.json.
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for i, _ in enumerate(pool.map(download_image, jobs), start=1):
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} images ready", flush=True)
    temp = manifest_path.with_suffix(".json.part")
    temp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temp.replace(manifest_path)
    (ROOT / "SOURCE.txt").write_text(
        f"Mihai Oltean, Fruits-360 dataset, 2017-\nhttps://github.com/{REPO}\n"
        f"Revision: {ref}\nCC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/\n"
        "Original image files; renamed locally to include the variety. Official Training/Test split preserved.\n",
        encoding="utf-8")
    print(f"Ready: {ROOT}")


if __name__ == "__main__":
    main()
