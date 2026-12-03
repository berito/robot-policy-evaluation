"""Download a checkpoint folder from a public Google Cloud Storage bucket (e.g. OpenPI's), robustly.

Uses the same layout as OpenPI's own downloader (`<name>.partial/`, renamed to `<name>/` when complete), so it can
also finish a download that OpenPI started. OpenPI's downloader (gcsfs) has no read timeout and can hang on a
stalled request. This script:
  1. lists the remote files (anonymous access; the openpi-assets bucket is public),
  2. downloads only files that are missing or have the wrong size (streamed, with a timeout and retries),
  3. checks every file against the checksum Google stores for it (MD5, or CRC32C for multi-part uploads),
  4. renames `<name>.partial/` to `<name>/` when all files match.

Usage: python download_gcs_checkpoint.py gs://openpi-assets/checkpoints/pi05_libero <OPENPI_DATA_HOME>
"""

import base64
import hashlib
import pathlib
import sys
import time

import gcsfs
import google_crc32c
import requests

CHUNK = 8 * 1024 * 1024


def checksum_ok(path: pathlib.Path, info: dict) -> bool:
    """Compare with Google's stored checksum: MD5 if present; composite (multi-part) objects only have CRC32C."""
    h = hashlib.md5() if info.get("md5Hash") else google_crc32c.Checksum()
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return base64.b64encode(h.digest()).decode() == (info.get("md5Hash") or info["crc32c"])


def fetch(bucket: str, key: str, dest: pathlib.Path, size: int, tries: int = 5) -> None:
    url = f"https://storage.googleapis.com/{bucket}/{key}"
    tmp = dest.with_name(dest.name + ".download")
    for attempt in range(1, tries + 1):
        try:
            have = tmp.stat().st_size if tmp.exists() else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            # timeout=(connect, read): a stalled read now raises instead of waiting forever.
            with requests.get(url, headers=headers, stream=True, timeout=(30, 60)) as r:
                r.raise_for_status()
                if have and r.status_code != 206:  # server ignored the range: start over
                    have = 0
                with open(tmp, "ab" if have else "wb") as f:
                    t0, done = time.time(), have
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - t0 > 30:
                            print(f"  {done / 1e9:.2f}/{size / 1e9:.2f} GB", flush=True)
                            t0 = time.time()
            if tmp.stat().st_size == size:
                tmp.rename(dest)
                return
            print(f"  attempt {attempt}: size {tmp.stat().st_size} != {size}, resuming", flush=True)
        except (requests.RequestException, OSError) as e:
            print(f"  attempt {attempt} failed: {e}", flush=True)
        time.sleep(5 * attempt)
    raise RuntimeError(f"could not download {key}")


def main() -> int:
    url, data_home = sys.argv[1], pathlib.Path(sys.argv[2])
    bucket, prefix = url.removeprefix("gs://").split("/", 1)
    final = data_home / bucket / prefix
    partial = final.with_suffix(".partial")
    if final.exists():
        print(f"already complete: {final}")
        return 0
    partial.mkdir(parents=True, exist_ok=True)

    fs = gcsfs.GCSFileSystem(token="anon")
    remote = {p: fs.info(p) for p in fs.find(f"{bucket}/{prefix}")}
    print(f"remote: {len(remote)} files, {sum(i['size'] for i in remote.values()) / 1e9:.2f} GB", flush=True)

    bad = []
    for path, info in sorted(remote.items(), key=lambda kv: kv[1]["size"]):
        rel = path[len(f"{bucket}/{prefix}/") :]
        dest = partial / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size != info["size"]:
            print(f"download {rel} ({info['size'] / 1e9:.2f} GB)", flush=True)
            fetch(bucket, path[len(bucket) + 1 :], dest, info["size"])
        ok = checksum_ok(dest, info)
        print(f"{'ok ' if ok else 'BAD'} {rel}", flush=True)
        if not ok:
            bad.append(rel)

    if bad:
        print(f"checksum mismatch in {len(bad)} files: {bad}; partial folder kept")
        return 1
    partial.rename(final)
    print(f"complete: {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
