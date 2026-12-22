#!/usr/bin/env python3
"""Rebuild dataset/feynman_i_9_18.csv from the public Zenodo archive.

Source: https://zenodo.org/records/21390410 (CC-BY-4.0), "AI Feynman problems
data"; underlying problems from Udrescu & Tegmark, Sci. Adv. 6 (2020).
Feynman I.9.18: y = G*m1*m2 / ((x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2).

The archive is about 2 GB. It is streamed, not stored: only the one member is
kept (under dataset/raw/, which is never committed). The source has y first;
the output has the columns x0..x8,y. Values are copied as text, unchanged.
Column meaning: x0..x8 = m1, m2, G, x1, x2, y1, y2, z1, z2.
"""

import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/api/records/21390410/files/AIF_data_zenodo.tgz/content"
MEMBER = "noise_0.000/pb004_I_9_18_data.csv"
RAW_SHA256 = "f0d78641bd9a984cdfc69f41c0a04a7f2c3084af8e1e3cfa7b697c4833dc1285"
OUT_SHA256 = "f7177308f302b58b3ea8cef1ec89fd61a471f8c17c1d7d19d12b1697981ec944"
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "dataset" / "raw" / "pb004_I_9_18_data.csv"
OUT = ROOT / "dataset" / "feynman_i_9_18.csv"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_raw() -> bytes:
    if RAW.exists() and sha256(RAW.read_bytes()) == RAW_SHA256:
        return RAW.read_bytes()
    print(f"streaming {URL}", flush=True)
    with urllib.request.urlopen(URL, timeout=120) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                if member.name.removeprefix("./").endswith(MEMBER):
                    data = archive.extractfile(member).read()
                    RAW.parent.mkdir(parents=True, exist_ok=True)
                    RAW.write_bytes(data)
                    return data
    sys.exit(f"member {MEMBER} not found in the archive")


def main() -> None:
    raw = fetch_raw()
    if sha256(raw) != RAW_SHA256:
        sys.exit(f"raw member checksum mismatch: {sha256(raw)}")

    lines = raw.decode("ascii").splitlines()
    header = lines[0].split(",")
    want = [f"x{i}" for i in range(9)] + ["y"]
    order = [header.index(name) for name in want]
    rows = [",".join(want)]
    for line in lines[1:]:
        cells = line.split(",")
        rows.append(",".join(cells[i] for i in order))

    # Keep the source's line ending so the bytes match the recorded checksum.
    newline = "\r\n" if b"\r\n" in raw else "\n"
    data = (newline.join(rows) + newline).encode("ascii")
    OUT.write_bytes(data)
    status = "matches" if sha256(data) == OUT_SHA256 else "DIFFERS FROM"
    print(f"wrote {OUT} ({len(rows) - 1} rows), sha256 {sha256(data)} {status} the expected value")
    if sha256(data) != OUT_SHA256:
        sys.exit(1)


if __name__ == "__main__":
    main()
