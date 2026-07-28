"""Fetch + extract the LHC AE-latent dataset (frugal, resumable).

Downloads the Belis/Wozniak et al. released latents from Zenodo
(record 10.5281/zenodo.7673769, a single ~1.78 GB ``QML_paper_data.tar.gz`` of HDF5
files under the key ``latent_space``), extracts them into ``hep_dir``, auto-writes a
``hep_manifest.json`` (which file is background-train / background-test / each signal,
for the requested per-jet latent dim) and a ``hep_provenance.json`` record.

Resumable: a partial archive is continued via an HTTP Range request; an already-extracted
tree is reused. By default the archive is deleted after extraction — pass
``--keep-archive`` to retain it.

Usage (large download, ~1.8 GB):
    uv run python -m qsvae.hep_fetch --latent-dim 8
    uv run python -m qsvae.hep_fetch --latent-dim 8 --keep-archive
After it finishes, OPEN hep_manifest.json and verify the role->filename mapping is correct
(the auto-discovery is heuristic); fix it by hand if the released filenames differ.
"""

from __future__ import annotations

import argparse
import json
import tarfile
import urllib.request
from pathlib import Path

from .config import DataConfig
from .hep import _auto_discover

ZENODO_DOI = "10.5281/zenodo.7673769"
ARCHIVE_NAME = "QML_paper_data.tar.gz"
ARCHIVE_URL = f"https://zenodo.org/records/7673769/files/{ARCHIVE_NAME}?download=1"


def _download(url: str, dest: Path) -> None:
    """Stream ``url`` -> ``dest`` with HTTP-Range resume and a simple progress print."""
    existing = dest.stat().st_size if dest.exists() else 0
    req = urllib.request.Request(url)
    if existing:
        req.add_header("Range", f"bytes={existing}-")
    try:
        resp = urllib.request.urlopen(req)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # range not satisfiable -> already complete
            print(f"  archive already complete ({existing/1e9:.2f} GB)")
            return
        raise
    total = int(resp.headers.get("Content-Length", 0)) + existing
    mode = "ab" if existing and resp.status == 206 else "wb"
    if mode == "wb":
        existing = 0
    done = existing
    chunk = 1 << 20  # 1 MiB
    with open(dest, mode) as fh:
        while True:
            buf = resp.read(chunk)
            if not buf:
                break
            fh.write(buf)
            done += len(buf)
            if total:
                print(f"\r  download {done/1e9:.2f}/{total/1e9:.2f} GB "
                      f"({100*done/total:.1f}%)", end="", flush=True)
    print()


def _extract_by_dim(archive: Path, out_dir: Path) -> dict[int, list[str]]:
    """Extract every ``.h5`` in the tarball, routing each to ``out_dir/l<dim>/`` by its *actual*
    per-jet latent dimension (read from the ``latent_space`` array shape (n, 2, l)). The tarball
    ships all dims (4/8/16/32) in per-dim subdirs whose names we don't assume — organizing by the
    measured shape is robust to that naming. Returns {dim: [basenames]}."""
    import shutil

    import h5py

    tmp = out_dir / "_extract_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    by_dim: dict[int, list[str]] = {}
    with tarfile.open(archive, "r:*") as tar:
        for m in tar.getmembers():
            if not m.isfile() or not m.name.endswith(".h5"):
                continue
            base = Path(m.name).name
            m.name = base  # flatten into the temp dir
            tar.extract(m, tmp, filter="data")
            src = tmp / base
            try:
                with h5py.File(src, "r") as f:
                    shp = f["latent_space"].shape  # (n, 2, l)
                dim = int(shp[2]) if len(shp) >= 3 else int(shp[1])
            except Exception as e:
                print(f"  [warn] {base}: cannot read latent dim ({e}); skipping")
                src.unlink(missing_ok=True)
                continue
            ddir = out_dir / f"l{dim}"
            ddir.mkdir(exist_ok=True)
            target = ddir / base
            if target.exists() and target.stat().st_size == src.stat().st_size:
                src.unlink()
            else:
                src.replace(target)
            by_dim.setdefault(dim, []).append(base)
    shutil.rmtree(tmp, ignore_errors=True)
    return {d: sorted(v) for d, v in by_dim.items()}


def main(argv: list[str] | None = None) -> None:
    d = DataConfig()
    ap = argparse.ArgumentParser(description="download + extract the HEP AE-latent dataset (Zenodo)")
    ap.add_argument("--out", default=d.hep_dir, help="destination dir (default: DataConfig.hep_dir)")
    ap.add_argument("--latent-dim", type=int, default=d.hep_latent_dim,
                    help="per-jet latent dim to target in the manifest (4/8/16/32)")
    ap.add_argument("--url", default=ARCHIVE_URL, help="override the archive URL")
    ap.add_argument("--keep-archive", action="store_true", help="do not delete the tarball after extract")
    ap.add_argument("--skip-download", action="store_true", help="extract/manifest only (archive present)")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / ARCHIVE_NAME

    if not args.skip_download:
        print(f"Downloading {ARCHIVE_NAME} from Zenodo ({ZENODO_DOI}) -> {out_dir}")
        _download(args.url, archive)

    # Extract every shipped dim into out_dir/l<dim>/ (organized by measured shape). Skip only when
    # ALL dims shipped in the archive are already organized, so an interrupted extraction resumes
    # instead of stranding the missing dims. Each l<dim>/ gets its own hep_manifest.json.
    EXPECTED_DIMS = {4, 8, 16, 32}  # dims shipped in Zenodo record 7673769
    already = sorted(int(p.name[1:]) for p in out_dir.glob("l*")
                     if p.is_dir() and p.name[1:].isdigit())
    if archive.exists() and not EXPECTED_DIMS <= set(already):
        print(f"Extracting + organizing {archive.name} by latent dim ...")
        by_dim = _extract_by_dim(archive, out_dir)
    else:
        if already:
            print(f"  already organized: dims {already}")
        by_dim = {d: sorted(p.name for p in (out_dir / f"l{d}").glob("*.h5")) for d in already}

    for dim, files in sorted(by_dim.items()):
        man = _auto_discover(out_dir / f"l{dim}", dim)
        (out_dir / f"l{dim}" / "hep_manifest.json").write_text(json.dumps(man, indent=2))
        print(f"  l{dim}: {len(files)} files -> signals {list(man.get('signals', {}))}")
    (out_dir / "hep_provenance.json").write_text(json.dumps({
        "source_doi": ZENODO_DOI, "archive": ARCHIVE_NAME, "url": args.url,
        "dims": sorted(by_dim), "files_per_dim": {str(d): v for d, v in sorted(by_dim.items())},
        "note": "AE latents HDF5 key 'latent_space' (n,2,l); organized into l<dim>/ subdirs by measured shape",
    }, indent=2))
    print(f"  organized latent dims: {sorted(by_dim)}. "
          f"VERIFY each l*/hep_manifest.json maps roles->files before training.")

    if archive.exists() and not args.keep_archive:
        archive.unlink()
        print(f"  removed {archive.name} (use --keep-archive to retain)")


if __name__ == "__main__":
    main()
