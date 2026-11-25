"""PlantSeg v7 acquisition, immutable manifests, and exact-duplicate auditing.

Labels and partitions come exclusively from the official Metadata.csv. Filenames,
host metadata and masks are never model inputs in the closed-set experiment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import stat
import struct
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from PIL import Image, ImageOps

PLANTSEG_RECORD = "17719108"
PLANTSEG_URL = "https://zenodo.org/records/17719108/files/plantseg.zip?download=1"
PLANTSEG_MD5 = "9358a66dff88cdd15c4fe009763c40a3"
PLANTSEG_SIZE = 1_057_281_724
COURSEWORK_HOSTS = (
    "apple", "banana", "citrus", "corn", "potato", "soybean", "tomato",
    "wheat", "zucchini",
)
PARTITIONS = ("train", "val", "test")
SPLIT_NAMES = {"training": "train", "train": "train", "validation": "val",
               "val": "val", "test": "test", "testing": "test"}
DUPLICATE_POLICY = (
    "Group equal decoded RGB pixels or equal file bytes. Exclude every member of "
    "a group with conflicting class labels. Otherwise retain the original "
    "highest-priority partition (test > val > train), excluding copies in lower "
    "partitions. Keep same-label copies within that one partition. Never move images."
)
MANIFEST_FIELDS = (
    "image_id", "path", "mask_path", "partition", "class_id", "class_name",
    "host", "disease", "source_host", "source_disease", "source_class_id",
    "source_url", "source_license", "width", "height", "byte_sha256", "pixel_sha256",
)


@dataclass(frozen=True)
class DatasetManifest:
    records: list[dict[str, Any]]
    classes: list[dict[str, Any]]
    audit: dict[str, Any]
    manifest_path: Path
    image_root: Path


def file_hash(path: str | Path, algorithm: str = "sha256") -> str:
    """Hash a file incrementally, including the large source archive."""
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_archive(path: str | Path, expected_md5: str = PLANTSEG_MD5) -> str:
    actual = file_hash(path, "md5")
    if actual != expected_md5:
        raise ValueError(f"PlantSeg archive checksum mismatch: expected {expected_md5}, got {actual}")
    return actual


def download_plantseg(destination: str | Path) -> Path:
    """Download the pinned v7 record; accept the result only after MD5 verification.

    Partial files can resume with HTTP Range; an ignored Range restarts the file.
    An already complete destination is checked before being reused.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        verify_archive(destination)
        return destination
    partial = destination.with_name(destination.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > PLANTSEG_SIZE:
        raise ValueError(f"Oversized partial archive: {partial}; remove it explicitly before retrying")
    if offset < PLANTSEG_SIZE:
        headers = {"User-Agent": "aip304-cw2/1.0 (PlantSeg coursework)"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with urllib.request.urlopen(urllib.request.Request(PLANTSEG_URL, headers=headers), timeout=120) as response:
            resume = offset > 0 and response.status == 206
            if resume and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError("Download server returned an unexpected Content-Range")
            with partial.open("ab" if resume else "wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
    if partial.stat().st_size != PLANTSEG_SIZE:
        raise ValueError(f"Incomplete archive: {partial.stat().st_size} bytes, expected {PLANTSEG_SIZE}")
    verify_archive(partial)
    partial.replace(destination)
    return destination


def safe_extract_zip(archive: str | Path, destination: str | Path,
                     max_uncompressed_bytes: int = 8 * 1024**3) -> Path:
    """Preflight every ZIP member before writing; reject traversal and symlinks."""
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as source:
        entries = source.infolist()
        if len(entries) > 100_000 or sum(info.file_size for info in entries) > max_uncompressed_bytes:
            raise ValueError("Archive exceeds the extraction size or file-count limit")
        seen: set[str] = set()
        for info in entries:
            name = info.filename
            parts = PurePosixPath(name).parts
            mode = info.external_attr >> 16
            if (not parts or name.startswith(("/", "\\")) or "\\" in name or ".." in parts
                    or ":" in parts[0] or "\x00" in name
                    or stat.S_ISLNK(mode)
                    or stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
                raise ValueError(f"Unsafe ZIP member: {name!r}")
            normalized = PurePosixPath(name).as_posix().rstrip("/")
            if normalized in seen:
                raise ValueError(f"Duplicate ZIP member: {name!r}")
            seen.add(normalized)
            target = (destination / normalized).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"ZIP member escapes extraction directory: {name!r}")
        destination.mkdir(parents=True, exist_ok=True)
        for info in entries:
            target = destination / info.filename
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Reading each stream verifies ZIP CRCs before the completed archive is marked.
            with source.open(info) as source_file, target.open("wb") as output:
                shutil.copyfileobj(source_file, output, length=1024 * 1024)
    return destination


def read_metadata(metadata_path: str | Path, image_root: str | Path,
                  hosts: Iterable[str] = COURSEWORK_HOSTS) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Read the exact v7 columns; derive class IDs before any quality exclusions."""
    metadata_path, image_root = Path(metadata_path), Path(image_root).resolve()
    host_set = {str(host).strip().casefold() for host in hosts}
    with metadata_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Name", "Index", "Plant", "Disease", "Split", "Label file", "URL", "License"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected PlantSeg metadata columns: {reader.fieldnames}")
        metadata = list(reader)
    records = []
    identifiers = set()
    for row in metadata:
        host = row["Plant"].strip().casefold()
        if host not in host_set:
            continue
        name, mask = row["Name"].strip(), row["Label file"].strip()
        if any(PurePosixPath(value).name != value or "\\" in value or value in ("", ".", "..")
               for value in (name, mask)):
            raise ValueError(f"Unsafe image or mask identifier in metadata: {name!r}, {mask!r}")
        if name in identifiers:
            raise ValueError(f"Duplicate image identifier in metadata: {name}")
        identifiers.add(name)
        split = SPLIT_NAMES.get(row["Split"].strip().casefold())
        if split is None:
            raise ValueError(f"Unknown official partition for {name}: {row['Split']!r}")
        source_disease = row["Disease"].strip()
        disease = source_disease[len(host) + 1:] if source_disease.casefold().startswith(host + " ") else source_disease
        dataset_dir = metadata_path.parent.resolve()
        image_path = dataset_dir / "images" / split / name
        mask_path = dataset_dir / "annotations" / split / mask
        records.append({"image_id": name, "path": image_path.relative_to(image_root).as_posix(),
                        "mask_path": mask_path.relative_to(image_root).as_posix(), "partition": split,
                        "class_name": source_disease, "host": host, "disease": disease,
                        "source_host": row["Plant"], "source_disease": source_disease,
                        "source_class_id": int(row["Index"]), "source_url": row["URL"],
                        "source_license": row["License"]})
    observed_hosts = {row["host"] for row in records}
    if observed_hosts != host_set:
        raise ValueError(f"Missing requested hosts: {sorted(host_set - observed_hosts)}")
    pairs = sorted({(row["host"], row["disease"]) for row in records}, key=lambda pair: (pair[0], pair[1].casefold(), pair[1]))
    class_ids = {pair: index for index, pair in enumerate(pairs)}
    classes = []
    for pair, class_id in class_ids.items():
        members = [row for row in records if (row["host"], row["disease"]) == pair]
        source_ids = {row["source_class_id"] for row in members}
        if len(source_ids) != 1:
            raise ValueError(f"Inconsistent source class indices for {pair}: {source_ids}")
        classes.append({"class_id": class_id, "class_name": members[0]["class_name"],
                        "host": pair[0], "disease": pair[1], "source_class_id": next(iter(source_ids))})
    for row in records:
        row["class_id"] = class_ids[(row["host"], row["disease"])]
    return sorted(records, key=lambda row: row["image_id"]), classes, len(metadata)


def _image_fingerprint(row: dict[str, Any], root: Path) -> dict[str, Any]:
    result = dict(row)
    path = root / row["path"]
    try:
        result["byte_sha256"] = file_hash(path)
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.load()
            result["width"], result["height"] = image.size
            digest = hashlib.sha256(struct.pack(">II", *image.size))
            digest.update(image.tobytes())
            result["pixel_sha256"] = digest.hexdigest()
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def audit_records(records: list[dict[str, Any]], image_root: str | Path,
                  workers: int = 4) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit readable RGB pixels and remove only prespecified duplicate groups."""
    root = Path(image_root)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        inspected = list(pool.map(lambda row: _image_fingerprint(row, root), records))
    unreadable = [row for row in inspected if "error" in row]
    readable = [row for row in inspected if "error" not in row]
    parent = list(range(len(readable)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    hash_groups: dict[str, list[list[str]]] = {}
    for field in ("byte_sha256", "pixel_sha256"):
        indices: dict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(readable):
            indices[row[field]].append(index)
        hash_groups[field] = [[readable[index]["image_id"] for index in group]
                              for group in indices.values() if len(group) > 1]
        for group in indices.values():
            for index in group[1:]:
                parent[find(index)] = find(group[0])
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(readable):
        groups[find(index)].append(row)
    excluded = [{"image_id": row["image_id"], "partition": row["partition"],
                 "class_id": row["class_id"], "reason": "unreadable", "detail": row["error"]}
                for row in unreadable]
    retained, duplicates = [], []
    priority = {"train": 0, "val": 1, "test": 2}
    for group in groups.values():
        partitions = sorted({row["partition"] for row in group}, key=priority.get)
        conflict = len({row["class_id"] for row in group}) > 1
        kept_partition = max(partitions, key=priority.get)
        if len(group) > 1:
            duplicates.append({"image_ids": [row["image_id"] for row in group],
                               "partitions": partitions, "conflicting_labels": conflict,
                               "retained_partition": None if conflict else kept_partition})
        for row in group:
            if conflict or row["partition"] != kept_partition:
                excluded.append({"image_id": row["image_id"], "partition": row["partition"],
                                 "class_id": row["class_id"], "reason": "conflicting_duplicate_labels" if conflict else "cross_partition_duplicate"})
            else:
                retained.append(row)
    audit = {
        "duplicate_policy": DUPLICATE_POLICY,
        "hash_definition": "SHA256 of file bytes; SHA256 of big-endian uint32 width/height followed by EXIF-transposed RGB uint8 pixels",
        "raw_subset_count": len(records), "readable_count": len(readable),
        "retained_count": len(retained), "excluded_count": len(excluded),
        "unreadable_count": len(unreadable),
        "raw_partition_counts": dict(Counter(row["partition"] for row in records)),
        "retained_partition_counts": dict(Counter(row["partition"] for row in retained)),
        "exclusion_reason_counts": dict(Counter(row["reason"] for row in excluded)),
        "byte_duplicate_groups": hash_groups["byte_sha256"],
        "pixel_duplicate_groups": hash_groups["pixel_sha256"],
        "duplicate_groups": duplicates,
        "cross_partition_duplicate_group_count": sum(len(group["partitions"]) > 1 for group in duplicates),
        "conflicting_label_group_count": sum(group["conflicting_labels"] for group in duplicates),
        "exclusions": sorted(excluded, key=lambda row: row["image_id"]),
        "near_duplicate_limitation": "Perceptual, cropped, resized and recompressed near-duplicates are not resolved by exact byte/pixel hashing; residual leakage is possible.",
        "missing_mask_count": sum(not (root / row["mask_path"]).is_file() for row in records if "mask_path" in row),
    }
    return sorted(retained, key=lambda row: row["image_id"]), audit


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _csv_bytes(rows: list[dict[str, Any]], fields: Iterable[str]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _freeze_outputs(output_dir: Path, files: dict[str, bytes]) -> None:
    # Preflight the whole bundle: never silently replace a frozen experiment input.
    for name, content in files.items():
        path = output_dir / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Refusing to overwrite changed frozen data artifact: {path}. Use a new output directory.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = output_dir / name
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(path)


def prepare_dataset(archive_path: str | Path, output_dir: str | Path,
                    extract_dir: str | Path | None = None, *,
                    expected_md5: str = PLANTSEG_MD5,
                    hosts: Iterable[str] = COURSEWORK_HOSTS, workers: int = 4) -> DatasetManifest:
    """Verify/extract v7, audit the nine hosts, and freeze identical shared inputs.

    The checksum override exists for synthetic tests, not to accept another release.
    CSV paths are relative to ``extract_dir``. Outputs are deterministic and a
    differing existing manifest is refused instead of silently replacing it.
    """
    archive_path, output_dir = Path(archive_path), Path(output_dir)
    extract_dir = Path(extract_dir) if extract_dir is not None else output_dir.parent / "extracted"
    archive_md5 = verify_archive(archive_path, expected_md5)
    marker = extract_dir / ".plantseg-archive.md5"
    if not marker.exists() or marker.read_text().strip() != archive_md5:
        safe_extract_zip(archive_path, extract_dir)
        marker.write_text(archive_md5 + "\n")
    metadata_path = extract_dir / "plantseg" / "Metadata.csv"
    hosts = tuple(sorted({host.casefold().strip() for host in hosts}))
    raw, classes, total_count = read_metadata(metadata_path, extract_dir, hosts)
    records, audit = audit_records(raw, extract_dir, workers)
    if not records:
        raise ValueError("No readable, non-conflicting images remain in the requested subset")
    class_counts = []
    for class_info in classes:
        counts = {"class_id": class_info["class_id"], "class_name": class_info["class_name"],
                  "host": class_info["host"], "disease": class_info["disease"]}
        for split in PARTITIONS:
            counts[f"raw_{split}"] = sum(row["class_id"] == class_info["class_id"] and row["partition"] == split for row in raw)
            counts[split] = sum(row["class_id"] == class_info["class_id"] and row["partition"] == split for row in records)
        class_counts.append(counts)
    audit.update({"full_dataset_metadata_count": total_count, "class_count": len(classes),
                  "hosts": list(hosts), "class_counts": class_counts,
                  "classes_without_training_support": [row["class_name"] for row in class_counts if row["train"] == 0]})
    source = {"dataset": "PlantSeg", "version": "v7", "record": PLANTSEG_RECORD,
              "doi": "10.5281/zenodo.17719108", "url": PLANTSEG_URL,
              "archive_md5": archive_md5, "metadata_sha256": file_hash(metadata_path),
              "license": "CC-BY-NC-4.0", "label_normalisation": "Host lowercased; disease removes one host-plus-space prefix. Original labels retained in source_disease; source indices retained."}
    manifest = {"schema_version": 1, "source": source, "hosts": list(hosts),
                "duplicate_policy": DUPLICATE_POLICY, "classes": classes, "records": records}
    manifest_json = _json_bytes(manifest)
    manifest_csv = _csv_bytes(records, MANIFEST_FIELDS)
    files = {"manifest.json": manifest_json, "manifest.csv": manifest_csv,
             "class_map.json": _json_bytes(classes), "data_audit.json": _json_bytes(audit),
             "class_counts.csv": _csv_bytes(class_counts, class_counts[0].keys())}
    files["manifest.sha256"] = ("".join(f"{hashlib.sha256(content).hexdigest()}  {name}\n" for name, content in sorted(files.items()))).encode()
    _freeze_outputs(output_dir, files)
    return DatasetManifest(records, classes, audit, output_dir / "manifest.csv", extract_dir)


def load_manifest(path: str | Path, image_root: str | Path | None = None) -> DatasetManifest:
    """Load the frozen bundle and verify every recorded SHA256 before use."""
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    for line in (folder / "manifest.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if Path(name).name != name or file_hash(folder / name) != expected:
            raise ValueError(f"Frozen manifest integrity check failed: {name}")
    document = json.loads((folder / "manifest.json").read_text())
    audit = json.loads((folder / "data_audit.json").read_text())
    root = Path(image_root) if image_root is not None else folder.parent / "extracted"
    return DatasetManifest(document["records"], document["classes"], audit, folder / "manifest.csv", root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/plantseg.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--extract-dir", type=Path, default=Path("data/extracted"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.download:
        download_plantseg(args.archive)
    manifest = prepare_dataset(args.archive, args.output, args.extract_dir, workers=args.workers)
    print(json.dumps({key: manifest.audit[key] for key in ("class_count", "raw_subset_count", "retained_count", "unreadable_count", "excluded_count", "retained_partition_counts")}, indent=2))


if __name__ == "__main__":
    main()
