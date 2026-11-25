"""Meaningful synthetic checks for label/split integrity and duplicate leakage."""

import csv
import hashlib
import io
import json
import stat
import zipfile
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

from aip304.data import (
    audit_records, load_manifest, prepare_dataset, read_metadata, safe_extract_zip,
    verify_archive,
)


def _save(root, name, colour, text=None):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (11, 13), colour)
    info = PngImagePlugin.PngInfo()
    if text:
        info.add_text("note", text)
    image.save(path, pnginfo=info)
    return path


def _row(name, split="train", class_id=0):
    return {"image_id": name, "path": name, "partition": split, "class_id": class_id}


def _dataset(root):
    plantseg = root / "plantseg"
    plantseg.mkdir(parents=True)
    data = [("a.png", "Training", "apple scab", 3, "red"),
            ("b.png", "Validation", "apple black rot", 0, "green"),
            ("c.png", "Test", "apple scab", 3, "blue")]
    with (plantseg / "Metadata.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Name", "Index", "Plant", "Disease", "Split", "Label file", "URL", "License"])
        writer.writeheader()
        for name, split, disease, index, colour in data:
            partition = {"Training": "train", "Validation": "val", "Test": "test"}[split]
            _save(plantseg / "images" / partition, name, colour)
            writer.writerow({"Name": name, "Index": index, "Plant": "Apple", "Disease": disease,
                             "Split": split, "Label file": name, "URL": "https://example.org/source",
                             "License": "CC-BY-NC"})
    return plantseg


def test_pixel_duplicates_different_bytes_keep_original_highest_partition(tmp_path):
    _save(tmp_path, "train.png", "red", "one")
    _save(tmp_path, "validation.png", "red", "two")
    _save(tmp_path, "test.png", "red", "three")
    _save(tmp_path, "test_copy.png", "red", "four")
    records = [_row("train.png"), _row("validation.png", "val"),
               _row("test.png", "test"), _row("test_copy.png", "test")]
    kept, audit = audit_records(records, tmp_path)
    assert {row["image_id"] for row in kept} == {"test.png", "test_copy.png"}
    assert all(row["partition"] == "test" for row in kept)
    assert len(audit["byte_duplicate_groups"]) == 0
    assert len(audit["pixel_duplicate_groups"]) == 1
    assert audit["cross_partition_duplicate_group_count"] == 1
    assert audit["exclusion_reason_counts"] == {"cross_partition_duplicate": 2}


def test_conflicting_duplicate_labels_and_unreadable_are_excluded(tmp_path):
    _save(tmp_path, "a.png", "red")
    _save(tmp_path, "b.png", "red")
    _save(tmp_path, "unique.png", "blue")
    (tmp_path / "broken.jpg").write_bytes(b"not a photograph")
    records = [_row("a.png", class_id=0), _row("b.png", "test", 1),
               _row("unique.png"), _row("broken.jpg"), _row("missing.png")]
    kept, audit = audit_records(records, tmp_path)
    assert [row["image_id"] for row in kept] == ["unique.png"]
    assert audit["conflicting_label_group_count"] == 1
    assert audit["unreadable_count"] == 2
    assert audit["excluded_count"] == 4


def test_metadata_preserves_official_splits_and_stable_sorted_labels(tmp_path):
    plantseg = _dataset(tmp_path)
    rows, classes, total = read_metadata(plantseg / "Metadata.csv", tmp_path, ["apple"])
    assert total == 3
    assert [item["disease"] for item in classes] == ["black rot", "scab"]
    assert [item["source_class_id"] for item in classes] == [0, 3]
    assert [(row["image_id"], row["partition"], row["class_id"]) for row in rows] == [
        ("a.png", "train", 1), ("b.png", "val", 0), ("c.png", "test", 1)]
    assert rows[0]["path"] == "plantseg/images/train/a.png"
    assert rows[0]["source_disease"] == "apple scab"


@pytest.mark.parametrize("name", ["../outside.txt", "/absolute.txt", "plantseg/../../outside.txt", "C:/windows.txt", "plantseg\\escape.txt"])
def test_zip_traversal_rejected_before_any_extraction(tmp_path, name):
    archive = tmp_path / "malicious.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("innocent.txt", "hello")
        output.writestr(name, "escape")
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        safe_extract_zip(archive, tmp_path / "output")
    assert not (tmp_path / "output" / "innocent.txt").exists()


def test_zip_symlink_rejected(tmp_path):
    archive = tmp_path / "malicious.zip"
    member = zipfile.ZipInfo("plantseg/link")
    member.create_system = 3
    member.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr(member, "../../target")
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        safe_extract_zip(archive, tmp_path / "output")


def test_preexisting_symlink_escape_rejected(tmp_path):
    output_dir, outside = tmp_path / "output", tmp_path / "outside"
    output_dir.mkdir()
    outside.mkdir()
    (output_dir / "plantseg").symlink_to(outside, target_is_directory=True)
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("plantseg/file.txt", "escape")
    with pytest.raises(ValueError, match="escapes"):
        safe_extract_zip(archive, output_dir)


def test_checksum_and_frozen_bundle_integrity(tmp_path):
    source = tmp_path / "source"
    _dataset(source)
    archive = tmp_path / "synthetic.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
        for path in source.rglob("*"):
            if path.is_file():
                output.write(path, path.relative_to(source))
    md5 = hashlib.md5(archive.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_archive(archive)
    result = prepare_dataset(archive, tmp_path / "processed", tmp_path / "extracted", expected_md5=md5, hosts=["apple"])
    assert len(result.records) == 3
    loaded = load_manifest(result.manifest_path)
    assert loaded.records == result.records
    # Repeating preparation of identical inputs is allowed and produces byte-identical artifacts.
    before = result.manifest_path.read_bytes()
    prepare_dataset(archive, tmp_path / "processed", tmp_path / "extracted", expected_md5=md5, hosts=["apple"])
    assert result.manifest_path.read_bytes() == before
    result.manifest_path.write_text("modified\n")
    with pytest.raises(ValueError, match="integrity check failed"):
        load_manifest(result.manifest_path)
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        prepare_dataset(archive, tmp_path / "processed", tmp_path / "extracted", expected_md5=md5, hosts=["apple"])
