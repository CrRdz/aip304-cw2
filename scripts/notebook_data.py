"""Compose the data acquisition, split audit and exploration notebook cells."""


def add_data(nb):
    nb.md("""## Data and official partitions

PlantSeg v7 assigns each photograph a host–disease label and an official split in
`Metadata.csv`. We use the nine coursework hosts and keep their original assignments.
The model receives the RGB photograph. Labels supervise training, while filenames,
masks, source URLs and host metadata stay in the manifest.

The archive is approximately 1.1 GB. Its published MD5 is checked on download and
when reusing a local copy. [PlantSeg v7 on Zenodo](https://zenodo.org/records/17719108)""")
    nb.source("data", "PLANTSEG_RECORD", "PLANTSEG_URL", "PLANTSEG_MD5", "PLANTSEG_SIZE")
    nb.md("""A download can resume after an interruption. The helper checks the archive's
checksum and inspects its entries before extracting any files.""")
    nb.source("data", "file_hash", "verify_archive", "download_plantseg", "safe_extract_zip",
              hidden=True, title="Download, verify and unpack the public archive")
    nb.md("""On the first run, this cell prepares the local images and metadata. Later
runs verify the cached archive and reuse the extracted files if the release matches.""")
    nb.code("""archive_path = download_plantseg(Path('data/raw/plantseg.zip'))
archive_md5 = PLANTSEG_MD5  # download_plantseg has verified the archive contents.
extract_dir = Path('data/extracted')
marker = extract_dir / '.plantseg-archive.md5'
if not marker.is_file() or marker.read_text().strip() != archive_md5:
    safe_extract_zip(archive_path, extract_dir)
    marker.write_text(archive_md5 + '\\n')
print(f'Verified PlantSeg v7 archive · MD5 {archive_md5}')""")
    nb.md("""These are the nine hosts included in the experiment. We standardise the
spelling of the three split names so that each photograph keeps its official assignment.""")
    nb.source("data", "COURSEWORK_HOSTS", "PARTITIONS", "SPLIT_NAMES")
    nb.md("""The metadata reader assigns a class ID to each host–disease pair before
the audit, so removing duplicate images cannot change the meaning of a class ID.""")
    nb.source("data", "read_metadata", hidden=True, title="Read labels and original splits from Metadata.csv")
    nb.md("""The totals below give the starting size of the nine-host subset and each
official partition. We will compare them with the counts after duplicate removal.""")
    nb.code("""metadata_path = extract_dir / 'plantseg' / 'Metadata.csv'
hosts = tuple(sorted(COURSEWORK_HOSTS))
raw, classes, total_count = read_metadata(metadata_path, extract_dir, hosts)
print(f'{len(raw):,} photographs from {len(hosts)} hosts in {len(classes)} host–disease classes.')
print('Original partitions:', dict(Counter(row['partition'] for row in raw)))""")

    nb.md("""### Exact duplicates and the shared manifest

Two files can encode the same photograph with different metadata. We check both
the file bytes and the decoded RGB pixels. Conflicting labels exclude every member
of the duplicate group. For a group with one label, we retain the copies in the
highest-priority original split (test, then validation, then train). This keeps
test photographs in place and prevents identical images from crossing splits.
Copies within that split remain. Crops and other near-duplicates can escape
these exact-match checks.""")
    nb.source("data", "DUPLICATE_POLICY", "_image_fingerprint", "audit_records",
              hidden=True, title="Identify identical photographs and resolve conflicting labels")
    nb.md("""The table shows how many photographs each split lost. The counts below
it distinguish groups of identical images from the individual photographs excluded.""")
    nb.code("""records, audit = audit_records(raw, extract_dir)
if not records:
    raise ValueError('The audit removed every photograph.')

split_audit = pd.DataFrame({
    'Before audit': audit['raw_partition_counts'],
    'Retained': audit['retained_partition_counts'],
}).reindex(PARTITIONS)
split_audit['Excluded'] = split_audit['Before audit'] - split_audit['Retained']
display(split_audit.rename_axis('Original split'))
print(f"Unreadable: {audit['unreadable_count']} · Groups spanning splits: "
      f"{audit['cross_partition_duplicate_group_count']} · Conflicting-label groups: "
      f"{audit['conflicting_label_group_count']}")
print('Excluded photographs by reason:', audit['exclusion_reason_counts'])""")
    nb.md("""The manifest records each retained image, its class and its split in a
fixed column order. The writer checks for differences before reusing an existing file.""")
    nb.source("data", "DatasetManifest", "MANIFEST_FIELDS", "_json_bytes", "_csv_bytes",
              "_freeze_outputs", hidden=True, title="Write the reproducible manifest files")

    # Use the CLI's exact serialization so the same manifest identifies both runs.
    prepare_source = nb.get_source("data", "prepare_dataset")
    freeze_body = prepare_source[prepare_source.index("    class_counts = []"):]
    nb.md("""Alongside the image list, we save the class counts before and after the
audit and the checksum of the original metadata.""")
    nb.code("def freeze_manifest(raw, records, classes, audit, total_count, hosts,\n"
            "                    metadata_path, archive_md5, output_dir, extract_dir):\n"
            + freeze_body, hidden=True, title="Record the audited splits and class counts")
    nb.md("""All models use the manifest identified by the checksum below. Expand the
table to see how much training, validation and test support remains for each class.""")
    nb.code("""dataset = freeze_manifest(raw, records, classes, audit, total_count, hosts,
                          metadata_path, archive_md5, Path('data/manifests'), extract_dir)
manifest = pd.read_csv(dataset.manifest_path)
counts = pd.read_csv(dataset.manifest_path.parent / 'class_counts.csv')
if audit['classes_without_training_support']:
    raise ValueError(f"Closed-set classes missing from training: {audit['classes_without_training_support']}")
print(f"All models share {len(manifest):,} retained photographs · manifest SHA-256 {file_hash(dataset.manifest_path)}")

from IPython.display import HTML
display(HTML('<details><summary>Counts by class and original split, before and after the audit</summary>'
             + counts.set_index('class_name')[['raw_train', 'train', 'raw_val', 'val', 'raw_test', 'test']].to_html()
             + '</details>'))""")

    nb.md("""## Training images and class imbalance

How much evidence does each class contribute to training? The chart shows the
five least and five most frequent classes in the retained training split. With
unequal support, aggregate accuracy gives common classes greater influence.
Our main score, macro-F1, gives every class the same weight.""")
    nb.code("""training_counts = counts.set_index('class_name')['train'].sort_values(kind='stable')
extremes = pd.concat([training_counts.head(5), training_counts.tail(5)])
fig, ax = plt.subplots(figsize=(8, 3.8), layout='constrained')
bars = ax.barh(extremes.index, extremes.values, color='#396984')
ax.bar_label(bars, padding=3)
ax.set_xlim(0, extremes.max() * 1.15)
ax.set_xlabel('Retained training photographs')
ax.set_title(f'Class frequency extremes across {len(training_counts)} classes')
plt.show()""")
    nb.md("""The gallery takes the first training photograph for each host in the frozen
manifest's order. It shows the range of backgrounds, framing and symptom sizes
that a single RGB classifier must handle.""")
    nb.code("""train_images = manifest.loc[manifest['partition'].eq('train')]
examples = train_images.groupby('host', sort=False).head(1).sort_values('host')
fig, axes = plt.subplots(3, 3, figsize=(9, 7), layout='constrained')
for ax, row in zip(axes.flat, examples.itertuples()):
    with Image.open(dataset.image_root / row.path) as image:
        ax.imshow(ImageOps.exif_transpose(image).convert('RGB'))
    ax.set_title(row.class_name, fontsize=9)
    ax.axis('off')
fig.suptitle('Training examples · one photograph per host')
plt.show()""")
