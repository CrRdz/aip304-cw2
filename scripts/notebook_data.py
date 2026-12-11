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
    nb.md("""The first table counts excluded photographs in each split. The report's audit
table records the duplicate groups and how many distinct RGB images remain among
the retained test filenames. This cell saves that table as `data_audit.csv`.""")
    nb.code("""records, audit = audit_records(raw, extract_dir)
if not records:
    raise ValueError('The audit removed every photograph.')

split_audit = pd.DataFrame({
    'Before audit': audit['raw_partition_counts'],
    'Retained': audit['retained_partition_counts'],
}).reindex(PARTITIONS)
split_audit['Excluded'] = split_audit['Before audit'] - split_audit['Retained']
display(split_audit.rename_axis('Original split'))
test_hashes = [row['pixel_sha256'] for row in records if row['partition'] == 'test']
audit_summary = pd.Series({
    'Original subset / retained images': f"{len(raw):,} / {len(records):,}",
    'Unreadable / excluded images': f"{audit['unreadable_count']} / {audit['excluded_count']}",
    'Cross-partition exact-duplicate groups': audit['cross_partition_duplicate_group_count'],
    'Conflicting-label duplicate groups': audit['conflicting_label_group_count'],
    'Test filenames / unique decoded RGB hashes': f"{len(test_hashes)} / {len(set(test_hashes))}",
}, name='Observed result').rename_axis('Audit item').to_frame()
audit_summary.to_csv(FIGURES / 'data_audit.csv')
display(audit_summary)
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

    nb.md("""## Class frequencies and training images

Each bar shows how many photographs of one disease class remain in each
official split. The training segment shows how unevenly the classes contribute
to fitting the model. Macro-F1 gives each class equal weight at evaluation.""")
    nb.code(nb.get_source("presentation", "plot_class_frequencies") + "\n\n" + """split_columns = list(PARTITIONS)
class_counts = counts.sort_values('class_id')[['class_id', 'class_name', *split_columns]]
class_counts.to_csv(FIGURES / 'class_frequencies.csv', index=False, lineterminator=csv.excel.lineterminator)
fig = plot_class_frequencies(class_counts['class_name'].tolist(), class_counts[split_columns].to_numpy())
save_figure(fig, 'class_frequencies.png')
plt.show()""")
    nb.md("""Grouping these same counts by host summarises host imbalance across official splits.
The label beside each host gives its class count and total retained photographs.""")
    nb.code(nb.get_source("presentation", "plot_host_frequencies") + "\n\n" + """host_counts = counts.groupby('host', sort=True)[split_columns].sum()
host_counts.to_csv(FIGURES / 'host_frequencies.csv', lineterminator=csv.excel.lineterminator)
cls_per_host = counts.groupby('host')['class_name'].nunique().to_dict()
fig = plot_host_frequencies(host_counts.index.tolist(), host_counts.to_numpy(), class_per_host=cls_per_host)
save_figure(fig, 'host_frequencies.png')
plt.show()""")
    nb.md("""Combining deterministic uncropped training examples (one per host in manifest order)
with the host breakdown and 43-class long-tail training profile regenerates **Figure 1**
of the report (`dataset_overview.png`).""")
    nb.code(nb.get_source("presentation", "plot_dataset_overview") + "\n\n" + """fig = plot_dataset_overview(
    manifest.to_dict('records'),
    class_counts['class_name'].tolist(),
    class_counts[split_columns].to_numpy(),
    dataset.image_root,
)
save_figure(fig, 'dataset_overview.png')
plt.show()""")
