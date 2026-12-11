"""Model, optimisation and validation cells for the standalone coursework notebook."""


def add_training(nb):
    nb.md("""## Baseline and validation metric

Every comparison uses the same split and the same class order. These helpers read
the manifest and compute macro-F1 by giving each of the 43 classes equal weight.
An undefined class F1 counts as zero. Balanced accuracy averages recall over
classes that occur in the evaluation split.""")
    nb.source("experiment", "read_manifest", "_subset", "classification_metrics",
              hidden=True, title="Read the splits and score all classes")
    nb.md("""How much accuracy can we get from class frequency alone? We find the most common
training label, predict it for every validation image, and measure both accuracy
and macro-F1. The gap shows how a single frequent class can affect the two scores.""")
    nb.code("""records, class_names = read_manifest(dataset.manifest_path)
train_rows = _subset(records, 'train', MODE)
val_rows = _subset(records, 'val', MODE)
train_labels = [row['class_id'] for row in train_rows]
val_labels = [row['class_id'] for row in val_rows]
train_counts = np.bincount(train_labels, minlength=len(class_names))
majority_id = int(train_counts.argmax())
baseline_val = classification_metrics(val_labels, np.full(len(val_rows), majority_id), class_names)
print(f'Majority class: {class_names[majority_id]} ({train_counts[majority_id]} training images)')
print(f"Validation: {baseline_val['accuracy']:.2%} accuracy, {baseline_val['macro_f1']:.2%} macro-F1")""")

    nb.md("""## How much of ResNet-18 should we fine-tune?

Each classifier receives the whole RGB image resized to 224 × 224 and normalised with
ImageNet channel statistics. This preserves lesions near the edge but can distort shape.
Only the augmented training variant applies random horizontal flips and colour jitter.
Validation and inference always use the deterministic transform.""")
    nb.source("model", "WEIGHTS_ID", "IMAGE_MEAN", "IMAGE_STD", "image_transform", "read_rgb")
    nb.md("""A dataset item pairs one transformed image with its integer label. The loader
batches those pairs and uses a seeded generator when shuffling training examples.""")
    nb.source("experiment", "ImageDataset", "_loader", hidden=True, title="Load RGB images and labels in batches")
    nb.md("""The ImageNet ResNet-18 head is replaced by a 43-output linear layer. The frozen CNN
trains that head alone. The fine-tuned CNN also updates the last residual stage
(`layer4`). Earlier stages keep their pretrained parameters and BatchNorm statistics
throughout training.""")
    nb.source("model", "PlantClassifier")

    nb.md("""### Four controlled comparisons

The frozen CNN and the fine-tuned CNN isolate the effect of updating stage 4. The
two remaining variants each change one feature of the fine-tuned model. Weighting
uses the inverse square root of each training-class count, normalised to mean one.
Augmentation changes the training transform only. Every CNN starts from the same
ImageNet weights and seed.""")
    nb.source("experiment", "CONFIGURATIONS", "training_class_weights")
    nb.md("""Compare the first two rows to see which layers become trainable. Then compare
each of the last two rows with `finetune` to isolate class weighting and augmentation.
The full run gives every CNN eight epochs, and the demo gives each one epoch.""")
    nb.code("""seed, image_size, batch_size = 42, 224, 32
epochs = 1 if MODE == 'demo' else 8
head_lr, stage4_lr, weight_decay = 1e-3, 1e-4, 1e-4
weights = training_class_weights(train_labels, len(class_names))
display(pd.DataFrame(CONFIGURATIONS).set_index('name').rename(columns={
    'fine_tune': 'Train stage 4', 'class_weighting': 'Weight loss', 'augmentation': 'Augment RGB'
}))""")
    nb.md("""The new head learns at 0.001. When stage 4 is trainable, its pretrained weights
use a smaller rate of 0.0001. Only the weighted variant passes the training-class
weights to the cross-entropy loss.""")
    nb.code("""def optimiser_and_loss(model, config, device):
    groups = [{'params': model.backbone.fc.parameters(), 'lr': head_lr}]
    if config['fine_tune']:
        groups.append({'params': model.backbone.layer4.parameters(), 'lr': stage4_lr})
    optimiser = torch.optim.AdamW(groups, weight_decay=weight_decay)
    class_weights = weights.to(device) if config['class_weighting'] else None
    return optimiser, nn.CrossEntropyLoss(weight=class_weights)""")

    nb.md("""### A training epoch and its validation score

Each fresh fit uses the same seed for model initialisation and data ordering. The
helpers below choose the available device and initialise its random generators.""")
    nb.source("model", "choose_device", "seed_everything", hidden=True, title="Choose the device and seed the run")
    nb.md("""The frozen stem and stages 1–3 yield the same features each time they see the
same image. Computing these features once in float32 saves repeated work across epochs.""")
    nb.source("experiment", "_cache_features", hidden=True, title="Cache features from the frozen stages")
    nb.md("""Validation batches and the three deterministic training variants can use cached
features. The augmented variant loads training images again each epoch so that
flips and colour jitter can vary.""")
    nb.code("""def comparison_loaders(model, config, feature_cache, cache_dir, device):
    image_root = dataset.image_root
    if 'val' not in feature_cache:
        feature_cache['val'] = _cache_features(
            model, val_rows, image_root, cache_dir, 'val', device, image_size, batch_size, 0)
    use_features = not config['augmentation']
    if use_features:
        if 'train' not in feature_cache:
            feature_cache['train'] = _cache_features(
                model, train_rows, image_root, cache_dir, 'train', device, image_size, batch_size, 0)
        training_data = feature_cache['train']
    else:
        training_data = ImageDataset(train_rows, image_root, image_size, augmentation=True)
    seed_everything(seed)
    return (_loader(training_data, batch_size, shuffle=True, seed=seed),
            _loader(feature_cache['val'], batch_size), use_features)""", hidden=True, title="Prepare training and validation batches for each variant")
    nb.md("""Validation collects a score for every class with the model in evaluation mode and
gradients disabled. Waiting for queued device operations makes the epoch timings interpretable.""")
    nb.source("experiment", "_predict", "_device_sync", hidden=True, title="Collect predictions and measure device time")
    nb.md("""During fitting, each training batch contributes one AdamW update. Once the epoch
ends, validation measures the resulting model on held-out images. These two
functions define one pass through each split.""")
    nb.code("""def train_epoch(model, loader, use_features, optimiser, criterion, device):
    model.train()
    total_loss, total_correct, total_examples = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimiser.zero_grad(set_to_none=True)
        logits = model.classify_features(images) if use_features else model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimiser.step()
        total_loss += float(loss.detach().cpu()) * len(labels)
        total_correct += int((logits.argmax(1) == labels).sum().detach().cpu())
        total_examples += len(labels)
    return total_loss / total_examples, total_correct / total_examples


def validate_epoch(model, loader, device):
    truth, logits = _predict(model, loader, device, features=True)
    metrics = classification_metrics(truth, logits.argmax(1), class_names)
    loss = nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(truth))
    return {'val_loss': float(loss), 'val_macro_f1': metrics['macro_f1'],
            'val_accuracy': metrics['accuracy'], 'val_balanced_accuracy': metrics['balanced_accuracy']}""")

    nb.md("""### Choose an epoch for each model

To trace a validation score back to its inputs, we save the device and software
versions, file checksums, and per-image predictions alongside the summary metrics.""")
    nb.source("experiment", "sha256_file", "write_json", "_environment", "_export_predictions",
              hidden=True, title="Record the environment and export per-image predictions")
    nb.md("""A saved checkpoint pairs the model weights with the epoch, class order and validation
score. Reloading it before exporting predictions ensures those predictions come
from the selected epoch, even when training continued afterwards.""")
    nb.code("""def save_best_checkpoint(path, model, config, epoch, score, protocol_hash):
    checkpoint = {'state_dict': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                  'class_names': class_names, 'config': config, 'epoch': epoch, 'seed': seed,
                  'image_size': image_size, 'protocol_sha256': protocol_hash,
                  'manifest_sha256': sha256_file(dataset.manifest_path),
                  'pretrained_weights': WEIGHTS_ID, 'val_macro_f1': score}
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def best_epoch_result(model, config, loader, device, history, elapsed, cache_seconds, protocol_hash):
    name = config['name']
    path = CHECKPOINTS / f'{name}.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    _, logits = _predict(model, loader, device, features=True)
    scores = _export_predictions(RESULTS / name, 'val', val_rows, logits, class_names)
    result = {'name': name, 'config': config, 'mode': MODE, 'protocol_sha256': protocol_hash,
              'checkpoint_sha256': sha256_file(path), 'best_epoch': checkpoint['epoch'],
              'validation': scores, 'training_seconds': elapsed, 'cache_seconds': cache_seconds,
              'history': history, 'trainable_parameters': sum(p.numel() for p in model.parameters()
                                                             if p.requires_grad),
              'total_parameters': sum(p.numel() for p in model.parameters())}
    write_json(RESULTS / name / 'result.json', result)
    return result""", hidden=True, title="Save and reload the best validation checkpoint")
    nb.md("""For one configuration, the loop trains for the full budget and scores validation
after every epoch. A strictly higher macro-F1 replaces the checkpoint, so the
earlier epoch wins a tie. The loop runs when the four-way comparison starts below.""")
    nb.code("""def fit_configuration(config, feature_cache, cache_dir, device, protocol_hash):
    name = config['name']
    (RESULTS / name).mkdir()
    seed_everything(seed)
    model = PlantClassifier(len(class_names), config['fine_tune'], pretrained=True).to(device)
    cache_start = time.perf_counter()
    training, validation, use_features = comparison_loaders(model, config, feature_cache, cache_dir, device)
    cache_seconds = time.perf_counter() - cache_start
    optimiser, criterion = optimiser_and_loss(model, config, device)

    history, best = [], -1.0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_accuracy = train_epoch(model, training, use_features, optimiser, criterion, device)
        scores = validate_epoch(model, validation, device)
        _device_sync(device)
        history.append({'epoch': epoch, 'train_loss': train_loss, 'train_accuracy': train_accuracy,
                        **scores, 'seconds': time.perf_counter() - epoch_start})
        write_json(RESULTS / name / 'history.json', history)
        print(f"{name} · epoch {epoch}/{epochs} · validation macro-F1 {scores['val_macro_f1']:.2%}")
        if scores['val_macro_f1'] > best:
            best = scores['val_macro_f1']
            save_best_checkpoint(CHECKPOINTS / f'{name}.pt', model, config, epoch, best, protocol_hash)
    elapsed = time.perf_counter() - start
    return best_epoch_result(model, config, validation, device, history, elapsed, cache_seconds, protocol_hash)""")

    nb.md("""### Fit the four variants or read their recorded validation histories

A fresh fit records a fingerprint of the training functions and the PyTorch build.
The test stage can then check that the implementation still matches the one used for training.""")
    nb.code("""def implementation_provenance():
    import inspect
    definitions = [image_transform, read_rgb, choose_device, seed_everything, PlantClassifier,
                   ImageDataset, _loader, _subset, read_manifest, training_class_weights,
                   classification_metrics, _cache_features, _predict, _device_sync, _export_predictions,
                   comparison_loaders, optimiser_and_loss, train_epoch, validate_epoch, fit_configuration,
                   save_best_checkpoint, best_epoch_result, fit_comparisons, freeze_selection]
    sources = {}
    for definition in definitions:
        methods = ([v for v in vars(definition).values() if inspect.isfunction(v)]
                   if inspect.isclass(definition) else [definition])
        code = '\\n'.join(inspect.getsource(method) for method in methods)
        sources[definition.__name__] = hashlib.sha256(code.encode()).hexdigest()
    return {'notebook_definitions_sha256': sources,
            'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__)}""", hidden=True, title="Fingerprint the training definitions and PyTorch build")
    nb.md("""The four fits share a manifest, an epoch budget and a feature cache. This function
records that protocol in a fresh run directory before starting the first fit.""")
    nb.code("""def fit_comparisons():
    from tempfile import TemporaryDirectory

    for path in (RESULTS, CHECKPOINTS):
        path.mkdir(parents=True, exist_ok=True)
        if any(path.iterdir()):
            raise ValueError(f'Fresh training needs an empty directory: {path}. Rerun setup to start a new run.')
    device = choose_device(DEVICE)
    protocol = {'pipeline_version': '1', 'manifest_sha256': sha256_file(dataset.manifest_path),
                'implementation': implementation_provenance(), 'mode': MODE, 'seed': seed,
                'epochs': epochs, 'batch_size': batch_size, 'image_size': image_size,
                'pretrained_weights': WEIGHTS_ID, 'head_lr': head_lr, 'stage4_lr': stage4_lr,
                'weight_decay': weight_decay, 'optimizer': 'AdamW', 'configurations': CONFIGURATIONS,
                'checkpoint_selection': 'maximum validation macro-F1; earliest epoch wins ties',
                'configuration_selection': 'maximum validation macro-F1; predefined configuration order wins ties',
                'class_names': class_names, 'train_n': len(train_rows), 'val_n': len(val_rows),
                'cache_features': True, 'transform': 'full-frame resize, ImageNet normalisation; no crops'}
    write_json(RESULTS / 'protocol.json', protocol)
    write_json(RESULTS / 'environment.json', _environment(device))
    write_json(RESULTS / 'training_counts.json', {'counts': train_counts.tolist(), 'weights': weights.tolist(),
               'majority_class_id': majority_id, 'formula': 'inverse sqrt(training count), divided by mean weight'})
    protocol_hash = sha256_file(RESULTS / 'protocol.json')
    completed, feature_cache = {}, {}
    with TemporaryDirectory(prefix='frozen-features-', dir=RESULTS) as cache_dir:
        for config in CONFIGURATIONS:
            completed[config['name']] = fit_configuration(config, feature_cache, cache_dir, device, protocol_hash)
    return completed""", hidden=True, title="Record the training protocol and fit all four variants")
    nb.md("""With the supplied checkpoints, this cell checks which model won on the A800
validation scores. In training mode it runs the four fits first. The model with the
highest validation macro-F1 goes forward to the inference demonstration.""")
    nb.code("""def freeze_selection(results):
    winner = max(results, key=lambda name: results[name]['validation']['macro_f1'])
    return {'selected_model': winner, 'mode': MODE,
            'protocol_sha256': sha256_file(RESULTS / 'protocol.json'),
            'manifest_sha256': sha256_file(dataset.manifest_path), 'models': results,
            'selection_basis': 'validation macro-F1 only; no test predictions used', 'test_evaluated': False}


if USE_SAVED:
    selection = json.loads((RESULTS / 'selection.json').read_text())
    archived_protocol = json.loads((RESULTS / 'protocol.json').read_text())
    settings = dict(seed=seed, epochs=epochs, image_size=image_size, batch_size=batch_size,
                    configurations=CONFIGURATIONS, head_lr=head_lr, stage4_lr=stage4_lr,
                    weight_decay=weight_decay, class_names=class_names)
    if any(archived_protocol[key] != value for key, value in settings.items()):
        raise ValueError('The saved run used different settings. Select fresh training to try these changes.')
    if freeze_selection(selection['models'])['selected_model'] != selection['selected_model']:
        raise ValueError('Saved choice disagrees with the validation scores.')
else:
    comparison_results = fit_comparisons()
    selection = freeze_selection(comparison_results)
    write_json(RESULTS / 'selection.json', selection)""")
    nb.md("""### Which change helped validation macro-F1?

The `Change (pp)` column compares validation macro-F1 with the reference in the
same row. The time and device below the table describe the original training run.""")
    nb.code("""comparisons = selection['models']
references = {'frozen': None, 'finetune': 'frozen', 'weighted': 'finetune', 'augmented': 'finetune'}
validation_rows = []
for config in CONFIGURATIONS:
    name = config['name']
    row = comparisons[name]
    score = row['validation']['macro_f1']
    reference = references[name]
    delta = 100 * (score - comparisons[reference]['validation']['macro_f1']) if reference else None
    validation_rows.append({'Model': name, 'Best epoch': row['best_epoch'],
                            'Validation macro-F1 (%)': 100 * score, 'Reference': reference,
                            'Change (pp)': delta, 'Trainable parameters': row['trainable_parameters'],
                            'Training (s)': row['training_seconds']})
display(pd.DataFrame(validation_rows).set_index('Model').round(2))
choice = selection['selected_model']
hardware = json.loads((RESULTS / 'environment.json').read_text())
print(f"Selected {choice} at epoch {comparisons[choice]['best_epoch']} "
      f"with validation macro-F1 {comparisons[choice]['validation']['macro_f1']:.2%}.")
print(f"Training device: {hardware['gpu']}; "
      f"{sum(r['training_seconds'] for r in comparisons.values()) / 60:.2f} minutes training and validation, "
      f"{sum(r['cache_seconds'] for r in comparisons.values()) / 60:.2f} minutes preparing features.")""")
    nb.md("""The diamonds mark the selected epochs on the validation macro-F1 curves. Read
the loss trend within each run because class weighting changes the objective.
A falling training loss can coincide with a flat validation score.""")
    nb.code("""fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for name, result in comparisons.items():
    history = pd.DataFrame(result['history']).set_index('epoch')
    axes[0].plot(history.index, history['train_loss'], marker='.', label=name)
    line, = axes[1].plot(history.index, 100 * history['val_macro_f1'], marker='.', label=name)
    epoch = result['best_epoch']
    axes[1].scatter(epoch, 100 * history.loc[epoch, 'val_macro_f1'], color=line.get_color(), marker='D')
axes[0].set_ylabel('Training loss')
axes[1].set_ylabel('Validation macro-F1 (%)')
for ax in axes:
    ax.set_xlabel('Epoch')
    ax.set_xticks(range(1, epochs + 1))
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()""")
