# Road Damage Classifier

Classifies a road image as **Normal**, **Crack** or **Pothole**. For cracks and potholes it also rates severity as **Low** or **High**. One EfficientNet-B0 backbone feeds two output heads. A local Windows app wraps the final model.

Deep Learning course project, Forman Christian College University, Lahore.
Authors: Syed Ali Shahrez Rizvi, Zaema Faisal.

## Results

Test set of the cleaned split (898 images; 599 of them have severity labels). Final model: ensemble of four training runs, High threshold 0.40. Intervals are 95% group-bootstrap.

| Measure | Result |
|---|---|
| Damage type, macro-F1 | 0.996 (0.991 to 0.999) |
| Severity, macro-F1 | 0.726 (0.670 to 0.782) |
| Severity, High recall | 0.608 (0.480 to 0.745) |
| Severity, High precision | 0.437 |

Read these with the limits in mind:

- Damage type is reliable on this dataset: 4 errors in 898 images.
- Severity is a prototype. It finds about 6 in 10 High images, and about 6 in 10 of its High flags are false alarms. An always-Low predictor scores higher accuracy (0.915 vs 0.900), so judge severity by macro-F1 and High recall.
- The test set has only 8 High cracks, so crack severity cannot be evaluated on its own.
- Severity labels come from one annotator. No inter-annotator agreement was computed.
- Results are on the new split. They are not comparable with the original split or with the source paper.

## Model

- **Backbone:** EfficientNet-B0, ImageNet weights, 224 x 224 input.
- **Heads:** damage type (3 classes) trained on all images. Severity (2 classes) trained only on labeled crack and pothole images. The severity loss is masked for Normal images and class-weighted for the rare High class.
- **Loss:** `L_type + 1.25 x L_severity`.
- **Training:** AdamW, learning rate 3e-4, one-cycle schedule, batch size 64, 15 epochs, seeds 42, 1, 2 and 3. About 5 minutes per run on a Colab GPU.
- **Final model:** the four runs averaged, each at its best validation epoch. The High threshold (0.40) was chosen on validation data. Severity is shown only when the predicted type is Crack or Pothole.
- **Tried and not adopted:** softer class weights, a higher severity loss weight, 256 px input and flip averaging. None beat the baseline on validation.

## Data

The source is Chu et al. (2023), [doi.org/10.32604/cmc.2023.035287](https://doi.org/10.32604/cmc.2023.035287). The original dataset has 6,000 images (256 x 256 JPEG, 2,000 per class), and its Training, Validation and Testing split shares identical and near-identical images across splits.

We removed 7 images and rebuilt the split at group level. Images were grouped by exact match (MD5), perceptual hash (Hamming distance 6 or less) and DINOv2-base embedding similarity (cosine 0.9759 or higher), and each group went to one split. Cross-split pairs at Hamming distance 8 or less were reviewed by hand.

| Split | Images | Crack | Normal | Pothole |
|---|---|---|---|---|
| Train | 4,196 | 1,400 | 1,398 | 1,398 |
| Validation | 899 | 300 | 300 | 299 |
| Test | 898 | 300 | 299 | 299 |

2,916 images changed split. The new split is cleaner than the original. It is not guaranteed leakage-free: near-duplicates just outside the thresholds may remain, and similar-looking images from the same road can still sit in different splits.

**Severity labels.** All 3,996 crack and pothole images carry a Low or High label, 485 of them High. The High class is small: 378 training images, 45 of them cracks.

**Download.**
- Cleaned split (use this one): [Google Drive](https://drive.google.com/drive/folders/1qGQW4hsbbcA2QpF70j-QTd_TP0Sv7AH4?usp=sharing)
- Original dataset: [Google Drive](https://drive.google.com/drive/folders/1Nmf_e7zlw1wALNXUHu5lxLw0v7gCtY3L)

`Dataset.zip` in this repository holds the images used for training.

## Repository layout

| Path | Contents |
|---|---|
| `Dataset.zip` | Images in `Training/`, `Validation/` and `Testing/` folders, matching the cleaned split |
| `data/splits/assignment_v3_paths.csv` | Class, group and split for every image |
| `data/severity_labelled_batches/` | Severity labels (`road_damage_v3_batch_*.csv`) |
| `notebooks/train_two_head.ipynb` | Training, evaluation, ensemble and bundle export (Colab) |
| `app/` | Desktop app: `app.py`, `engine.py`, `requirements.txt`, `final_bundle.pt` |
| `Documentation/` | Cleaning and leakage report, architecture diagrams, UI screenshots |

## Run the app (Windows, no GPU needed)

Requires Python 3.9 to 3.12. In a terminal, from the `app/` folder:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python app.py
```

`final_bundle.pt` (about 65 MB, four model states plus the threshold) must sit next to `app.py`. If it is missing, the app asks you to pick the file.

What the app does:

- **Single image:** damage type, Low/High severity (Crack and Pothole only), probability bars, the High score against its 0.40 cut-off, and a warning when the type confidence is below 70%.
- **Heatmaps:** Grad-CAM averaged over the four models, switchable between the damage-type decision and the severity score. The severity map shows what pushed the score toward High, not what makes an image Low.
- **Batch:** classify a whole folder into a sortable table, double-click a row to inspect it, export to CSV.

The app resizes every image to a square 224 x 224. It was trained on 256 px road-surface patches, so photos from other cameras or angles may give unreliable results, and it has no "not a road" class.

![Single image, damage-type heatmap](Documentation/screenshots/ui_single_damage_type.png)
![Single image, severity heatmap](Documentation/screenshots/ui_single_severity.png)
![Batch mode](Documentation/screenshots/ui_batch.png)

The screenshots show the interface. They are not an evaluation: the two single-image examples come from the training split, and the batch run is the 300-image validation crack folder.

## Reproduce training (Google Colab)

1. Open `notebooks/train_two_head.ipynb` in Colab and set the runtime to a GPU.
2. Run the cells in order. The notebook clones this repository, unzips `Dataset.zip`, builds the table from the split and label files, and checks the counts above.
3. It trains seed 42, then seeds 1, 2 and 3, evaluates on validation and test data, and saves checkpoints to Google Drive (`DL_Proj_checkpoints`) if Drive is mounted.
4. The last cells build the four-model ensemble, tune the High threshold on validation data, and save `final_bundle.pt`.

## Limits

- Fixed similarity thresholds mean some near-duplicates may remain across splits.
- The split is at image level. The dataset has no road, location or session information.
- Severity has few High examples, one annotator and a small test set. Treat it as a rough guide.
- The model classifies a whole image. It does not locate damage or measure its size.
