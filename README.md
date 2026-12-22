# Smart Sketch Recognition & Multi-Object Detection

**Pattern Recognition course project** · Classical machine learning · Computer vision · Streamlit

**Live demo:** <https://smart-sketch-recognition.streamlit.app/> · **Source code:** <https://github.com/moazahmed-official/smart-sketch-recognition>

A complete learning-focused pipeline for recognizing hand-drawn sketches, comparing feature representations and classical classifiers, exploring unsupervised clusters, and locating/counting multiple sketches in a composite image. A seven-page Streamlit dashboard connects to saved models and recorded evaluation results.

> **Project scope:** Eight sketch classes only: `cat`, `dog`, `car`, `tree`, `house`, `bicycle`, `airplane`, and `fish`. Results are from the Google Quick, Draw! source and synthetic composite scenes. Performance on independently drawn paper sketches and photographs has **not yet been established**.

## Highlights

- **Single-image classification:** choose the classifier; predicted class plus Top-3 rankings. SVM outputs are decision scores (**not probabilities**); KNN, Random Forest and a separate calibrated RBF SVM give probability estimates.
- **Live cluster assignment:** an uploaded sketch gets its saved K-Means cluster and a marker in the PCA view.
- **Cross-validation:** stratified 5-fold on the training split.
- **Data overview:** class distribution and example sketches.
- **Multi-object detection:** bounding boxes, labels, total object count, and counts by class.
- **Feature visualization:** source, ink mask, crop, centered 28×28 input, and HOG visualization.
- **Model comparison:** KNN, Linear SVM, Random Forest and RBF SVM on the same test split.
- **Clustering exploration:** saved Pixel, HOG and Shape K-Means models, clustering metrics and PCA projection.
- **Batch prediction:** single- and multi-object processing with CSV exports.
- **Prediction history:** session-scoped, searchable/filterable history with CSV export.

## Technologies and algorithms

| Area | Used |
|---|---|
| Language and app | Python 3.12, Streamlit |
| Image processing | Pillow, OpenCV, scikit-image (HOG) |
| Machine learning | scikit-learn: KNN, Linear SVM, RBF SVM, Random Forest, K-Means, PCA, sigmoid probability calibration |
| Detection | Classical connected-component grouping (no neural detector) |

Exact versions are pinned in [`requirements.txt`](requirements.txt).

## Dataset & workflow

The project uses **16,000** selected images from the [Google Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset), **2,000 per class**. Drawings were rendered, cropped, aspect-ratio-preserved, resized and centered as 28×28 grayscale inputs.

| Split | Images | Role |
|---|---:|---|
| Training | 11,200 | Candidate model fitting; K-Means, scalers and training PCA |
| Validation | 2,400 | Classifier configuration and K selection |
| Train + validation | 13,600 | Refit **four saved final classifiers** |
| Test | 2,400 | Reported classifier results; subsequently reused for development checks |

**Features:** Pixel (784), HOG (324; 9 orientations, 7×7 cells, 2×2 blocks), Shape (12). The selected classifier is **RBF SVM + HOG**.

```text
Image / Quick, Draw! strokes
  -> Preprocessing (ink mask, crop, resize, center)
  -> Pixel / HOG / Shape features
  -> Classification: KNN / Linear SVM / Random Forest / RBF SVM
  -> Clustering: K-Means + PCA visualization
  -> Optional multi-object grouping and per-object classification
  -> Interactive Streamlit dashboard
```

## Results

### Classification (2,400 test sketches; macro averages)

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| KNN | 81.46% | 0.8248 | 0.8146 | 0.8145 |
| Linear SVM | 84.92% | 0.8469 | 0.8492 | 0.8471 |
| Random Forest | 82.37% | 0.8216 | 0.8237 | 0.8217 |
| **RBF SVM** | **87.00%** | **0.8727** | **0.8700** | **0.8711** |

The weakest class is **dog** (F1 ≈ 0.698); cat/dog confusion is the largest pairwise error. These numbers **must not** be described as fresh, independent post-development test estimates because the test data was examined repeatedly during development.

### Cross-validation (11,200 training sketches only; stratified 5-fold)

| Model | Accuracy (mean ± std) | Macro F1 (mean ± std) |
|---|---:|---:|
| KNN | 0.8111 ± 0.0044 | 0.8105 ± 0.0043 |
| Linear SVM | 0.8294 ± 0.0068 | 0.8269 ± 0.0067 |
| Random Forest | 0.8205 ± 0.0110 | 0.8178 ± 0.0110 |
| RBF SVM | 0.8671 ± 0.0051 | 0.8673 ± 0.0048 |

Cross-validation estimates how stable each configuration is across five train/held-out partitions. Hyperparameters were already chosen, so it is not a new tuning or test step. Scaling is fitted inside each fold. These temporary models are not the saved models in the table above.

### Calibrated RBF SVM (separate model; reused test split)

SVM decision scores only rank the classes. Sigmoid calibration (5-fold, fitted on the 13,600 train+validation drawings) turns them into probability estimates in a second model.

Accuracy 87.12%, log loss 0.6466, Brier score 0.2473, expected calibration error 0.0816. The original RBF SVM is unchanged and remains the default.

### Multi-object detection (synthetic sketches, IoU ≥ 0.5)

| Scenario | Box precision | Box recall | Exact total count | Exact count for every class |
|---|---:|---:|---:|---:|
| Clean / well separated | 96.2% | 98.8% | **91.8%** | 55.5% |
| Close / nearly touching | 95.8% | 97.9% | **87.5%** | 50.0% |
| Overlap / touching boxes | 86.5% | 71.4% | **28.5%** | 15.0% |

The scene generator combines source drawings; this is **not** a measurement on real pages. Detection and classification should be evaluated separately. Phase B.1 improved overlap counting, with a small cost on clean scenes. These benchmark figures were measured **before** the later preprocessing and detection fixes described below; a 100-scene development re-check showed no material change (exact count 89 / 83 / 21 → 90 / 82 / 21 for clean / close / overlap), and the table was not recomputed.

### Targeted image check (development-time, not independent)

Preprocessing and detection were improved after the dashboard gave poor results on pictures unlike Quick, Draw! (shaded pencil dogs, coloured crayon pictures, photographs with dark bars or frames, captions and watermarks). The **original trained models are unchanged and remain the only active models.** The fixes: solid dark edge bands are blanked before the background is estimated; a picture is inverted only when its marks are lighter than the background; on coloured pictures only dark outlines are kept; and multi-object detection drops captions, watermarks and small decorations that lie away from every large drawing.

Measured on the same 17 internet-sourced images before and after (labels assigned by eye; images are third-party and not stored here):

| Measure | Before | After |
|---|---:|---:|
| Correct Single predictions (16 images) | 7/16 | **9/16** |
| of which dog | 3/11 | **5/11** |
| One-drawing images counted as exactly one object (15 images) | 7/15 | **13/15** |
| One composed two-drawing page with simulated uneven lighting and a table edge | 4 objects | **2 objects** |

**These images guided the fixes, so this is not an independent test**; per-image results and limitations are in [REAL_SKETCH_EVALUATION.md](07_Documentation/REAL_SKETCH_EVALUATION.md). The Quick, Draw!-style benchmark above (87.00%, cross-validation, K-Means) is a separate, historical measurement of the original models and is not changed by these fixes.

### Unsupervised clustering (saved test metrics)

| Feature set | Best K | Silhouette | Davies–Bouldin | ARI |
|---|---:|---:|---:|---:|
| Pixel | 4 | 0.0565 | 4.7067 | 0.1752 |
| HOG | 4 | 0.1062 | 3.4653 | 0.1911 |
| Shape | 12 | 0.1320 | 1.7610 | 0.0836 |

Cluster IDs **are not labels**, and the structure is relatively weak. PCA in the dashboard is for visualization; it is fitted on scaled **training** features, then applied to held-out points.

## Dashboard screenshots

| Data overview | Calibrated prediction |
|---|---|
| ![Data overview page](07_Documentation/screenshots/overview.png) | ![Calibrated RBF SVM prediction; here a cat sketch is misclassified as dog](07_Documentation/screenshots/pred_calibrated.png) |
| **Multi-object detection** | **Model comparison** |
| ![Multi-object detection page](07_Documentation/screenshots/pred_multi.png) | ![Model comparison page](07_Documentation/screenshots/comparison.png) |
| **Cross-validation** | **Uploaded sketch in a K-Means cluster** |
| ![Cross-validation table](07_Documentation/screenshots/cross_validation.png) | ![Cluster view with the uploaded sketch marked](07_Documentation/screenshots/kmeans_upload.png) |

## Run locally

**Prerequisite:** Python **3.12**. Python 3.14 cannot build the pinned scikit-image 0.25.2.

```bash
# Run from the repository root (Linux/macOS)
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run 09_Dashboard/app.py
```

If your system has no `python3.12` command, use [uv](https://docs.astral.sh/uv/) instead:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m streamlit run 09_Dashboard/app.py
```

See [Getting started](07_Documentation/GETTING_STARTED.md) for checks and troubleshooting.

To regenerate the cross-validation and calibration files: `.venv/bin/python 03_Classification/cross_validation.py` and `.venv/bin/python 03_Classification/calibrate_rbf_svm.py`.

Open <http://localhost:8501>. Install dependencies **before** the demo day. A fresh setup was tested on Python 3.12; Windows has not been verified.

**Random Forest model:** the file (`random_forest_model.joblib`, approximately 224 MB) exceeds GitHub's 100 MB file limit, so it is not in Git. It is published as a GitHub Release asset (tag `models-v1`) and the app downloads it **on first use**, verifying its SHA-256 and size against `deployment/artifacts.json` (the live demo and a fresh clone both do this; the first Random Forest request can take about a minute). The other classifiers and the K-Means models are in the repository. If the download is impossible (offline), the comparison page shows previously saved results and choosing Random Forest for a prediction reports the missing file; the offline alternative is the separate `random_forest_delivery.zip` package (with `.sha256`) copied into `03_Classification/` and checked with `.venv/bin/python 03_Classification/verify_random_forest.py`.

## Repository map

```text
01_Data_Preparation/    Raw/prepared data, splitting
02_Feature_Extraction/  Pixel/HOG/Shape features
03_Classification/      Saved classifiers, shared preprocessing, inference
04_KMeans/              Saved cluster models/scalers and supporting analysis
05_Reports_and_Results/ Recorded performance artifacts
06_Samples/             Example sketches
07_Documentation/       Guides, figures, report, screenshots
08_Detection/           Detection, composite scenes, evaluation tools
09_Dashboard/           Streamlit app and modular pages
deployment/             Cloud deployment notes, model-artifact manifest (SHA-256)
.streamlit/             Dashboard theme and settings
tests/                  Regression tests
requirements.txt        Pinned dependencies
```

**Launch point:** `09_Dashboard/app.py`. Full report: [`07_Documentation/report/Technical_Report.pdf`](07_Documentation/report/Technical_Report.pdf). It documents the benchmark, charts and limitations. Short version: [`Smart_Sketch_Submission_Report_3_Pages.pdf`](07_Documentation/report/Smart_Sketch_Submission_Report_3_Pages.pdf). Both have editable `.docx` sources in the same folder.

## Documentation

- [Getting started](07_Documentation/GETTING_STARTED.md)
- [Methodology](07_Documentation/METHODOLOGY.md)
- [Results](07_Documentation/RESULTS.md)
- [Project structure](07_Documentation/PROJECT_STRUCTURE.md)
- [Demo script](07_Documentation/DEMO.md)
- [Deployment (Streamlit Community Cloud)](deployment/DEPLOYMENT.md)
- [Real-sketch evaluation](07_Documentation/REAL_SKETCH_EVALUATION.md)
- Presentation: [PowerPoint](07_Documentation/presentation/Smart_Sketch_Presentation.pptx) · [PDF](07_Documentation/presentation/Smart_Sketch_Presentation.pdf) · [speaker notes](07_Documentation/presentation/DEMO_SPEAKER_NOTES.md)
- Real-sketch test: [guide](07_Documentation/real_sketch_test/REAL_SKETCH_TEST_GUIDE.md) · [tracker (Excel)](07_Documentation/real_sketch_test/Real_Sketch_Evaluation_Tracker.xlsx)

## Real-sketch evaluation (independent evaluation pending)

The repository includes an evaluator (`08_Detection/evaluate_real.py`); independently hand-drawn pages have **not** yet been supplied or scored. Only the small development-time check described above exists. Collect 10–20 pages, record ground-truth counts/classes and optionally annotate boxes, then follow [`07_Documentation/REAL_SKETCH_EVALUATION.md`](07_Documentation/REAL_SKETCH_EVALUATION.md). `labels.csv` has the columns `filename,expected`. Keep real results separate from synthetic results.

## Known limitations

- Overlapping/touching sketches often merge; disconnected parts of one sketch may be split. For the demo, **leave visible space between sketches**.
- Any detected nonblank mark is forced into one of the eight known classes; no unknown-class rejection.
- Cat/dog confusion remains the main classification error. Detailed, shaded or side-view dog sketches are often labelled cat, house or tree: 6 of 11 dog images in the targeted check were still wrong.
- Touching and overlapping drawings still merge. Some background marks (a sun, a patterned side panel, a small inset picture) can still be counted as objects. Objects outside the eight classes, such as a helicopter, are forced into one of them.
- Real paper photos/scans, uneven lighting, pencil sketches and lined backgrounds have only had the small, non-independent check above; no independent real-image evaluation exists. Better results on such images would likely need retraining on suitable labelled data, which has **not** been done.
- RBF/Linear SVM **decision scores are not probabilities**; the calibrated and native probabilities are estimates, not guarantees.
- Some larger model artifacts are not included in Git. The app has no user authentication and was developed for a local academic demonstration.

## Development and evaluation integrity

- Saved final classifiers were refitted on **13,600** train+validation drawings; K-Means and its scalers were fitted on **11,200** train drawings.
- The test split was reused during diagnostics; benchmark figures are **indicative** rather than a new independent estimate.
- Source notebooks contain Colab/Google Drive paths and are not necessary for dashboard inference.
- **56 automated tests** pass and the seven pages were checked in headless Chrome (re-verified on the current commit; the deployed app was also opened as an anonymous visitor and its seven pages and the on-demand Random Forest were checked). Re-run the tests on your checkout:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Team and acknowledgements

**Team members**

1. Arzaq Ghoneim Mohamed Refai
2. Jessica Atef Wahba Ibrahim
3. July Ashraf Taalab
4. Moaz Ahmed Mohamed Mohamed
5. Mohamed Emad Fayez Abdelwahed
6. Mohamed Abdelrahim Mahrous Mohamed

- **Supervisor:** Dr. Mina Younan
- **Assistant Supervisor:** Dr. Marco Edward
- **Course:** Pattern Recognition
- **Department:** Artificial Intelligence
- **Faculty:** Faculty of Computers & Artificial Intelligence
- **University:** Minia National University

### Team Contributions

| Team member | Contribution |
|---|---|
| Arzaq Ghoneim Mohamed Refai | Data Preparation, Cleaning, and Preprocessing. |
| Jessica Atef Wahba Ibrahim | Classification, Model Training, and Evaluation. |
| July Ashraf Taalab | K-Means Clustering and Clustering Analysis. |
| Moaz Ahmed Mohamed Mohamed | Multi-Object Detection, Object Counting, and System Integration. |
| Mohamed Emad Fayez Abdelwahed | Dashboard Architecture, Model Integration, Analytics, and Interactive Visualizations. |
| Mohamed Abdelrahim Mahrous Mohamed | Prediction Interface, Single and Batch Prediction, Results History, CSV Export, Input Validation, and Application Testing. |

Work developed for learning and demonstration in the Pattern Recognition course. AI coding assistants were used during development; the submitted team should review, understand and be able to explain the code and results.

## References & dataset license

- Google Creative Lab, [The Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset) — **CC BY 4.0** (follow attribution obligations).
- N. Dalal and B. Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR (2005).
- F. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR (2011).
- S. Lloyd, *Least Squares Quantization in PCM*, IEEE Transactions on Information Theory (1982).
- G. Bradski, *The OpenCV Library*, Dr. Dobb's Journal (2000).
