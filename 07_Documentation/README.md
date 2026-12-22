# Smart Sketch Recognition and Multi-Object Detection System

**Live demo:** <https://smart-sketch-recognition.streamlit.app/> · **Source code:** <https://github.com/moazahmed-official/smart-sketch-recognition>

## Project Overview

A Pattern Recognition project for classifying hand-drawn sketches
using traditional machine learning algorithms and exploring
unsupervised learning through K-Means clustering.

## Dataset

Source: Google Quick, Draw! Dataset

Total Images: 16,000

Number of Classes: 8

Classes:
- Cat
- Dog
- Car
- Tree
- House
- Bicycle
- Airplane
- Fish

Image Size: 28x28 Grayscale

## Data Preparation

- Training: 11,200 images (70%)
- Validation: 2,400 images (15%)
- Testing: 2,400 images (15%)

Stratified splitting was used.

Two training sizes appear in this project:
- **11,200 images** (the training split): used to fit candidate configurations, which were compared on the 2,400 validation images, and to fit K-Means, its scalers and the PCA view.
- **13,600 images** (training + validation): the four saved classifiers, including the selected one, were refitted on these after the configuration was chosen.

## Feature Extraction

Three feature types were extracted:

1. Pixel Features: 784 dimensions.
2. HOG Features: 324 dimensions.
3. Shape Features: 12 dimensions.

## Classification

Algorithms evaluated:

- K-Nearest Neighbors (KNN)
- Linear SVM
- RBF SVM
- Random Forest

Best Model:
- Algorithm: RBF SVM
- Features: HOG
- C: 10
- Gamma: scale
- Validation Accuracy: 87.875%
- Test Accuracy: 87%

## K-Means Clustering

K-Means was applied to Pixel, HOG, and Shape features.

| Feature | Best K | Silhouette | Davies-Bouldin | ARI |
|---------|--------|------------|----------------|-----|
| Pixel | 4 | 0.056451 | 4.706727 | 0.175216 |
| HOG | 4 | 0.106204 | 3.465346 | 0.191052 |
| Shape | 12 | 0.132026 | 1.761044 | 0.083579 |

ARI is a clustering evaluation metric, not classification accuracy.

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- Scikit-image
- Matplotlib
- Pillow
- Joblib
- SciPy
- OpenCV (detection)
- Streamlit and Altair (dashboard)
- Google Colab (training notebooks)

## Project Structure

- 01_Data_Preparation
- 02_Feature_Extraction
- 03_Classification
- 04_KMeans
- 05_Reports_and_Results
- 06_Samples
- 07_Documentation
- 08_Detection
- 09_Dashboard
- tests

## More documentation

- [Getting started and troubleshooting](GETTING_STARTED.md)
- [Methodology](METHODOLOGY.md) and [results](RESULTS.md)
- [Evaluating your own sketch pages](REAL_SKETCH_EVALUATION.md)
- [Demonstration plan](DEMO.md)

- [Technical report](report/Technical_Report.pdf) ([editable source](report/Technical_Report.docx))
- [Submission checklist](SUBMISSION_CHECKLIST.md)

The older summary PDF in `04_KMeans` predates detection and the dashboard and is superseded by the technical report.

## Implementation Status

Completed:
- Dataset preparation.
- Feature extraction.
- Classification experiments.
- K-Means experiments.
- Model saving and inference testing.
- Evaluation reports.

Also implemented:
- Multi-object detection and bounding-box annotations.
- Stratified 5-fold cross-validation on the training split.
- A separate calibrated RBF SVM and live K-Means assignment of uploads.
- Interactive dashboard with prediction, feature visualization, batch processing, session history, comparison and clustering.

## Important Notes

The saved best classifier achieves 87% accuracy when evaluated on the test split. Final classifiers were fitted on the combined 13,600 training and validation examples.

The validation accuracy (87.875%) comes from a model fitted on 11,200 images; the test accuracy (87%) from the refitted 13,600-image model. They are not a before/after comparison. The test split was reused during development, so treat test figures as indicative.

The original handoff also reported 84% on a separate 100-image inference test. No script or image list in this repository reproduces that figure.

SVM scores are raw decision values, not probabilities. KNN and Random Forest give uncalibrated model-estimated probabilities; a separate calibrated RBF SVM gives calibrated estimates. See [results](RESULTS.md).

K-Means is evaluated using clustering metrics rather than accuracy.

## Team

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

## Team Contributions

| Team member | Contribution |
|---|---|
| Arzaq Ghoneim Mohamed Refai | Data Preparation, Cleaning, and Preprocessing. |
| Jessica Atef Wahba Ibrahim | Classification, Model Training, and Evaluation. |
| July Ashraf Taalab | K-Means Clustering and Clustering Analysis. |
| Moaz Ahmed Mohamed Mohamed | Multi-Object Detection, Object Counting, and System Integration. |
| Mohamed Emad Fayez Abdelwahed | Dashboard Architecture, Model Integration, Analytics, and Interactive Visualizations. |
| Mohamed Abdelrahim Mahrous Mohamed | Prediction Interface, Single and Batch Prediction, Results History, CSV Export, Input Validation, and Application Testing. |

## Setup and inference

Python 3.12 is validated. Python 3.14 fails to build the pinned scikit-image 0.25.2.
Create an environment and install the dependencies (full `uv` commands are in
[Getting started](GETTING_STARTED.md)):

```sh
python3.12 -m venv .venv        # or, without a system 3.12: uv venv -p 3.12 --seed .venv
source .venv/bin/activate
pip install -r requirements.txt
python 03_Classification/inference.py path/to/sketch.png
python -m unittest discover -s tests -v
python tests/evaluate_inference.py --split val
```

## Detection

Run `python 08_Detection/detect.py image.png --output annotated.png` to print JSON detections and optionally save an annotated image. `python 08_Detection/evaluate.py --source dev --set clean --output /tmp/scenes` generates and evaluates composites; `close` and `overlap` exercise harder layouts.

The detector extracts foreground using the single-sketch preprocessing rules (including blanking of solid dark edge bands, inversion only of light-on-dark drawings, and dark-outline extraction on coloured pictures), removes page-edge lines, drops captions, watermarks and small marks lying away from every large drawing, groups nearby connected strokes, splits a group again when its strokes form two or more comparably sized clusters more than about 16 px apart (so overlapping boxes alone no longer force a merge), and classifies each isolated group with the existing HOG/SVM model. Disconnected strokes may split, nearby drawings may merge, and overlapping drawings are especially difficult. The dev classifier results are optimistic because the classifier was trained on train and validation data. The test split was already used earlier in the project.

Objects whose longest side is below 2% of the page's longest side (or 5 pixels, whichever is larger) are ignored after grouping, so genuinely tiny drawings can be missed. Isolated one- and two-pixel components cannot start an object, though they can be attached as details to a nearby group.

Marks whose longest side is under 2% of the page's longer side are ignored, so genuinely tiny drawings are missed. A larger stray mark is counted as an object. Long lines near the page edge are treated as a frame; a frame drawn further inside the page is not removed.

## Dashboard

The dashboard is also deployed on Streamlit Community Cloud at <https://smart-sketch-recognition.streamlit.app/> (source: <https://github.com/moazahmed-official/smart-sketch-recognition>; see [deployment/DEPLOYMENT.md](../deployment/DEPLOYMENT.md)). To run it locally, install `requirements.txt` with Python 3.12. The dashboard must be run from the repository root: `streamlit run 09_Dashboard/app.py`. The dashboard includes Overview, Image Prediction, Feature Visualization, Batch Prediction, Prediction History, Model Comparison and K-Means Clustering. Batch prediction accepts up to 50 single images or 20 multi-object images, at most 10 MB each and 100 MB total; images are limited to 25 megapixels. History is kept only in the browser session and can disappear on refresh, reconnection or server restart.

Classifier metrics recomputed from saved models on the test split are distinct from synthetic-scene detection results. The test set was reused during development, so test metrics are indicative rather than an untouched final evaluation. Detection results are from synthetic scenes, measured before the latest preprocessing and detection fixes (a 100-scene re-check showed no material change); real photos and scans have not been independently validated. A small targeted check on 17 supplied images (single-image correct 7/16 → 9/16, dogs 3/11 → 5/11, one-drawing counts 7/15 → 13/15) was used while developing the fixes and is **not** an independent test; see [REAL_SKETCH_EVALUATION.md](REAL_SKETCH_EVALUATION.md). The original trained models are unchanged. Touching or overlapping sketches can merge, and disconnected parts can split.
