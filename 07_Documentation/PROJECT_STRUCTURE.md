# Project Structure

## Main Directory

Project root:

### 01_Data_Preparation/
Contains the original dataset, processed images, labels,
class names, and train/validation/test splits.

- X.npy: All processed images.
- y.npy: Corresponding class labels.
- class_names.json: Class names.
- raw/: Original NDJSON dataset files.
- splits/: Training, validation, and testing data.

### 02_Feature_Extraction/
Contains extracted features for all data splits.

- Pixel: 784 features per image.
- HOG: 324 features per image.
- Shape: 12 features per image.

### 03_Classification/
Contains classification models and inference files.

- best_pattern_recognition_model.joblib: Selected model.
- knn_model.joblib: KNN model.
- linear_svm_model.joblib: Linear SVM model.
- rbf_svm_model.joblib: RBF SVM model.
- random_forest_model.joblib: Random Forest model.
- inference.py: Predicts the class of a new sketch.
- model_metadata.json: Selected model information.
- classification_notebook.ipynb: Classification experiments.
- preprocessing.py: Image preparation and HOG features.
- shape_features.py: The 12 Shape features.
- verify_random_forest.py: Checks the separately delivered Random Forest model.
- cross_validation.py: 5-fold cross-validation on the training split.
- calibrate_rbf_svm.py and calibrated_rbf_svm_model.joblib: Separate calibrated model.
- models_features_report.txt: Saved per-model report.

random_forest_model.joblib is over GitHub's file size limit, so it is not in Git and is absent from a fresh clone. The app downloads it on first use from the GitHub Release `models-v1` (SHA-256 checked, see `deployment/artifacts.json`); an offline copy is kept as `random_forest_delivery.zip` with its `.sha256` file.

### 04_KMeans/
Contains clustering models, scalers, and inference scripts.

- Pixel_kmeans.pkl and Pixel_scaler.pkl.
- HOG_kmeans.pkl and HOG_scaler.pkl.
- Shape_kmeans.pkl and Shape_scaler.pkl.
- inference.py: Predicts cluster assignments.
- cluster_visualizations/: PCA cluster plots.
- all_kmeans_results.csv: Experiment results.
- final_feature_comparison.csv: Feature comparison.

### 05_Reports_and_Results/
Contains final evaluation reports and visualizations.

Classification:
- Classification results.
- Class performance report.
- Confusion matrix.
- Error analysis.
- Model metadata.

KMeans:
- Clustering experiment results.
- Feature comparison.
- PCA visualizations.

Also: cross_validation_results.csv/.json and calibration_results.json.

### 06_Samples/
Contains sample test images organized by class.

There are 5 sample images (28×28) for each of the 8 classes.

### 07_Documentation/
Contains project documentation files.

- README.md
- PROJECT_STRUCTURE.md, METHODOLOGY.md, RESULTS.md
- GETTING_STARTED.md, REAL_SKETCH_EVALUATION.md, DEMO.md
- screenshots/
- presentation/: Slides (PowerPoint and PDF) and speaker notes.
- real_sketch_test/: Test guide and Excel tracker.
- report/: Technical report and three-page report (Word sources and PDFs).
- SUBMISSION_CHECKLIST.md

### 08_Detection/
- detector.py, detect.py: Multi-object detection.
- scenes.py, evaluate.py: Synthetic benchmark.
- evaluate_real.py: Evaluation of supplied hand-drawn pages.
- results/: Saved examples and metrics (see its README).

### 09_Dashboard/
Streamlit application; start it with app.py.

### tests/
Automated tests and the inference robustness check.

### Root
README.md, requirements.txt, .python-version and the Colab notebooks used for preparation, classification and clustering. The notebooks use Google Drive paths and are not needed to run the dashboard.

## Important

The classification inference script expects an image input.

The K-Means inference script expects an already extracted
feature array saved as a NumPy .npy file.

The two inference scripts have different input requirements.
