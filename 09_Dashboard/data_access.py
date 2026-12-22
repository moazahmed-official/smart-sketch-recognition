"""Artifact access and computations for the dashboard, without UI calls."""
import gc
import io
import json
import re
import sys
import threading
from contextlib import nullcontext
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / '03_Classification'))
sys.path.insert(0, str(BASE_DIR / '08_Detection'))
import artifacts
import detector
import inference
from preprocessing import InvalidImageError

MODELS = {
    'KNN': 'knn',
    'Linear SVM': 'linear_svm',
    'Random Forest': 'random_forest',
    'RBF SVM': 'rbf_svm',
}


def path(relative):
    return BASE_DIR / relative


# The Random Forest needs several hundred MB once loaded. It is therefore loaded
# for one operation at a time, under this lock, and released afterwards instead of
# being kept in the cache, so that memory stays within small hosting limits.
_FOREST_LOCK = threading.Lock()


def _is_forest(filename):
    return 'random_forest' in Path(filename).name


def model_path(stem):
    """Path of a saved classifier; fetches a hosted one (Random Forest) first."""
    return artifacts.ensure(f'03_Classification/{stem}_model.joblib')


def load_saved(filename):
    """Load a saved model; the large Random Forest is memory-mapped to save RAM."""
    mmap = 'r' if _is_forest(filename) else None
    return joblib.load(filename, mmap_mode=mmap)


def artifacts_hosted(relative):
    try:
        return artifacts.is_hosted(relative)
    except (OSError, ValueError, KeyError):
        return False


def stamp(filename):
    filename = Path(filename)
    return str(filename), filename.stat().st_mtime_ns


def overview():
    names = json.loads(path('01_Data_Preparation/class_names.json').read_text())
    metadata = json.loads(path('03_Classification/model_metadata.json').read_text())
    sizes = {}
    for split in ('train', 'val', 'test'):
        filename = path(f'01_Data_Preparation/splits/y_{split}.npy')
        sizes[split] = len(np.load(filename, mmap_mode='r'))
    files = {
        'Class names': '01_Data_Preparation/class_names.json',
        'Best model metadata': '03_Classification/model_metadata.json',
        'Prediction model': '03_Classification/best_pattern_recognition_model.joblib',
        'Test HOG features': '02_Feature_Extraction/X_test_hog.npy',
    }
    for name, stem in MODELS.items():
        files[name] = f'03_Classification/{stem}_model.joblib'
    for name in ('Pixel', 'HOG', 'Shape'):
        files[f'{name} clustering model'] = f'04_KMeans/{name}_kmeans.pkl'
        files[f'{name} clustering scaler'] = f'04_KMeans/{name}_scaler.pkl'
    return names, metadata, sizes, {
        name: True if path(filename).exists() else
        ('on demand' if artifacts_hosted(filename) else False)
        for name, filename in files.items()
    }


def validate_image(data):
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ('PNG', 'JPEG', 'BMP', 'WEBP'):
                raise InvalidImageError('Use a PNG, JPEG, BMP, or WebP image.')
            if image.width * image.height > 25_000_000:
                raise InvalidImageError('Image exceeds the 25 megapixel limit.')
            image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
            Image.DecompressionBombError) as exc:
        if isinstance(exc, InvalidImageError):
            raise
        raise InvalidImageError('This file could not be read as an image.') from exc


def annotate_objects(data, result):
    """Draw legible dashboard labels over the detector's composited image."""
    image = detector.annotate(io.BytesIO(data), {'objects': []})
    draw = ImageDraw.Draw(image)
    scale = max(image.size)
    font = ImageFont.load_default(size=max(12, round(scale * 0.025)))
    width = max(2, round(scale * 0.003))
    for index, obj in enumerate(result['objects'], 1):
        x1, y1, x2, y2 = obj['box']
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline='#d02121', width=width)
        label = f"#{index} {obj['class_name']}"
        bounds = draw.textbbox((0, 0), label, font=font)
        padding = max(3, width)
        label_width = bounds[2] - bounds[0] + 2 * padding
        label_height = bounds[3] - bounds[1] + 2 * padding
        left = max(0, min(x1, image.width - label_width))
        top = max(0, min(y1, image.height - label_height))
        draw.rectangle((left, top, min(image.width - 1, left + label_width),
                        min(image.height - 1, top + label_height)), fill='#a31414')
        draw.text((left + padding - bounds[0], top + padding - bounds[1]),
                  label, fill='white', font=font)
    return image


def predict(data, mode):
    validate_image(data)
    if mode == 'Single':
        return inference.predict_image(io.BytesIO(data)), None
    result = detector.detect(io.BytesIO(data))
    annotated = annotate_objects(data, result)
    output = io.BytesIO()
    annotated.save(output, format='PNG')
    return result, output.getvalue()


def saved_report(name):
    """Read the report's rounded test values for an unavailable model."""
    text = path('03_Classification/models_features_report.txt').read_text()
    sections = re.split(r'^MODEL: ', text, flags=re.MULTILINE)
    for section in sections[1:]:
        if section.splitlines()[0].strip() == name:
            accuracy = re.search(r'^Test Accuracy: ([0-9.]+)', section, re.MULTILINE)
            weighted = re.search(r'^Test Weighted F1: ([0-9.]+)', section, re.MULTILINE)
            if accuracy and weighted:
                return float(accuracy.group(1)), float(weighted.group(1))
    return None


@st.cache_data(max_entries=16, show_spinner=False)
def _comparison(model_stamp, x_stamp, y_stamp, names_stamp):
    with _FOREST_LOCK if _is_forest(model_stamp[0]) else nullcontext():
        return _evaluate(model_stamp, x_stamp, y_stamp, names_stamp)


def _evaluate(model_stamp, x_stamp, y_stamp, names_stamp):
    model_data = load_saved(model_stamp[0])
    x = np.load(x_stamp[0], mmap_mode='r')
    y = np.load(y_stamp[0], mmap_mode='r')
    names = json.loads(Path(names_stamp[0]).read_text())
    prediction = model_data['model'].predict(x)
    saved_accuracy, saved_f1 = model_data['test_accuracy'], model_data['test_weighted_f1']
    del model_data
    gc.collect()  # release the model before the next one is loaded
    labels = np.arange(len(names))
    precision, recall, f1, support = precision_recall_fscore_support(
        y, prediction, labels=labels, zero_division=0
    )
    accuracy = accuracy_score(y, prediction)
    weighted = f1_score(y, prediction, average='weighted', zero_division=0)
    return {
        'accuracy': accuracy, 'precision': precision.mean(), 'recall': recall.mean(),
        'f1': f1.mean(), 'weighted_f1': weighted,
        'saved_accuracy': saved_accuracy,
        'saved_weighted_f1': saved_f1,
        'matrix': confusion_matrix(y, prediction, labels=labels),
        'per_class': pd.DataFrame({'Class': names, 'Precision': precision,
                                   'Recall': recall, 'F1': f1, 'Support': support}),
    }


def comparison(name):
    model = model_path(MODELS[name])
    features = path('02_Feature_Extraction/X_test_hog.npy')
    labels = path('01_Data_Preparation/splits/y_test.npy')
    names = path('01_Data_Preparation/class_names.json')
    return _comparison(stamp(model), stamp(features), stamp(labels), stamp(names))


@st.cache_data(max_entries=6, show_spinner=False)
def _cluster_base(model_stamp, scaler_stamp, train_stamp):
    model = joblib.load(model_stamp[0])
    scaler = joblib.load(scaler_stamp[0])
    train = scaler.transform(np.load(train_stamp[0], mmap_mode='r'))
    pca = PCA(n_components=2, random_state=42).fit(train)
    return model, scaler, pca, train.mean(axis=0)


@st.cache_data(max_entries=12, show_spinner=False)
def _clusters(model_stamp, scaler_stamp, train_stamp, plot_stamp,
              metrics_stamp, sweep_stamp):
    model, scaler, pca, train_mean = _cluster_base(model_stamp, scaler_stamp, train_stamp)
    plotted = scaler.transform(np.load(plot_stamp[0], mmap_mode='r'))
    rng = np.random.default_rng(42)
    indices = rng.choice(len(plotted), size=min(1500, len(plotted)), replace=False)
    sample = plotted[indices]
    coords = pca.transform(sample)
    labels = model.predict(sample.astype(model.cluster_centers_.dtype))
    return {
        'k': int(model.n_clusters), 'pca_mean': pca.mean_, 'train_mean': train_mean,
        'plot_mean': plotted.mean(axis=0), 'variance': pca.explained_variance_ratio_,
        'points': pd.DataFrame({'PC1': coords[:, 0], 'PC2': coords[:, 1],
                                'Cluster': labels.astype(int)}),
        'metrics': pd.read_csv(metrics_stamp[0]), 'sweep': pd.read_csv(sweep_stamp[0]),
    }


def clusters(feature, split):
    suffix = feature.lower()
    return _clusters(
        stamp(path(f'04_KMeans/{feature}_kmeans.pkl')),
        stamp(path(f'04_KMeans/{feature}_scaler.pkl')),
        stamp(path(f'02_Feature_Extraction/X_train_{suffix}.npy')),
        stamp(path(f'02_Feature_Extraction/X_{split}_{suffix}.npy')),
        stamp(path('04_KMeans/final_feature_comparison.csv')),
        stamp(path('04_KMeans/all_kmeans_results.csv')),
    )


@st.cache_data(max_entries=64, show_spinner=False)
def _upload_cluster(data, feature, model_stamp, scaler_stamp, train_stamp):
    from preprocessing import prepare_image, hog_features
    from shape_features import extract_shape_features
    validate_image(data)
    image = prepare_image(io.BytesIO(data))
    if image is None:
        return None
    row = {'Pixel': lambda: image.reshape(-1), 'HOG': lambda: hog_features(image),
           'Shape': lambda: extract_shape_features(image)}[feature]()
    model, scaler, pca, _ = _cluster_base(model_stamp, scaler_stamp, train_stamp)
    scaled = scaler.transform(np.asarray(row).reshape(1, -1))
    cluster = int(model.predict(scaled.astype(model.cluster_centers_.dtype))[0])
    return cluster, pca.transform(scaled)[0]


def upload_cluster(data, feature):
    return _upload_cluster(data, feature,
        stamp(path(f'04_KMeans/{feature}_kmeans.pkl')),
        stamp(path(f'04_KMeans/{feature}_scaler.pkl')),
        stamp(path(f'02_Feature_Extraction/X_train_{feature.lower()}.npy')))


@st.cache_resource(max_entries=8, show_spinner=False)
def _load_model(model_stamp):
    return load_saved(model_stamp[0])


def predict_classifier(data, classifier):
    if classifier == 'RBF SVM':
        return predict(data, 'Single')[0]
    validate_image(data)
    features = inference.extract_hog_features(io.BytesIO(data))
    if features is None:
        return {'status': 'no_object', 'predicted_class': None, 'top3': []}
    stem = 'calibrated_rbf_svm' if classifier == 'RBF SVM (calibrated)' else MODELS[classifier]
    filename = model_path(stem)
    if _is_forest(filename):
        with _FOREST_LOCK:
            saved = load_saved(filename)
            try:
                return _classify(saved, features, classifier)
            finally:
                del saved
                gc.collect()
    return _classify(_load_model(stamp(filename)), features, classifier)


def _classify(saved, features, classifier):
    model, names = saved['model'], saved['class_names']
    classes = np.asarray(model.classes_)
    probability = classifier != 'Linear SVM'
    scores = np.asarray(model.predict_proba(features) if probability else model.decision_function(features))[0]
    predicted = int(classes[np.argmax(scores)]) if probability else int(model.predict(features)[0])
    primary = int(np.flatnonzero(classes == predicted)[0])
    order = [primary] + [i for i in np.argsort(-scores) if i != primary][:2]
    return {'status': 'ok', 'predicted_class': str(names[predicted]), 'class_index': predicted,
            'score_type': 'probability' if probability else 'decision_function',
            'probabilities': scores.tolist() if probability else None,
            'top3': [{'class_name': str(names[int(classes[i])]), 'class_index': int(classes[i]),
                      'score': float(scores[i])} for i in order]}


@st.cache_data(show_spinner=False)
def _overview_data(x_stamp, hog_stamp, *label_stamps):
    x = np.load(x_stamp[0], mmap_mode='r')
    hog = np.load(hog_stamp[0], mmap_mode='r')
    labels = [np.load(s[0]) for s in label_stamps]
    examples = []
    for label in range(8):
        indices = np.flatnonzero(labels[0] == label)
        # HOG distance picks recognisable drawings; raw pixels favour near-empty ones.
        rows = np.asarray(hog[indices])
        nearest = indices[np.argsort(np.sum((rows - rows.mean(axis=0)) ** 2, axis=1), kind='stable')[:4]]
        examples.append(np.asarray(x[nearest]).reshape(4, 28, 28))
    return [np.bincount(y, minlength=8) for y in labels], examples


def overview_data():
    return _overview_data(stamp(path('01_Data_Preparation/splits/X_train.npy')),
        stamp(path('02_Feature_Extraction/X_train_hog.npy')),
        *(stamp(path(f'01_Data_Preparation/splits/y_{s}.npy')) for s in ('train', 'val', 'test')))


@st.cache_data(show_spinner=False)
def read_json(file_stamp):
    return json.loads(Path(file_stamp[0]).read_text())


@st.cache_data(show_spinner=False)
def read_csv(file_stamp):
    return pd.read_csv(file_stamp[0])
