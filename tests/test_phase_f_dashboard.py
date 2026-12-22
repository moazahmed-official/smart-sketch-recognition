import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '09_Dashboard'))
import data_access as data
import history
from preprocessing import prepare_image, hog_features
from shape_features import extract_shape_features


def png(image):
    output = io.BytesIO()
    Image.fromarray(image).save(output, format='PNG')
    return output.getvalue()


def absent_forest(stem):
    """Stand-in for a Random Forest that is missing and cannot be downloaded."""
    raise data.artifacts.ArtifactUnavailable(f'03_Classification/{stem}_model.joblib', 'download failed (HTTP 404).')


class PhaseFDashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = np.load(ROOT / '01_Data_Preparation/splits/X_train.npy', mmap_mode='r')[0]
        cls.content = png(cls.image)

    def test_upload_clusters_use_saved_models_and_training_pca(self):
        prepared = prepare_image(io.BytesIO(self.content))
        for feature, row in [('Pixel', prepared.ravel()), ('HOG', hog_features(prepared)),
                             ('Shape', extract_shape_features(prepared))]:
            with self.subTest(feature=feature):
                model = joblib.load(ROOT / f'04_KMeans/{feature}_kmeans.pkl')
                scaler = joblib.load(ROOT / f'04_KMeans/{feature}_scaler.pkl')
                scaled = scaler.transform(np.asarray(row).reshape(1, -1))
                expected = model.predict(scaled.astype(model.cluster_centers_.dtype))[0]
                training = scaler.transform(np.load(ROOT / f'02_Feature_Extraction/X_train_{feature.lower()}.npy'))
                pca = PCA(n_components=2, random_state=42).fit(training)
                with patch.object(type(model), 'fit', side_effect=AssertionError('fit')), patch.object(type(scaler), 'fit', side_effect=AssertionError('fit')):
                    cluster, point = data.upload_cluster(self.content, feature)
                self.assertEqual(cluster, expected)
                np.testing.assert_allclose(point, pca.transform(scaled)[0])
                refit = PCA(n_components=2, random_state=42).fit(np.vstack([training, scaled]))
                self.assertFalse(np.allclose(point, refit.transform(scaled)[0], rtol=1e-7, atol=1e-7))

    def test_blank_invalid_and_default(self):
        self.assertIsNone(data.upload_cluster(png(np.full((28, 28), 255, np.uint8)), 'Pixel'))
        with self.assertRaises(data.InvalidImageError): data.upload_cluster(b'bad', 'Pixel')
        self.assertEqual(data.predict_classifier(self.content, 'RBF SVM'), data.inference.predict_image(io.BytesIO(self.content)))

    def test_probability_models_and_missing(self):
        for name, stem in [('KNN', 'knn'), ('Random Forest', 'random_forest'), ('RBF SVM (calibrated)', 'calibrated_rbf_svm')]:
            filename = ROOT / f'03_Classification/{stem}_model.joblib'
            if not filename.exists(): continue
            with self.subTest(name=name):
                result = data.predict_classifier(self.content, name)
                model = joblib.load(filename)['model']
                expected = model.predict_proba(data.inference.extract_hog_features(io.BytesIO(self.content)))[0]
                np.testing.assert_allclose(result['probabilities'], expected)
                self.assertAlmostEqual(sum(result['probabilities']), 1)
                self.assertEqual(result['class_index'], model.classes_[np.argmax(expected)])
        with patch.object(data, 'model_path', side_effect=absent_forest):
            with self.assertRaises(FileNotFoundError): data.predict_classifier(self.content, 'Random Forest')

    def render_prediction(self, classifier):
        """Run the real page with a stand-in upload (AppTest cannot drive uploaders)."""
        def page(root, content, classifier):
            import sys
            from unittest.mock import patch
            sys.path.insert(0, root + '/09_Dashboard')
            import streamlit as st
            import prediction_page

            class Upload:
                name, file_id = 'sketch.png', 'one'

                def getvalue(self):
                    return content

            with patch.object(st, 'file_uploader', return_value=Upload()), \
                    patch.object(st, 'selectbox', return_value=classifier):
                prediction_page.render()

        app = AppTest.from_function(page, args=(str(ROOT), self.content, classifier), default_timeout=120).run()
        self.assertFalse(app.exception)
        text = ' '.join(item.value for item in [*app.markdown, *app.caption, *app.error])
        return app, text

    def test_rendered_classifier_labels(self):
        for classifier, column in [('RBF SVM', 'Decision score'), ('Linear SVM', 'Decision score'),
                                   ('KNN', 'Probability'), ('RBF SVM (calibrated)', 'Probability'),
                                   ('Random Forest', 'Probability')]:
            if classifier == 'Random Forest' and not (ROOT / '03_Classification/random_forest_model.joblib').exists():
                continue
            with self.subTest(classifier=classifier):
                app, text = self.render_prediction(classifier)
                self.assertIn(column, app.dataframe[0].value.columns)
                self.assertEqual(list(app.dataframe[1].value['Features']), ['Pixel', 'HOG', 'Shape'])
                self.assertEqual(app.session_state['history_entries'][0]['Classifier'], classifier)
                if column == 'Decision score':
                    self.assertIn('Decision scores, not probabilities', text)
                    self.assertNotIn('Predicted probability', text)
                else:
                    self.assertIn('Predicted probability', text)

    def test_rendered_missing_random_forest(self):
        with patch.object(data, 'model_path', side_effect=absent_forest):
            app, text = self.render_prediction('Random Forest')
        self.assertIn('random_forest_model.joblib', text)

    def test_hyperparameters_are_shown(self):
        app = AppTest.from_file(str(ROOT / '09_Dashboard/comparison_page.py'), default_timeout=120).run()
        tables = [d.value for d in app.dataframe if 'Parameters' in d.value.columns]
        self.assertEqual(len(tables[0]), 5)
        self.assertFalse(tables[0]['Parameters'].str.contains('=None, |=nan').any())
        self.assertIn('n_estimators=400', ' '.join(tables[0]['Parameters']))

    def test_comparison_page_sections(self):
        app = AppTest.from_file(str(ROOT / '09_Dashboard/comparison_page.py'), default_timeout=60).run()
        self.assertFalse(app.exception)
        headings = [item.value for item in app.subheader]
        for title in ('Cross-validation', 'Selected hyperparameters', 'Explore recorded validation results'):
            self.assertIn(title, headings)

    def test_history_and_examples(self):
        state = {}
        history.add(state, 'test.png', 'Single', {'status': 'ok'}, classifier='KNN')
        self.assertEqual(history.filtered(state).iloc[0]['Classifier'], 'KNN')
        counts, examples = data.overview_data()
        self.assertEqual(len(examples), 8)
        x = np.load(ROOT / '01_Data_Preparation/splits/X_train.npy')
        y = np.load(ROOT / '01_Data_Preparation/splits/y_train.npy')
        hog = np.load(ROOT / '02_Feature_Extraction/X_train_hog.npy')
        for label, actual in enumerate(examples):
            group = x[y == label]
            rows = hog[y == label]
            distances = ((rows - rows.mean(axis=0)) ** 2).sum(axis=1)
            np.testing.assert_array_equal(actual, group[np.argsort(distances, kind='stable')[:4]])


if __name__ == '__main__': unittest.main()
