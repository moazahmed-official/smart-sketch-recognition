# Demonstration plan (about 8 minutes)

This is the full dashboard walkthrough. For the 10-minute slides-plus-demo talk, use the shorter 3½-minute demo in the [speaker notes](presentation/DEMO_SPEAKER_NOTES.md).

## Before the talk

The app is also live at <https://smart-sketch-recognition.streamlit.app/> (source: <https://github.com/moazahmed-official/smart-sketch-recognition>). Use it as a backup, or as the main demo if the network is reliable; the first Random Forest use downloads the 224 MB model (about a minute), so trigger it before the talk.

```sh
.venv/bin/python 08_Detection/scenes.py --source test --set clean --scenes 12 --seed 42 --output demo_pages/clean
.venv/bin/python 08_Detection/scenes.py --source test --set overlap --scenes 12 --seed 42 --output demo_pages/overlap
.venv/bin/python -m streamlit run 09_Dashboard/app.py
```

These pages are **synthetic** (composed from dataset drawings); say so. Open each dashboard page once so the first load is not on stage.

## Walkthrough

| Time | Page | Do | Say |
|---|---|---|---|
| 0:00 | Overview | Show the classes and split cards. | Eight Quick, Draw! classes; classical pattern recognition, no deep learning. |
| 0:45 | Overview, then Feature Visualization | Upload `06_Samples/house/house_1.png`. | 16,000 images, 11,200/2,400/2,400. HOG: 324 values. Samples are already 28×28, so no crop step. |
| 1:45 | Feature Visualization | Switch to Multi-object, upload `demo_pages/clean/scene_0005.png`, pick an object. | Now the mask, crop, 28×28 input and HOG steps are all visible. |
| 2:30 | Model Comparison | Show table, chart and the RBF SVM confusion matrix. | RBF SVM is best (accuracy 87.0%, macro F1 0.871). Scroll to cross-validation: 86.7% ± 0.5% on training data. Cat and dog are confused most. Final models fitted on 13,600; test split reused. |
| 3:45 | Image Prediction | Single: `06_Samples/house/house_1.png` → house. Then `06_Samples/cat/cat_5.png` → **dog**, a real error. | Default shows decision scores, not probabilities. Switch Classifier to "RBF SVM (calibrated)" for probabilities (cat_5: dog 71.8%), and point at the cluster table. |
| 4:45 | Image Prediction | Multi-object: `demo_pages/clean/scene_0005.png` → 4 objects (2 car, 2 fish). Then `demo_pages/overlap/scene_0002.png` → 1 box for 2 drawings. | Boxes come from grouping ink, so overlapping drawings merge. |
| 5:45 | K-Means Clustering | Upload `house_1.png`, switch between HOG and Shape, show the cross on the PCA plot. | Clusters are not classes; the cross can sit among other colours because PCA shows only two dimensions. HOG has the highest ARI; Shape the best silhouette. PCA is only a 2-D view. |
| 6:45 | Batch Prediction, then Prediction History | Upload `house_1.png`, `cat_5.png` and `dog_1.png`; run, download CSV; search `cat` in history. | One bad file does not stop a batch. History lasts only for the session. |
| 7:30 | — | Summarise results and limits. | See below. |

## Closing points

- 87% test accuracy on dataset-style drawings; dog is the weakest class (F1 0.70).
- Synthetic detection: exact object count 91.8% clean, 28.5% overlapping.
- Not independently validated on real photos or scans (a small targeted check, used during development, went from 7/16 to 9/16 correct; cat/dog confusion, shaded dogs and touching drawings remain unsolved); no "unknown" class; SVM scores are not probabilities and calibrated ones are estimates; test split reused.

## Likely questions

- **Why is `cat_5` wrong?** The model confuses cats and dogs more than other pairs; see the confusion matrix.
- **Why 11,200 and 13,600?** Settings were chosen by fitting on 11,200 and checking validation; the chosen settings were then refitted on all 13,600.
- **Are the sample images unseen data?** Their split membership is not recorded, so they are examples, not an evaluation.

If Random Forest is missing on the demo machine, the comparison page shows a warning and its saved report values; say that it is too large for Git.
