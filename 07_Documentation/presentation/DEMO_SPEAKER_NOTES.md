# Speaker notes — about 10 minutes (10 slides + live demo)

> These notes explain what to say; they are not a script to memorise. Cumulative timing is shown next to each heading.

## Before the presentation (once, from the project folder)

```bash
.venv/bin/python 08_Detection/scenes.py --source test --set clean --scenes 12 --seed 42 --output demo_pages/clean
.venv/bin/python 08_Detection/scenes.py --source test --set overlap --scenes 12 --seed 42 --output demo_pages/overlap
.venv/bin/python -m streamlit run 09_Dashboard/app.py
```

Open the dashboard pages once before presenting so the first load is done, and keep the files in an easy-to-reach folder. The same dashboard is deployed at <https://smart-sketch-recognition.streamlit.app/> (source: <https://github.com/moazahmed-official/smart-sketch-recognition>); it is a backup if the local run fails, and the first Random Forest use there downloads the 224 MB model, so trigger it beforehand.

## Slides

1. **Title (0:00–0:20):** introduce the project and the team: 8 classes and 16,000 drawings.
2. **One system, three tasks (0:20–0:50):** recognise, locate and count; the workflow from sketch to result; the eight classes.
3. **Data and feature extraction (0:50–1:30):** Quick, Draw!, cropped, resized and centred to 28×28. Split 11,200 / 2,400 / 2,400; the final models were trained on 13,600. Pixel 784, HOG 324, Shape 12: the classifiers use HOG.
4. **Classification results (1:30–2:30):** the best model is RBF SVM + HOG with 87.00% test accuracy; KNN, Linear SVM and Random Forest are lower. Stratified 5-fold on training data only: 86.71% ± 0.51, with scaling inside each fold. The test set was used more than once during development, so its figures are indicative. The confusion matrix shows cat and dog as the most confused pair.
5. **Live prediction (2:30–3:10):** the decision score only ranks the classes; it is not a percentage. The separate calibrated copy (sigmoid; accuracy 87.12%, ECE 0.0816) gives probability estimates, not guarantees; the slide shows `house_1.png` classified as house at 74.0%. The original model is unchanged and is the default. *Optional, if asked about errors:* in the app a cat sketch (`cat_5.png`) is predicted as dog at 71.8% with cat second at 27.8%, a real error that shows the cat/dog confusion.
6. **K-Means (3:10–3:50):** K = 4/4/12. A cluster is not a class, and the agreement is weak. An uploaded image gets its cluster from the saved model and appears on the PCA plot; PCA is for viewing only.
7. **Multi-object detection (3:50–4:30):** ink → grouping of connected parts → box → HOG + RBF SVM for each part → count. There is no trained detector. Solid dark edge bands are blanked first, and captions, watermarks and small marks away from the drawings are dropped before grouping. The trained models are unchanged.
8. **Detection evaluation (4:30–5:20):** two separate checks that are not comparable. Historical benchmark (synthetic pages, measured before the latest fixes; a re-check showed no material change): exact total count 91.8% for well-separated, 87.5% for close, 28.5% for overlapping. Targeted preprocessing check on 17 supplied images, used while developing the fixes: 7/16 → 9/16 correct single predictions and 7/15 → 13/15 correct one-object counts (dogs 3/11 → 5/11). Say clearly that it guided the fixes and is not independent. **There is no independent evaluation on real drawings.**
9. **Dashboard and creative features (5:20–8:50):** seven pages and the live demo below.
10. **Conclusion & Questions (8:50–9:40):** the three achievements and the short limitations statement (see the last section).

## Live demo (slide 9, 5:20–8:50)

Show the interface on slide 9 and open Streamlit:

| Time | Page | What to do | What to say |
|---|---|---|---|
| 60 s | Image Prediction (Single) | Upload `06_Samples/house/house_1.png` and change the Classifier to `RBF SVM (calibrated)`. Optionally upload `06_Samples/cat/cat_5.png` too | The default shows scores. The calibrated model shows probabilities: house at 74.0%. If you use the cat, it is predicted as dog at 71.8%, which is a real error. There is also the cluster table. |
| 50 s | Image Prediction (Multi-object) | `demo_pages/clean/scene_0005.png`, then `demo_pages/overlap/scene_0002.png` | The first has 4 objects (2 car and 2 fish). In the second, two drawings came out as one box. |
| 50 s | K-Means Clustering | Upload `house_1.png` and switch between HOG and Shape | The black mark is where the image falls. The cluster number is not a class name. |
| 50 s | Model Comparison | The table and confusion matrix, then cross-validation | The most common confusion is between cat and dog. |

If there is time left, or someone asks: Feature Visualization, Batch Prediction and Prediction History.

## Conclusion (slide 10, 8:50–9:40)

Three achievements: classification with HOG + RBF SVM (87.00% test accuracy), multi-object detection, classification and counting, and the interactive seven-page Streamlit dashboard, deployed on Streamlit Community Cloud (the live demo and GitHub links are on the slide; say them aloud and point at the link panel). Limitations: cat/dog confusion, shaded dog sketches, touching or overlapping drawings and unknown objects remain hard, and there is no independent real-image evaluation. Next steps: independent tests on real drawings, better separation of overlapping objects, rejecting unknown input, and (with approval and new data) retraining on real-style drawings.

## Expected questions

- **Why HOG?** It summarises local edge directions and suits line drawings.
- **Did you use cross-validation to choose the settings?** No. The settings were chosen on the validation set; cross-validation measures how stable the performance is.
- **Why is the calibrated accuracy slightly different?** It is a separate model, and it agrees with the original on 98.7% of the test images.
- **Why is the default not calibrated?** We kept the original model, and probabilities are available as an option.
- **Why does 87% not mean correct counting?** Detection and classification are separate steps, and any wrong box affects the page count.
- **What is the difference between classification and clustering?** The first learns from labels; the second does not.
- **Was it tested on real drawings?** Not independently. We have an evaluation tool and a plan. A small 17-image check, used while developing fixes, improved correct predictions from 7/16 to 9/16, but it is not independent evidence.
- **Did you change the models?** No. The original trained models are unchanged; only preprocessing and detection were fixed. RBF SVM v2 and the unknown-object gate are not part of the project.
- **Why do real pencil dogs still fail?** The models learned thin Quick, Draw! doodles at 28×28; cleaning the picture cannot create that style. Better results would need retraining on suitable labelled data, which has not been done.
- **What if Random Forest is not on the machine?** Its file exceeds the GitHub limit; the comparison page shows its saved figures.
