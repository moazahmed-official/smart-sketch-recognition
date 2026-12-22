# Deploying the dashboard on Streamlit Community Cloud

Nothing here retrains or replaces a model. The original RBF SVM on HOG stays the default;
KNN, Linear SVM, the calibrated RBF SVM, Random Forest and the three K-Means models are unchanged.

## What is deployed

| Setting | Value |
|---|---|
| Public URL | <https://smart-sketch-recognition.streamlit.app/> |
| Repository | `moazahmed-official/smart-sketch-recognition` (GitHub redirects the old name `Pattern-Recognition`) |
| Branch | `main` |
| Main file path | `09_Dashboard/app.py` |
| Python | 3.12 (choose it under **Advanced settings**; the `.python-version` file is only a local hint) |
| Dependencies | `09_Dashboard/requirements.txt` (Cloud reads the entrypoint folder first, then the repo root) |
| Secrets | none needed |
| Theme / upload limit | `.streamlit/config.toml` (10 MB upload limit) |

## Where the model files live

All models except one are in Git (about 150 MB tracked in total). The **Random Forest (224 MB)** exceeds GitHub's
100 MB file limit and is listed in `.gitignore`. It is published once as a **GitHub Release asset** and downloaded
by the app on first use (`09_Dashboard/artifacts.py`).

* `deployment/artifacts.json` records the SHA-256 and size of every model file and the release URL.
* A download is streamed to a temporary file, checked against its SHA-256 and size, and only then moved into place.
  A file that fails the check is deleted and the page shows a clear message; the other pages keep working.
* The Random Forest is **not** loaded at startup. It is loaded only for a Random Forest prediction or on the
  Model Comparison page, one request at a time, and released afterwards.
* Git LFS was not chosen: the free quota is 1 GB of storage and 1 GB of bandwidth per month, history would have to
  be rewritten, and Community Cloud users report clone failures when the LFS quota is used up.

Expected digest of the Random Forest file:

```
badbb405e2c8f50af9efe64c83af4d575f8132bb60a836959d329659577f1b50  random_forest_model.joblib  (224,090,951 bytes)
```

## Steps used to reach the public URL (completed: the app is live at <https://smart-sketch-recognition.streamlit.app/>)

1. **Commit and push** the deployment changes (new: `09_Dashboard/artifacts.py`, `09_Dashboard/requirements.txt`,
   `deployment/`, `tests/test_artifacts.py`; changed: `09_Dashboard/{data_access,ui,comparison_page,overview_page}.py`,
   `tests/test_phase_f_dashboard.py`).
2. **Publish the Random Forest** (check the digest first):
   ```bash
   sha256sum 03_Classification/random_forest_model.joblib      # must equal the digest above
   gh release create models-v1 03_Classification/random_forest_model.joblib \
     --repo moazahmed-official/smart-sketch-recognition \
     --title "Saved Random Forest model" \
     --notes "Original Random Forest (HOG, 400 trees). SHA-256 badbb405e2c8f50af9efe64c83af4d575f8132bb60a836959d329659577f1b50"
   ```
   The tag must be `models-v1` and the asset name `random_forest_model.joblib` (they form the URL in `artifacts.json`).
3. **Create the app** at <https://share.streamlit.io> → *Create app* → *Deploy a public app from GitHub*:
   repository, branch `main`, main file `09_Dashboard/app.py`, then **Advanced settings → Python 3.12**. Choose a subdomain and deploy.
4. **Check the deployment**: open all seven pages, make a single prediction (also with *Random Forest*) and open *Model Comparison*.
   The first Random Forest use downloads 224 MB and takes roughly a minute.

Optional: set the environment variable `SKETCH_ARTIFACT_BASE_URL` (Cloud: app settings → Secrets, as `SKETCH_ARTIFACT_BASE_URL = "…"`)
to fetch the file from a mirror instead of the release.

## Verifying locally in a clean environment

```bash
python3.12 -m venv /tmp/clean && /tmp/clean/bin/pip install -r 09_Dashboard/requirements.txt
git clone <repo> /tmp/clean-repo && cd /tmp/clean-repo     # no Random Forest file, as on Cloud
/tmp/clean/bin/python -m streamlit run 09_Dashboard/app.py
python deployment/verify_artifacts.py                        # SHA-256 check of every local model file
python -m unittest discover -s tests                         # 56 tests
```

## Resources

Measured on this machine (Linux, Python 3.12, clean environment, slim requirements):

| Situation | Resident memory |
|---|---|
| Streamlit running, no session | 56 MB |
| Overview page open (libraries and data loaded) | ≈ 330 MB |
| After RBF SVM, calibrated SVM, KNN and Linear SVM predictions | ≈ 420 MB |
| **Peak** while the Random Forest is loaded (prediction or comparison) | ≈ 840 MB |
| After the Random Forest is released | ≈ 450 MB |

The published Community Cloud memory limit could not be confirmed from the documentation (forum posts say 1 GB; another says about
2.7 GB). The peak is below 1 GB but with little margin for several simultaneous sessions. If the app is restarted for
exceeding its limit, the Random Forest option fails with an error page; the smallest remedy is to leave it out of the Cloud
deployment or host the app on a service with more memory (for example a Hugging Face Space).
Other notes: apps sleep after a period of inactivity and wake on the next visit; prediction history is kept in
memory per browser session only; uploaded images are not stored.
