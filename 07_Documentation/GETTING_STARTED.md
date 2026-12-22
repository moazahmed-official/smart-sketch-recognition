# Getting started

## Requirements

- Python **3.12** (Python 3.14 cannot build the pinned scikit-image 0.25.2).
- About 1 GB of free memory for the running dashboard.

## Install and run

Run every command from the repository root.

With a system Python 3.12:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run 09_Dashboard/app.py
```

Without one (no `python3.12` command), using [uv](https://docs.astral.sh/uv/):

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m streamlit run 09_Dashboard/app.py
```

On Windows use `.venv\Scripts\python` in place of `.venv/bin/python` (not tested on Windows).

Open <http://localhost:8501>.

## Random Forest model (downloaded on first use)

`random_forest_model.joblib` (224 MB) is not in Git, so a clone does not contain it. The app downloads it from the GitHub Release `models-v1` the first time Random Forest is needed (Random Forest prediction or Model Comparison) and verifies its SHA-256 before using it; this takes roughly a minute. The live demo (<https://smart-sketch-recognition.streamlit.app/>) behaves the same way.

Offline alternative: the team also keeps it as `random_forest_delivery.zip` with `random_forest_delivery.zip.sha256`. With both files in the same folder (Linux):

```sh
sha256sum -c random_forest_delivery.zip.sha256
```

Unzip it, copy `random_forest_model.joblib` into the repository's `03_Classification/`, then from the repository root:

```sh
.venv/bin/python 03_Classification/verify_random_forest.py
```

Only load a model file that you received from the team: loading a joblib file can run code.

## Check the installation

```sh
.venv/bin/python -m unittest discover -s tests
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Install fails while building scikit-image | Wrong Python version. Recreate `.venv` with 3.12. |
| `No module named streamlit` | Use `.venv/bin/python -m streamlit`, not a global `streamlit`. |
| Port 8501 is in use | Add `--server.port 8502`. |
| "Random Forest unavailable" on Model Comparison | The model is too large for Git and is downloaded on first use. This message appears if the download is impossible (offline or blocked): connect to the internet, or add the file from the offline delivery package (see above). The other pages open without it. |
| "Required file is unavailable: …" | Restore the named file with Git, for example `git checkout -- <path>`. |
| "No object detected" | The page has no visible ink, or the marks are too faint or tiny. Use dark ink on a plain light background. Solid dark bars at the image edge are ignored. |
| "Unsupported colour mode" | Save the image as RGB (CMYK is not supported). |
| Upload rejected | Use PNG, JPEG, BMP or WebP, at most 10 MB and 25 megapixels. |
| Batch rejected | At most 50 files (20 in multi-object mode) and 100 MB in total. |
| History or results disappeared | They live only in the browser session; refreshing or restarting clears them. Export CSV first. |
| Warning about a scikit-learn version when loading models | Install the pinned versions from `requirements.txt`. |

The server listens on your network by default. To keep it local, add `--server.address 127.0.0.1`. The app has no login and is not prepared for public hosting.
