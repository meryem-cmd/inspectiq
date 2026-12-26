# Deploying the dashboard for free (Streamlit Community Cloud)

Streamlit Community Cloud hosts public apps straight from a GitHub repository. Streamlit's docs list roughly 2.7 GB of memory and 2 CPU cores per app at the time of writing, and say limits may change without notice. Apps without traffic sleep after 12 hours and wake on the next visit.

## Steps

1. Push this repository to GitHub (public). `requirements.txt` at the repo root is what the cloud installs.
2. Open https://share.streamlit.io, choose **Continue to sign-in**, and sign in with GitHub. Authorise Streamlit to read your repositories.
3. Click **Create app** and then **Deploy a public app from GitHub**. Fill in:
   * Repository: `<your-username>/inspectiq`
   * Branch: `main`
   * Main file path: `app/app.py`
   * App URL: any free subdomain
4. Open **Advanced settings** and set **Python version to 3.11** (PyTorch 2.5.1 has no Python 3.13 wheel). No secrets are needed.
5. Click **Deploy**. The first build installs PyTorch and takes several minutes; follow it under **Manage app → logs**.
6. The first visit downloads the 275 MB backbone weights (about a minute), verifies their checksum, then serves the dashboard. Later visits reuse them until the container restarts.

## What the cloud app contains

Only files tracked in git: the PatchCore and autoencoder checkpoints, the sample tiles and the metrics. The PaDiM checkpoint is git-ignored (121 MB), so the cloud app offers two models, not three.

## Measured locally before deploying

* Peak memory of the inference path: about 815 MB (PatchCore loaded and a full 640 px board scanned). Streamlit itself adds to this.
* A fresh start with no weights file downloads and verifies them, then runs inference.
* The app runs with `reportlab`, `onnx`, `onnxruntime` and `pytest` unavailable, so the slim `requirements.txt` is sufficient.

## Not verified (could not be tested without deploying)

* That `torch==2.5.1+cpu` from the PyTorch CPU index resolves on Community Cloud's installer. If the build fails on that line, replace the two lines `--extra-index-url ...` and `torch==2.5.1+cpu` with `torch==2.5.1` and redeploy (larger install, same behaviour).
* Inference speed on the shared cloud CPU. Locally a tile takes about 0.5 s on one thread; a full-board scan (16 tiles) will be slower if the cloud throttles CPU.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Build fails on `torch` | See the fallback above. Python must be 3.11 (or 3.10/3.12), not 3.13. |
| "Oh no." or "over its resource limits" | Reboot from **Manage app**. Memory limits are set by Streamlit and may change. |
| App shows a sleeping page | It slept after 12 h without traffic. Click the wake-up button. |
| "Could not obtain the pretrained weights" | The weights host was unreachable. Reboot the app to retry. |

The deployed app is public: anyone with the link can upload images to it. The app does not store uploads.
