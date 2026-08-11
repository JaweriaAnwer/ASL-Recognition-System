# ASL Recognition System

Flask + TensorFlow CNN web app for American Sign Language hand-sign recognition from static images.

## What I Built

A web app where a user uploads a photo of a hand sign, and a CNN classifies it as one of 35 ASL classes (digits 0-9 and most letters). Includes a history view and a live model-accuracy page.

## The Problem

ASL is the primary language for many Deaf and hard-of-hearing people, but most hearing people can't read it. A quick, no-installation way to look up what a hand sign means helps close that gap for learners and for casual communication.

## Architecture

```
+------------------+       +---------------------+       +----------------------+
|  Browser (user)   |------>|   Flask app.py       |------>|  CNN (asl_model.h5)  |
|  uploads a photo  |       |  saves to /uploads,  |       |  64x64x3 input,      |
|                   |<------|  preprocesses image   |<------|  softmax over 35     |
|  sees prediction  |       |  runs prediction      |       |  classes             |
+------------------+       +---------------------+       +----------------------+
```

- `model.py` loads the `asl_dataset/` images (organized one folder per class), trains a small CNN (2 conv+pool blocks, dense layer, softmax output), and saves `asl_model.h5` + `classes.npy`.
- `app.py` loads that trained model at startup, serves the upload form (`index.html`), preprocesses the uploaded image (resize to 64x64, normalize), predicts the class, and renders `result.html`. `/accuracy` re-evaluates the model on a held-out split and renders `accuracy.html`.

**Stack**: Flask, TensorFlow/Keras, scikit-learn (train/test split, label encoding), OpenCV.

## Setup

```bash
pip install tensorflow flask scikit-learn opencv-python
python model.py     # trains the CNN, saves asl_model.h5 + classes.npy
python app.py        # starts the Flask server at http://localhost:5000
```

The included `asl_model.h5` and `classes.npy` are already trained (test accuracy: **97.55%**), so `python app.py` alone is enough to try it.

## What I'd Improve With More Time

- Real-time webcam recognition instead of upload-only (the model is fast enough for it)
- Fill in the missing letter classes in the dataset (currently 35 classes, missing one letter)
- Separate the accuracy re-evaluation from `app.py`'s request path — it currently reloads and re-splits the whole dataset on every prediction, which is slow
- Data augmentation (rotation, lighting, background variation) since the current dataset is a small, controlled set of hand images
- Basic input validation/error handling on the upload route (e.g. no file, wrong type)
