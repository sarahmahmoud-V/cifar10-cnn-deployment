# CIFAR-10 Scratch CNN — Online Deployment

This Streamlit app runs the trained CIFAR-10 CNN model in a browser.

## Files required

Keep these four files in the same GitHub repository folder:

- `app.py` — the Streamlit application.
- `requirements.txt` — Python packages.
- `scratch_cnn.keras` — your trained model exported from Kaggle.
- `preprocessing.npz` — the exact training-set mean and standard deviation.

## 1. Export the model and preprocessing values from Kaggle

Run this after training, once `cnn_model`, `mean`, and `std` exist:

```python
cnn_model.save("scratch_cnn.keras")

import numpy as np
np.savez(
    "preprocessing.npz",
    mean=mean.astype(np.float32),
    std=std.astype(np.float32)
)
```

Download both files from the Kaggle notebook output and add them to this project folder.

**Important:** Do not calculate new mean/std values from the uploaded image. The app must use the same `mean` and `std` calculated from the training split. The app applies:

`(image / 255.0 - mean) / std`

## 2. Create a GitHub repository

1. Sign in to GitHub and create a new repository, for example `cifar10-cnn-deployment`.
2. Upload `app.py`, `requirements.txt`, `scratch_cnn.keras`, and `preprocessing.npz`.
3. Make sure `app.py` is in the repository root (not inside another folder).

If GitHub rejects a model file because it is larger than 100 MB, use Git LFS or a model-hosting service instead.

## 3. Deploy with Streamlit Community Cloud

1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Choose **Create app** / **New app**.
3. Select your repository, branch (usually `main`), and main file path `app.py`.
4. Click **Deploy** and wait for the app to build.
5. Share the generated public app link with your instructor and teammates.

## Notes

- CIFAR-10 images are RGB and the model expects input shape `(32, 32, 3)`.
- The app resizes uploaded images to 32×32 and uses the saved training normalization statistics.
- CIFAR-10 contains: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.
- CIFAR-10 is a small, low-resolution image dataset. Ordinary high-resolution photos may not resemble its training images, so predictions on them may be unreliable.
