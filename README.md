# Sign Language Detection

A prototype that recognises five signs from a webcam and shows the predicted label on the live video.

**Signs:** hello, thank you, yes, no, I love you

## How it works

1. **Collect:** `imagescapturing.py` opens the webcam and saves 15 photos for each sign.
2. **Label:** each image needs a matching XML file with the sign's name (Pascal VOC format, as exported by tools like LabelImg).
3. **Train:** `main.py` resizes the images to 224 x 224, holds back 20% for validation and trains a small CNN for 20 epochs.
4. **Predict:** the same script then opens the webcam and writes the predicted sign and its confidence on each frame.

The network has three convolution and max-pooling blocks (32, 64 and 64 filters), a dense layer of 64 units and a five-way softmax output. It classifies the whole frame, not a cropped hand.

## Files

| File | Purpose |
|---|---|
| `imagescapturing.py` | Collects webcam images for each sign |
| `image.py` | Optional: detects a hand, crops it onto a 300 x 300 white square and saves it when you press `s` |
| `main.py` | Loads the data, trains the CNN, saves it and runs live prediction |
| `index.html` | Page template for a browser version. The server for it is not in this repo |

## Running it

You need Python, a webcam and these packages:

```bash
pip install tensorflow opencv-python numpy scikit-learn cvzone mediapipe
```

`main.py` imports Keras from `tensorflow.python.keras`, an internal path that newer TensorFlow releases may not support. If the import fails, change those lines to `tensorflow.keras`.

1. Run `python imagescapturing.py` to collect images.
2. Label the images. Put the `.jpg` and `.xml` files together in one folder, because `main.py` does not look inside subfolders.
3. Set `data_dir` in `main.py` to that folder. If you use `image.py`, change its `folder` path too.
4. Run `python main.py`. It trains first, saves `sign_language_model.h5`, then starts the webcam. Press `q` to quit.

To skip training next time, use the commented `load_model` line at the bottom of `main.py`.

## Limitations

- The dataset and trained model are not included, so you need to collect your own images.
- It knows only five signs and always picks one of them, even when no sign is shown.
- It classifies single frames, so it cannot follow signs that depend on movement.
- With a small dataset from few people, expect it to struggle with new faces, backgrounds and lighting.
