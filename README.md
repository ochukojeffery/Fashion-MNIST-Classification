# Fashion MNIST Classifier Service

A six-layer convolutional neural network (CNN) built with Keras to classify Fashion MNIST images, served as a REST API with FastAPI and packaged with Docker.

**Author:** Ochuko Jeffery Obavbonovbe

---

## Overview

- **Model:** six-layer CNN implemented as a Python class (`FashionCNN`) using the Keras Sequential API
- **Dataset:** Fashion MNIST (60,000 training and 10,000 test grayscale images, 28×28, 10 classes)
- **Service:** FastAPI app that loads the trained model and returns a prediction for an uploaded image
- **Test accuracy:** 91.09% (test loss 0.2460) after 10 epochs

### Classes

`T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`

## Model Architecture

| # | Layer | Purpose |
|---|-------|---------|
| 1 | `Conv2D(32, 3x3, relu)` | Detects low-level features (edges, textures) |
| 2 | `MaxPooling2D(2x2)` | Downsamples feature maps |
| 3 | `Conv2D(64, 3x3, relu)` | Detects higher-level patterns |
| 4 | `MaxPooling2D(2x2)` | Downsamples again |
| 5 | `Dense(128, relu)` | Combines features for classification |
| 6 | `Dense(10, softmax)` | Outputs class probabilities |

`Flatten` and `Dropout(0.3)` are helper layers placed between layers 4 and 5 and are not counted in the six.

**Training setup:** Adam optimizer, sparse categorical cross-entropy loss, batch size 128, 10 epochs, 10% validation split, pixels scaled to 0–1, random seed 42.

## Project Structure

```
fashion-mnist-service/
├── fashion_mnist_cnn.ipynb   # Builds, trains, evaluates and saves the model
├── train.py                  # Minimal script version of the training
├── main.py                   # FastAPI service
├── sample_request.py         # Sends an image to the running service
├── fashion_cnn.keras         # Trained model (created by the notebook)
├── sample_*.png              # Test images exported from the notebook
├── requirements.txt          # Python dependencies
└── Dockerfile                # Container image definition
```

## Requirements

- Python 3.10+ (the notebook was run with TensorFlow 2.22.0 and Keras 3.16.0)
- Docker (only for the container step)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Step 1: Train and Save the Model

**Option A: Notebook (recommended).** Open `fashion_mnist_cnn.ipynb`, set `SERVICE_FOLDER` in the Setup cell to your service folder path, and run all cells. The notebook:

1. Loads and preprocesses Fashion MNIST
2. Builds the six-layer CNN (`FashionCNN` class) and trains it
3. Evaluates on the test set
4. Predicts three test images (at least two are required)
5. Saves `fashion_cnn.keras` into the service folder and checks that it reloads correctly
6. Exports sample PNG images for testing the API

**Option B: Script.**

```bash
python train.py
```

This trains a shorter 5-epoch version and writes `fashion_cnn.keras` to the current directory. Move it next to `main.py` if needed.

> The model file must be named exactly `fashion_cnn.keras` and sit next to `main.py`.

## Step 2: Run the FastAPI Service Locally

From the service folder:

```bash
uvicorn main:app --reload
```

- Health check: http://localhost:8000/
- Interactive docs (upload an image and try the endpoint): http://localhost:8000/docs

## Step 3: Test a Prediction

With the service running, in a second terminal:

```bash
python sample_request.py "sample_0_Ankle boot.png"
```

Or with curl:

```bash
curl -X POST -F "file=@sample_0_Ankle boot.png" http://localhost:8000/predict
```

Example response:

```json
{
  "class_index": 9,
  "label": "Ankle boot",
  "confidence": 0.9988
}
```

## Step 4: Build and Run with Docker

```bash
docker build -t fashion-mnist-service .
docker run -p 8000:8000 fashion-mnist-service
```

Then repeat the prediction test from Step 3 against http://localhost:8000.

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check, returns `{"status": "ok", ...}` |
| POST | `/predict` | Accepts an image file (form field `file`) and returns the predicted class |

**Image preprocessing:** any uploaded image is converted to grayscale, resized to 28×28, scaled to 0–1 and reshaped to `(1, 28, 28, 1)`, matching the training format. An unreadable file returns HTTP 400.

## Results

| Metric | Value |
|--------|-------|
| Final training accuracy | 92.10% |
| Final validation accuracy | 91.58% |
| Test accuracy | 91.09% |
| Test loss | 0.2460 |

| Test image | Predicted | Actual |
|-----------|-----------|--------|
| 0 | Ankle boot (99.88%) | Ankle boot |
| 1 | Pullover (100.00%) | Pullover |
| 2 | Trouser (100.00%) | Trouser |

## Troubleshooting

- **`fashion_cnn.keras` not found:** make sure the model file is in the same folder as `main.py` (the service loads it on the first request).
- **Port 8000 already in use:** run `uvicorn main:app --port 8001` and update the URL in `sample_request.py`.
- **Connection refused in the notebook's API test cell:** start the service (uvicorn or Docker) first.
- **Poor predictions on your own photos:** the model was trained on 28×28 grayscale clothing items on plain dark backgrounds, so photos with busy backgrounds will perform worse.
