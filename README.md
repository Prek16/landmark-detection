# Google Landmark Detection with Machine Learning

A deep learning project that identifies landmarks from images using TensorFlow Hub's pre-trained models and custom EfficientNet models.

## Features

- Pre-trained Google landmark classifier
- Custom model training with EfficientNet
- Streamlit web interface
- Command-line detection tool
- Support for 100+ landmark classes

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Web App (Streamlit)

```bash
streamlit run app.py
```

### 2. Command Line Detection

```bash
python detect_landmark.py -i path/to/landmark/image.jpg
```

### 3. Train Custom Model

Organize your dataset:
```
dataset/
├── landmark1/
│   └── images...
├── landmark2/
│   └── images...
└── ...
```

Train:
```bash
python train_model.py
```

## Models

### Pre-trained Model
- Google's on-device landmark classifier (Asia V1)
- From TensorFlow Hub
- Input size: 321x321
- Optimized for mobile deployment

### Custom Model
- Base: EfficientNetB0
- Input size: 224x224
- Configurable number of classes
- Transfer learning approach

## Dataset

For training custom models, use:
- Google Landmarks Dataset v2
- Custom landmark images organized by class

## Reference

Based on: https://amanxai.com/2020/11/08/landmark-detection-with-machine-learning/
