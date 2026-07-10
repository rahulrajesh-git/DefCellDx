# DefCellDx - AML Detection System

A deep learning based web application for Acute Myeloid Leukemia (AML) detection and blood cell classification using DenseNet121 and Grad-CAM visualization.

## Features

- Blood cell image classification
- AML detection
- Transfer learning with DenseNet121
- Grad-CAM heatmap visualization
- Probability prediction scores
- Flask web application

## Dataset

- The Cancer Imaging Archive (TCIA)
- Core Laboratory at Barcelona

## Model

- DenseNet121
- Transfer Learning
- Fine-Tuning

## Performance

- Accuracy: 97.96%
- Optimizer: Adam

## Technologies Used

- Python
- TensorFlow/Keras
- Flask
- OpenCV
- NumPy

## Installation

```bash
pip install -r requirements.txt
python app.py
```

## Project Workflow

1. Upload blood cell image
2. Image preprocessing
3. DenseNet121 prediction
4. AML classification
5. Grad-CAM heatmap generation
6. Display prediction results

## Screenshots

### Home Page

![Home Page](screenshots/homepage.png)

### AML Prediction with Grad-CAM

![AML Prediction](screenshots/aml_prediction.png)

### Class Probability Distribution

![Probability Distribution](screenshots/probability_distribution.png)

### Normal Blood Cell Prediction

![Normal Blood Cell Prediction](screenshots/normal_prediction.png)