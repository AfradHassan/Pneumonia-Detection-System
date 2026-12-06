# Pneumonia Detection System

## Project Overview
A deep learning-based chest X-ray image classification
system using MobileNetV2 and TensorFlow/Keras.

The application classifies X-ray images into two classes:
- NORMAL
- VIRAL PNEUMONIA

## Dataset
- Total Images: 2,350
- Normal: 1,250
- Viral Pneumonia: 1,100
- Source: Mendeley Data

## Technologies
- Python
- TensorFlow/Keras
- MobileNetV2
- NumPy
- Pillow
- Streamlit

## Features
- Upload chest X-ray images
- Image classification
- Prediction confidence score
- Class probability display

## Run Locally

Install dependencies:

pip install -r requirements.txt

Run application:

streamlit run app.py

## Disclaimer
This is an academic research prototype.
It is not intended for clinical diagnosis or
medical decision-making.
