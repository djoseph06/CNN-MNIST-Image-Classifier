# CNN MNIST Image Classifier (PyTorch)

This project implements a simple Convolutional Neural Network (CNN) in PyTorch to classify handwritten digits from the MNIST dataset.

## Overview
- Dataset: MNIST (28x28 grayscale images)
- Model: 3 convolutional layers followed by a fully connected layer
- Loss: CrossEntropyLoss
- Optimiser: Adam

The goal of this project was to understand convolutional layers, tensor shapes, and the full training-to-evaluation pipeline rather than to maximise accuracy.

## How it works
- MNIST is downloaded automatically using torchvision
- The CNN is trained on the training set
- The model is evaluated on the test set and accuracy is reported

## How to run
```bash
pip install torch torchvision
python first_pytorch_model.py