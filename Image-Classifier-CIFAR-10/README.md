# CIFAR-10 Image Classifier

This project demonstrates two approaches to classifying images from the **CIFAR-10** dataset:

1. **Traditional Machine Learning** using `scikit-learn`
2. **Basic Neural Network** using `PyTorch`

The goal is to explore how different techniques perform on the same dataset — starting with classic ML models, then moving to deep learning.

---

## About CIFAR-10

**CIFAR-10** is a well-known benchmark dataset in computer vision, developed by the **Canadian Institute for Advanced Research**.

- **Number of Images:** 60,000
  - 50,000 for training
  - 10,000 for testing
- **Image Size:** 32×32 pixels
- **Color:** RGB (3 channels)
- **Number of Classes:** 10

| Label Index | Class Name |
|-------------|------------|
| 0           | Airplane   |
| 1           | Automobile |
| 2           | Bird       |
| 3           | Cat        |
| 4           | Deer       |
| 5           | Dog        |
| 6           | Frog       |
| 7           | Horse      | 
| 8           | Ship       | 
| 9           | Truck      | 

**Why CIFAR-10?**
- Small and easy to train on without huge compute resources.
- Balanced dataset with equal samples per class.
- Common baseline for comparing ML and DL methods.

---

## 🛠️ Project Structure

### 1. **Traditional Machine Learning Approach** (scikit-learn)
- Images are **flattened** into 1D vectors (32×32×3 = 3072 features).
- Normalized pixel values between 0 and 1.
- Models tested:
  - Logistic Regression
  - Random Forest
  - Support Vector Machine (SVM)
  - k-Nearest Neighbors (kNN)
- Metrics: Accuracy, Confusion Matrix

### 2. **Neural Network Approach** (TensorFlow or PyTorch)
- Uses **Convolutional Neural Networks (CNNs)** for better performance on image data.
- Layers:
  - Convolution → ReLU → MaxPooling
  - Convolution → ReLU → MaxPooling
  - Flatten → Dense → Output (Softmax)
- Loss: Sparse Categorical Crossentropy
- Optimizer: Adam
- Metrics: Accuracy

---

## Prerequisites

Install dependencies:

```bash
pip install -r requirements.txt
```


## Results

- Got low accuracy scores with Logistic Regression and Random Forrest
- Logistic Regression (40.72%) and Random Forrest (46.54%)
- Using the Custom CNN model I got an accuracy score of: 70.06%

