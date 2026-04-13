# MNIST Handwritten Digit Recognizer

This project explores handwritten digit classification using the **MNIST** dataset.

The goal is to train a simple deep learning model to classify handwritten digits

---

## About MNIST

**MNIST** is a classic benchmark dataset in machine learning and computer vision, containing images of handwritten digits from 0 to 9.

- **Number of Images:** 70,000  
  - 60,000 for training  
  - 10,000 for testing
- **Image Size:** 28×28 pixels  
- **Color:** Grayscale (1 channel)  
- **Number of Classes:** 10 (digits 0–9)

| Label Index | Digit |
|-------------|-------|
| 0           | 0     |
| 1           | 1     |
| 2           | 2     |
| 3           | 3     |
| 4           | 4     |
| 5           | 5     |
| 6           | 6     |
| 7           | 7     | 
| 8           | 8     | 
| 9           | 9     | 

**Why MNIST?**
- Simple and fast to train on any machine.
- A standard baseline for testing new models.
- Easy to visualize and interpret results.

---

## Prerequisites

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Project Structure

### **Neural Network Approach** (PyTorch)
- Uses a simple **fully connected feedforward network**:
  - Input layer (784 units) → ReLU
  - Hidden layer (128 units) → ReLU
  - Output layer (10 units, one per digit)
- Loss: CrossEntropyLoss
- Optimizer: Adam
- Metrics: Accuracy

---

## Results

Model has an accuracy of 97.47%

