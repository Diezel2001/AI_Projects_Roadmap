# %%
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# ===== 1. Prepare dataset =====
# transforms.ToTensor() converts images from [0,255] (uint8) to [0,1] (float32)
# and rearranges shape from (H, W, C) to (C, H, W) for PyTorch.
# PyTorch’s torch.nn layers (e.g., Conv2d, Linear after flatten) 
# expect images in Channel × Height × Width format → (C, H, W).
transform = transforms.ToTensor()

# Obtain dataset
train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)

# DataLoader batches and shuffles training and testing data
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

#%%
# ===== 2. Define a simple neural network =====
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28*28, 128)
        # Why 128 neurons? It's a balance: enough capacity to learn without being too large (avoids overfitting).

        # ReLU: introduces non-linearity so the network can learn complex decision boundaries.
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # Forward pass: flatten → fc1 → relu → fc2
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = SimpleNN()

# ===== 3. Loss function & optimizer =====
# CrossEntropyLoss:
# - Combines LogSoftmax + Negative Log Likelihood in one step.
# - Ideal for multi-class classification like MNIST.
criterion = nn.CrossEntropyLoss()

# Adam optimizer:
# - Adaptive learning rate method
# - Usually converges faster and requires less parameter tuning than plain SGD.
# - Good default choice for many problems.
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ===== 4. Training loop =====
for epoch in range(5):
    model.train()  # Set model to training mode
    running_loss = 0.0
    
    for images, labels in train_loader:
        optimizer.zero_grad()         # Reset gradients from previous step
        outputs = model(images)       # Forward pass
        loss = criterion(outputs, labels)  # Compute loss
        loss.backward()               # Backpropagation: compute gradients
        optimizer.step()               # Update weights
        
        running_loss += loss.item()
    
    print(f"Epoch [{epoch+1}/5], Loss: {running_loss/len(train_loader):.4f}")

#%%
# ===== 5. Evaluation =====
model.eval()  # Set to evaluation mode (disables dropout/batchnorm)
correct = 0
total = 0
with torch.no_grad():  # No gradient calculation needed in inference
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)  # Choose class with highest logit
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Test Accuracy: {100 * correct / total:.2f}%")

# %%
