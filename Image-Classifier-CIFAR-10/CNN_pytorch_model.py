# %%
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

# -----------------------------
# 1. DATA PREPARATION
# -----------------------------

# Transform: convert images to tensors & normalize (mean=0.5, std=0.5 for each channel)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Download & load CIFAR-10 training set
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)

# Download & load CIFAR-10 test set
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)

# -----------------------------
# 2. DEFINE THE CNN MODEL
# -----------------------------
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()                       # Initialize the parent nn.Module class
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)       # Conv layer: 3 input channels (RGB), 32 filters, 3x3 kernel
        self.pool = nn.MaxPool2d(2, 2)                    # Max pooling: reduces width & height by factor of 2
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)      # Conv layer: 32 input channels, 64 filters, 3x3 kernel
        self.fc1 = nn.Linear(64 * 8 * 8, 64)              # Fully connected: flatten to 64 neurons
        self.fc2 = nn.Linear(64, 10)                      # Output layer: 10 classes for CIFAR-10

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))          # Apply conv1 → ReLU → pool
        x = self.pool(torch.relu(self.conv2(x)))          # Apply conv2 → ReLU → pool
        x = x.view(-1, 64 * 8 * 8)                        # Flatten tensor for fully connected layers
        x = torch.relu(self.fc1(x))                       # Apply fully connected layer → ReLU
        x = self.fc2(x)                                   # Output logits (scores for each class)
        return x                                          # Return predictions


# Create the model
net = Net()

# -----------------------------
# 3. LOSS FUNCTION & OPTIMIZER
# -----------------------------
criterion = nn.CrossEntropyLoss()       # Good for multi-class classification
optimizer = optim.Adam(net.parameters(), lr=0.001)

# -----------------------------
# 4. TRAINING LOOP
# -----------------------------
for epoch in range(20):  # Train for 10 passes over the data
    running_loss = 0.0
    for inputs, labels in trainloader:
        optimizer.zero_grad()           # Reset gradients
        outputs = net(inputs)           # Forward pass
        loss = criterion(outputs, labels)  # Calculate loss
        loss.backward()                  # Backpropagation
        optimizer.step()                  # Update weights
        running_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {running_loss/len(trainloader):.4f}")

# -----------------------------
# 5. EVALUATION ON TEST SET
# -----------------------------
correct = 0
total = 0
with torch.no_grad():  # No gradients needed for evaluation
    for inputs, labels in testloader:
        outputs = net(inputs)
        _, predicted = torch.max(outputs, 1)   # Get class with highest score
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Test Accuracy: {100 * correct / total:.2f}%")

# %%
