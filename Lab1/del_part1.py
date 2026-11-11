import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from datasets import load_dataset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ==========================================
# PART 1: NumPy Convolution & Max-Pooling
# ==========================================
def conv2d_numpy(input_mat, kernel, stride=1, padding=0):
    if padding > 0:
        input_mat = np.pad(input_mat, ((padding, padding), (padding, padding)), mode='constant')
    h_in, w_in = input_mat.shape
    k_h, k_w = kernel.shape
    h_out = ((h_in - k_h) // stride) + 1
    w_out = ((w_in - k_w) // stride) + 1
    output = np.zeros((h_out, w_out))
    for i in range(0, h_out):
        for j in range(0, w_out):
            region = input_mat[i*stride:i*stride+k_h, j*stride:j*stride+k_w]
            output[i, j] = np.sum(region * kernel)
    return output

def maxpool2d_numpy(input_mat, pool_size=2, stride=2):
    h_in, w_in = input_mat.shape
    h_out = ((h_in - pool_size) // stride) + 1
    w_out = ((w_in - pool_size) // stride) + 1
    output = np.zeros((h_out, w_out))
    for i in range(0, h_out):
        for j in range(0, w_out):
            region = input_mat[i*stride:i*stride+pool_size, j*stride:j*stride+pool_size]
            output[i, j] = np.max(region)
    return output

def verify_numpy_operations():
    print("--- Verifying NumPy Convolution & Max-Pooling ---")
    test_matrix = np.array([
        [1, 2, 3, 0],
        [4, 5, 6, 1],
        [7, 8, 9, 2],
        [0, 1, 2, 3]
    ], dtype=float)
    kernel = np.array([
        [1, 0],
        [0, 1]
    ], dtype=float)
    
    conv_res = conv2d_numpy(test_matrix, kernel, stride=1, padding=0)
    pool_res = maxpool2d_numpy(test_matrix, pool_size=2, stride=2)
    print("Convolution Output:\n", conv_res)
    print("Max-Pooling Output:\n", pool_res)

# ==========================================
# PART 2: PyTorch Dataset & Preprocessing
# ==========================================
class HuggingFaceCIFAR10(torch.utils.data.Dataset):
    def __init__(self, hf_dataset, transform=None):
        self.dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = item['img']
        label = item['label']
        if self.transform:
            image = self.transform(image)
        return image, label

# ==========================================
# PART 3: CNN Model Definition
# ==========================================
class BasicCNN(nn.Module):
    def __init__(self):
        super(BasicCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# ==========================================
# Execution Pipeline
# ==========================================
def main():
    os.makedirs("outputs", exist_ok=True)
    verify_numpy_operations()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")

    # Load from Hugging Face Hub
    print("Loading CIFAR-10 from Hugging Face Hub...")
    raw_train = load_dataset("cifar10", split="train")
    raw_test = load_dataset("cifar10", split="test")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    train_data = HuggingFaceCIFAR10(raw_train, transform=transform)
    test_data = HuggingFaceCIFAR10(raw_test, transform=transform)

    # Subsets: 10,000 train, 2,000 val, 2,000 test
    train_subset = Subset(train_data, range(10000))
    val_subset = Subset(train_data, range(10000, 12000))
    test_subset = Subset(test_data, range(2000))

    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_subset, batch_size=64, shuffle=False)

    model = BasicCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 10
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    print("\nTraining CNN...")
    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total

        # Validation
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                v_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                v_correct += (preds == labels).sum().item()
                v_total += labels.size(0)

        val_loss = v_loss / v_total
        val_acc = v_correct / v_total

        history['train_loss'].append(epoch_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(epoch_acc)
        history['val_acc'].append(val_acc)

        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f} | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

    # Plot & save learning curves
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train')
    plt.plot(history['val_loss'], label='Val')
    plt.title('Loss Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train')
    plt.plot(history['val_acc'], label='Val')
    plt.title('Accuracy Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/learning_curves.png")
    plt.close()

    # Evaluation on Test Set & Confusion Matrix
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=raw_train.features['label'].names)
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    plt.title("CIFAR-10 Confusion Matrix")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    print("\nTraining and evaluation complete. Artifacts saved in 'outputs/'.")

if __name__ == "__main__":
    main()
