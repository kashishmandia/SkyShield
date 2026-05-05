print("⏳ Initializing SkyShield AI (High-Accuracy Mode)...") 

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
import os
import sys

# --- CONFIGURATION ---
# We now look for the MEDIUM dataset (10k images)
DATA_FILENAME = 'medium_dataset.pt' 
BATCH_SIZE = 64     # Increased batch size for speed
EPOCHS = 5          # Increased epochs for better accuracy
LEARNING_RATE = 0.001

# --- 1. SMART PATH FINDING ---
current_dir = os.path.dirname(os.path.abspath(__file__))
possible_paths = [
    os.path.join(current_dir, f'../data/{DATA_FILENAME}'),
    os.path.join(current_dir, f'data/{DATA_FILENAME}'),
    os.path.join(os.getcwd(), f'data/{DATA_FILENAME}')
]

DATA_PATH = None
for path in possible_paths:
    if os.path.exists(path):
        DATA_PATH = path
        print(f"✅ Found Medium Dataset at: {DATA_PATH}")
        break

if DATA_PATH is None:
    print(f"\n❌ CRITICAL ERROR: Could not find '{DATA_FILENAME}'.")
    print("   Did you run 'create_medium_dataset.py'?")
    sys.exit()

MODEL_SAVE_PATH = os.path.join(current_dir, '../models/skyshield_cnn.pth')

# --- 2. DEFINE THE AI MODEL ---
class SkyShieldCNN(nn.Module):
    def __init__(self, num_classes):
        super(SkyShieldCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1), # Increased filters to 32
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # Increased filters to 64
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # Increased filters to 128
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256), # Larger dense layer
            nn.ReLU(),
            nn.Dropout(0.3),               # Dropout to prevent memorization
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# --- 3. TRAINING FUNCTION ---
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Training on: {device}")

    print("📦 Loading 10k dataset... (This might take 30s)")
    data = torch.load(DATA_PATH)

    X = data['x_spec'].float() 
    y = data['y'].long()       
    
    num_classes = len(torch.unique(y))
    print(f"📊 Dataset Loaded: {len(y)} samples, {num_classes} classes.")

    # Split
    full_dataset = TensorDataset(X, y)
    train_size = int(0.8 * len(full_dataset))
    test_size = len(full_dataset) - train_size
    train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False) # For validation

    model = SkyShieldCNN(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"🔥 Starting Training for {EPOCHS} Epochs...")
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if i % 20 == 0: 
                print(f"   [Epoch {epoch+1}, Batch {i}] Loss: {loss.item():.3f} | Train Acc: {100 * correct / total:.2f}%")

        # Validation Step (Check accuracy on Test Data)
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
        
        print(f"   >>> END EPOCH {epoch+1}: Test Accuracy = {100 * test_correct / test_total:.2f}%")

    print("✅ Training Finished!")
    
    save_dir = os.path.dirname(MODEL_SAVE_PATH)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"💾 Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train()