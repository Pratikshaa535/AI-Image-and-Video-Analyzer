"""
Train AI Detection Model
Trains a custom model to detect AI-generated images
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import os
from tqdm import tqdm
import json
import matplotlib.pyplot as plt

class AIDetectionDataset(Dataset):
    """Dataset for AI detection"""
    
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        
        # Load images
        self.images = []
        self.labels = []
        
        # Real images (label = 0)
        real_dir = os.path.join(data_dir, 'real')
        if os.path.exists(real_dir):
            for img_name in os.listdir(real_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.images.append(os.path.join(real_dir, img_name))
                    self.labels.append(0)
        
        # AI images (label = 1)
        ai_dir = os.path.join(data_dir, 'ai')
        if os.path.exists(ai_dir):
            for img_name in os.listdir(ai_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.images.append(os.path.join(ai_dir, img_name))
                    self.labels.append(1)
        
        print(f"Loaded {len(self.images)} images:")
        print(f"  Real: {self.labels.count(0)}")
        print(f"  AI: {self.labels.count(1)}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
            
            return image, label
        
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a blank image if error
            blank = Image.new('RGB', (224, 224), (0, 0, 0))
            if self.transform:
                blank = self.transform(blank)
            return blank, label

def create_model():
    """Create model based on pre-trained ResNet50"""
    
    print("🏗️  Creating model...")
    
    # Load pre-trained ResNet50 with latest weights
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    
    # Freeze early layers
    for param in model.parameters():
        param.requires_grad = False
    
    # Replace final layer
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 2)  # 2 classes: real, ai
    )
    
    print("✅ Model created!")
    return model

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for images, labels in progress_bar:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device):
    """Validate the model"""
    
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validating"):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_loss = running_loss / len(dataloader)
    val_acc = 100 * correct / total
    
    return val_loss, val_acc

def train_model(model, train_loader, val_loader, epochs=20, device='cuda'):
    """Complete training pipeline"""
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    patience_counter = 0
    patience_limit = 5
    
    print("\n" + "="*70)
    print("🚀 STARTING TRAINING")
    print("="*70)
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 50)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print summary
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'models/best_ai_detector.pth')
            print(f"  ✅ New best model saved! (Val Acc: {best_val_acc:.2f}%)")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience_limit:
            print(f"\n⚠️  Early stopping triggered (no improvement for {patience_limit} epochs)")
            break
    
    print("\n" + "="*70)
    print(f"✅ TRAINING COMPLETE!")
    print(f"   Best Validation Accuracy: {best_val_acc:.2f}%")
    print("="*70)
    
    return history

def plot_training_history(history, save_path='training_plots'):
    """Plot and save training curves"""
    
    os.makedirs(save_path, exist_ok=True)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    ax1.plot(history['train_loss'], label='Train Loss', marker='o')
    ax1.plot(history['val_loss'], label='Val Loss', marker='o')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(history['train_acc'], label='Train Acc', marker='o')
    ax2.plot(history['val_acc'], label='Val Acc', marker='o')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'training_history.png'), dpi=300)
    print(f"\n📊 Training plots saved to: {save_path}/training_history.png")
    
    plt.close()

def test_model(model, test_loader, device):
    """Test the final model"""
    
    print("\n" + "="*70)
    print("🧪 TESTING MODEL")
    print("="*70)
    
    model.eval()
    correct = 0
    total = 0
    
    # Per-class accuracy
    class_correct = [0, 0]
    class_total = [0, 0]
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Per-class
            for i in range(len(labels)):
                label = labels[i]
                class_correct[label] += (predicted[i] == label).item()
                class_total[label] += 1
    
    overall_acc = 100 * correct / total
    
    print(f"\n📊 Test Results:")
    print(f"  Overall Accuracy: {overall_acc:.2f}%")
    print(f"\n  Per-Class Accuracy:")
    
    # Handle case where class_total might be 0
    if class_total[0] > 0:
        real_acc = 100 * class_correct[0] / class_total[0]
        print(f"    Real Images: {real_acc:.2f}%")
    else:
        print(f"    Real Images: N/A (no samples)")
    
    if class_total[1] > 0:
        ai_acc = 100 * class_correct[1] / class_total[1]
        print(f"    AI Images: {ai_acc:.2f}%")
    else:
        print(f"    AI Images: N/A (no samples)")
    
    return overall_acc

# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    print("="*70)
    print("🤖 AI DETECTION MODEL TRAINING")
    print("="*70)
    
    # Check if preprocessed data exists
    if not os.path.exists('datasets_processed/train'):
        print("\n❌ Preprocessed data not found!")
        print("Please run: python preprocess_dataset.py first")
        exit()
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    print("\n📦 Loading datasets...")
    train_dataset = AIDetectionDataset('datasets_processed/train', transform=train_transform)
    val_dataset = AIDetectionDataset('datasets_processed/val', transform=val_transform)
    test_dataset = AIDetectionDataset('datasets_processed/test', transform=val_transform)
    
    if len(train_dataset) < 50:
        print("\n⚠️  Dataset too small! Need at least 50 training images.")
        print("Please collect more data.")
        exit()
    
    # Create data loaders with error handling for num_workers
    batch_size = 32
    num_workers = 2 if os.name != 'nt' else 0  # Windows sometimes has issues with num_workers > 0
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    # Create model
    model = create_model()
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n💻 Using device: {device}")
    
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("   ⚠️  Training on CPU (will be slower)")
    
    model = model.to(device)
    
    # Training settings
    print("\n⚙️  Training Settings:")
    print(f"  Epochs: 20 (with early stopping)")
    print(f"  Batch Size: {batch_size}")
    print(f"  Learning Rate: 0.001")
    print(f"  Optimizer: Adam")
    
    proceed = input("\nStart training? (yes/no): ").lower()
    
    if proceed != 'yes':
        print("Training cancelled.")
        exit()
    
    # Train model
    history = train_model(
        model,
        train_loader,
        val_loader,
        epochs=20,
        device=device
    )
    
    # Plot history
    plot_training_history(history)
    
    # Test model
    test_acc = test_model(model, test_loader, device)
    
    # Save final results
    results = {
        'test_accuracy': float(test_acc),  # Convert to float for JSON serialization
        'history': {
            'train_loss': [float(x) for x in history['train_loss']],
            'train_acc': [float(x) for x in history['train_acc']],
            'val_loss': [float(x) for x in history['val_loss']],
            'val_acc': [float(x) for x in history['val_acc']]
        }
    }
    
    with open('models/training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*70)
    print("✅ ALL DONE!")
    print("="*70)
    print(f"\n📁 Model saved to: models/best_ai_detector.pth")
    print(f"📊 Results saved to: models/training_results.json")
    print("\nNext: Integrate model into your app!")
