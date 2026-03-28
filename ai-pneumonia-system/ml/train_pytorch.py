import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import sys
import kagglehub

# Import our custom multimodal models
from models import MultimodalResNet, MultimodalDenseNet, MultimodalEfficientNet

# Configuration
print("Downloading datasets from Kaggle. This may take a while for the first time...")
# Download Chest X-ray dataset
XRAY_BASE_DIR = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
# Download SARS-COV-2 CT-Scan dataset
CT_BASE_DIR = kagglehub.dataset_download("plameneduardo/sarscov2-ctscan-dataset")

# The downloaded X-ray dataset usually has a nested "chest_xray" folder
if os.path.exists(os.path.join(XRAY_BASE_DIR, "chest_xray", "train")):
    XRAY_DIR = os.path.join(XRAY_BASE_DIR, "chest_xray")
else:
    XRAY_DIR = XRAY_BASE_DIR

# The CT dataset has "COVID" and "non-COVID" directories directly inside the root
CT_DIR = CT_BASE_DIR

WEIGHTS_DIR = r"c:\Users\Desktop\Downloads\Pneumonia\ai-pneumonia-system\ml\weights"

BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 1e-4

# Ensure weights directory exists
os.makedirs(WEIGHTS_DIR, exist_ok=True)

class MultimodalPneumoniaDataset(Dataset):
    """
    Custom PyTorch Dataset that yields paired (X-ray, CT) images and labels.
    Pairs NORMAL X-rays with non-COVID CTs (Label 0).
    Pairs PNEUMONIA X-rays with COVID CTs (Label 1).
    """
    def __init__(self, xray_dir, ct_dir, split="train", transform=None):
        self.xray_dir = xray_dir
        self.ct_dir = ct_dir
        self.split = split
        self.transform = transform
        
        # Collect X-ray images
        xray_split = "train" if split == "train" else "val"
        self.xray_normal = sorted(glob.glob(os.path.join(xray_dir, xray_split, 'NORMAL', '*.*')))
        self.xray_pneumonia = sorted(glob.glob(os.path.join(xray_dir, xray_split, 'PNEUMONIA', '*.*')))
        
        # Collect CT images (no train/val native folders, we must manually slice)
        # Kaggle structure has 'COVID' and 'non-COVID' folders inside the root
        ct_covid = sorted([f for f in glob.glob(os.path.join(ct_dir, 'COVID', '*.*')) if os.path.isfile(f)])
        ct_non_covid = sorted([f for f in glob.glob(os.path.join(ct_dir, 'non-COVID', '*.*')) if os.path.isfile(f)])
        
        # Split 80/20 for train/val deterministically
        split_idx_covid = int(0.8 * len(ct_covid))
        split_idx_non = int(0.8 * len(ct_non_covid))
        
        if split == "train":
            self.ct_pneumonia = ct_covid[:split_idx_covid] # COVID is label 1
            self.ct_normal = ct_non_covid[:split_idx_non]  # non-COVID is label 0
        else:
            self.ct_pneumonia = ct_covid[split_idx_covid:]
            self.ct_normal = ct_non_covid[split_idx_non:]
            
        self.pairs = []
        
        # NORMAL class (Label 0)
        # We loop up to the length of whichever is larger by repeating the smaller list
        num_normal = max(len(self.xray_normal), len(self.ct_normal))
        if num_normal > 0:
            for i in range(num_normal):
                x = self.xray_normal[i % len(self.xray_normal)]
                c = self.ct_normal[i % len(self.ct_normal)]
                self.pairs.append((x, c, 0))
            
        # PNEUMONIA class (Label 1)
        num_pneumonia = max(len(self.xray_pneumonia), len(self.ct_pneumonia))
        if num_pneumonia > 0:
            for i in range(num_pneumonia):
                x = self.xray_pneumonia[i % len(self.xray_pneumonia)]
                c = self.ct_pneumonia[i % len(self.ct_pneumonia)]
                self.pairs.append((x, c, 1))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        x_path, c_path, label = self.pairs[idx]
        
        try:
            x_img = Image.open(x_path).convert('RGB')
        except:
            x_img = Image.new('RGB', (224, 224), color='black') # Fallback if read fails

        try:
            c_img = Image.open(c_path).convert('RGB')
        except:
            c_img = Image.new('RGB', (224, 224), color='black')

        if self.transform:
            x_img = self.transform(x_img)
            c_img = self.transform(c_img)
            
        return x_img, c_img, torch.tensor(label, dtype=torch.long)

def get_transforms(is_train=True):
    if is_train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def train_model(model, name, train_loader, val_loader, device):
    print(f"\\n{'='*50}\\n🚀 Training {name}\\n{'='*50}")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_val_acc = 0.0
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Training loop
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        for x_img, c_img, labels in pbar:
            x_img, c_img, labels = x_img.to(device), c_img.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(x_img, c_img)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * x_img.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data)
            total += labels.size(0)
            
            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Acc": f"{correct.double()/total:.4f}"})
            
        train_acc = correct.double() / total
        train_loss = running_loss / total
        
        # Validation loop
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for x_img, c_img, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
                x_img, c_img, labels = x_img.to(device), c_img.to(device), labels.to(device)
                
                outputs = model(x_img, c_img)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * x_img.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == labels.data)
                val_total += labels.size(0)
                
        val_acc = val_correct.double() / val_total
        val_loss = val_loss / val_total
        
        print(f"Epoch {epoch+1} - Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(WEIGHTS_DIR, f"{name.lower()}_best.pth")
            torch.save(model.state_dict(), save_path)
            print(f"⭐ Saved new best model to {save_path} (Val Acc: {best_val_acc:.4f})")

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"⚡ Using device: {device}")
    
    # Create datasets and robust dataloaders
    print("📦 Initializing datasets...")
    train_dataset = MultimodalPneumoniaDataset(XRAY_DIR, CT_DIR, split="train", transform=get_transforms(is_train=True))
    val_dataset = MultimodalPneumoniaDataset(XRAY_DIR, CT_DIR, split="val", transform=get_transforms(is_train=False))
    
    # Note: Use num_workers=0 on Windows to avoid multiprocess hangs easily
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True if torch.cuda.is_available() else False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True if torch.cuda.is_available() else False)
    
    print(f"✓ Train pairs: {len(train_dataset)}")
    print(f"✓ Val pairs: {len(val_dataset)}")
    
    models_to_train = {
        "MultimodalResNet": MultimodalResNet(pretrained=True),
        "MultimodalDenseNet": MultimodalDenseNet(pretrained=True),
        "MultimodalEfficientNet": MultimodalEfficientNet(pretrained=True)
    }
    
    for name, model in models_to_train.items():
        try:
            train_model(model, name, train_loader, val_loader, device)
        except Exception as e:
            print(f"❌ Error training {name}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
