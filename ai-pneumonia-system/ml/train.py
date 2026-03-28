import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import PneumoniaDataset, get_transforms
from models import PneumoniaResNet, PneumoniaDenseNet, PneumoniaEfficientNet
import argparse

def train_model(model, dataloaders, criterion, optimizer, num_epochs=10, device='cuda'):
    model = model.to(device)
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()
            
            running_loss = 0.0
            running_corrects = 0
            
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                        
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)
            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

    return model

import argparse
import kagglehub

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=None, help="Force local dataset directory")
    parser.add_argument('--model', type=str, choices=['resnet', 'densenet', 'efficientnet'], default='resnet')
    parser.add_argument('--epochs', type=int, default=10)
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    if args.data_dir:
        data_dir = args.data_dir
        print(f"Using local dataset at: {data_dir}")
    else:
        print("Downloading dataset from Kaggle. This may take a while for the first time...")
        # Download Chest X-ray dataset
        base_dir = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
        
        # Determine the actual nested structure
        if os.path.exists(os.path.join(base_dir, "chest_xray", "train")):
            data_dir = os.path.join(base_dir, "chest_xray")
        else:
            data_dir = base_dir

    train_dataset = PneumoniaDataset(os.path.join(data_dir, 'train'), transform=get_transforms(is_train=True))
    val_dataset = PneumoniaDataset(os.path.join(data_dir, 'val'), transform=get_transforms(is_train=False))
    
    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0),
        'val': DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    }
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    if args.model == 'resnet':
        model = PneumoniaResNet()
    elif args.model == 'densenet':
        model = PneumoniaDenseNet()
    else:
        model = PneumoniaEfficientNet()
        
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    trained_model = train_model(model, dataloaders, criterion, optimizer, num_epochs=args.epochs, device=device)
    torch.save(trained_model.state_dict(), f"best_{args.model}.pth")
    print(f"Saved {args.model} model")
