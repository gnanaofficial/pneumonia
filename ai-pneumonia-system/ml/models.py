import torch
import torch.nn as nn
from torchvision import models

class MultimodalResNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.xray_base = models.resnet50(weights=weights)
        self.xray_base.fc = nn.Identity() # Remove final fc
        
        self.ct_base = models.resnet50(weights=weights)
        self.ct_base.fc = nn.Identity()
        
        # ResNet50 fc.in_features is 2048. Concatenated = 4096.
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(4096),
            nn.Dropout(0.5),
            nn.Linear(4096, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, xray, ct):
        f_xray = self.xray_base(xray)
        f_ct = self.ct_base(ct)
        features = torch.cat([f_xray, f_ct], dim=1)
        return self.classifier(features)

class MultimodalDenseNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        self.xray_base = models.densenet121(weights=weights)
        in_features = self.xray_base.classifier.in_features # 1024
        self.xray_base.classifier = nn.Identity()
        
        self.ct_base = models.densenet121(weights=weights)
        self.ct_base.classifier = nn.Identity()
        
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(in_features * 2),
            nn.Dropout(0.5),
            nn.Linear(in_features * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, xray, ct):
        f_xray = self.xray_base(xray)
        f_ct = self.ct_base(ct)
        features = torch.cat([f_xray, f_ct], dim=1)
        return self.classifier(features)

class MultimodalEfficientNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.xray_base = models.efficientnet_b0(weights=weights)
        in_features = self.xray_base.classifier[1].in_features # 1280
        self.xray_base.classifier = nn.Identity()
        
        self.ct_base = models.efficientnet_b0(weights=weights)
        self.ct_base.classifier = nn.Identity()
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, xray, ct):
        f_xray = self.xray_base(xray)
        f_ct = self.ct_base(ct)
        features = torch.cat([f_xray, f_ct], dim=1)
        return self.classifier(features)
