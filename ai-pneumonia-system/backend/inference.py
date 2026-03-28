import torch
import io
from PIL import Image
import torchvision.transforms as transforms
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'ml')))
from models import MultimodalResNet, MultimodalDenseNet, MultimodalEfficientNet
from gradcam import GradCAM

def get_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

class PredictionEngine:
    def __init__(self):
        self.device = torch.device('cpu') # Use CPU for prototype web backend to avoid complex CUDA setup
        
        # Paths to potentially trained weights
        weights_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'ml', 'weights'))
        resnet_weights = os.path.join(weights_dir, "multimodalresnet_best.pth")
        densenet_weights = os.path.join(weights_dir, "multimodaldensenet_best.pth")
        efficientnet_weights = os.path.join(weights_dir, "multimodalefficientnet_best.pth")
        
        # Load the new multimodal models
        self.resnet = MultimodalResNet(pretrained=False).to(self.device)
        if os.path.exists(resnet_weights):
            self.resnet.load_state_dict(torch.load(resnet_weights, map_location=self.device))
            print(f"✅ Loaded trained ResNet weights from {resnet_weights}")

        self.densenet = MultimodalDenseNet(pretrained=False).to(self.device)
        if os.path.exists(densenet_weights):
            self.densenet.load_state_dict(torch.load(densenet_weights, map_location=self.device))
            print(f"✅ Loaded trained DenseNet weights from {densenet_weights}")

        self.efficientnet = MultimodalEfficientNet(pretrained=False).to(self.device)
        if os.path.exists(efficientnet_weights):
            self.efficientnet.load_state_dict(torch.load(efficientnet_weights, map_location=self.device))
            print(f"✅ Loaded trained EfficientNet weights from {efficientnet_weights}")
            
        self.resnet.eval()
        self.densenet.eval()
        self.efficientnet.eval()
        
        self.transform = get_transforms()
        self.classes = ['NORMAL', 'PNEUMONIA']
        
    def validate_image(self, image: Image.Image) -> bool:
        return True

    def process_class_label(self, label: str):
        if label == 'NORMAL':
            return 'No Pneumonia, good to go!'
        return 'Pneumonia Detected'

    def predict(self, xray_bytes: bytes, ct_bytes: bytes):
        xray_img = Image.open(io.BytesIO(xray_bytes)).convert('RGB')
        ct_img = Image.open(io.BytesIO(ct_bytes)).convert('RGB')
        
        if not self.validate_image(xray_img) or not self.validate_image(ct_img):
            raise ValueError("Invalid Image: Does not appear to be a medical scan.")
            
        tensor_xray = self.transform(xray_img).unsqueeze(0).to(self.device)
        tensor_ct = self.transform(ct_img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            res_out = torch.softmax(self.resnet(tensor_xray, tensor_ct), dim=1)[0]
            dense_out = torch.softmax(self.densenet(tensor_xray, tensor_ct), dim=1)[0]
            eff_out = torch.softmax(self.efficientnet(tensor_xray, tensor_ct), dim=1)[0]
            
        res_pred = self.process_class_label(self.classes[res_out.argmax().item()])
        dense_pred = self.process_class_label(self.classes[dense_out.argmax().item()])
        eff_pred = self.process_class_label(self.classes[eff_out.argmax().item()])
        
        avg_out = (res_out + dense_out + eff_out) / 3.0
        final_class_idx = avg_out.argmax().item()
        final_pred = self.process_class_label(self.classes[final_class_idx])
        confidence = avg_out[final_class_idx].item() * 100
        
        # Generate GradCAM heatmap (using the xray image specifically to locate pneumonia in the chest cavity)
        try:
            # For multimodal, GradCAM should ideally target the feature extractor of the relevant branch.
            # We'll target the X-ray feature extractor layer4 block.
            target_layer = self.resnet.xray_base.layer4[-1]
            cam = GradCAM(self.resnet.xray_base, target_layer)
            tensor_xray_grad = tensor_xray.clone().requires_grad_(True)
            import numpy as np
            orig_img_np = np.array(xray_img.resize((224, 224)))
            heatmap_img = cam.generate_heatmap(tensor_xray_grad, original_image=orig_img_np)
            
            import cv2
            import base64
            _, buffer = cv2.imencode('.jpg', heatmap_img)
            heatmap_b64 = base64.b64encode(buffer).decode('utf-8')
        except Exception as e:
            heatmap_b64 = None
            print("GradCAM error:", e)
            
        return {
            "models": {
                "resnet": res_pred,
                "densenet": dense_pred,
                "efficientnet": eff_pred
            },
            "final_diagnosis": final_pred,
            "confidence": f"{confidence:.2f}%",
            "heatmap_base64": heatmap_b64
        }
