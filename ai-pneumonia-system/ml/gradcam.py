import torch
import torch.nn.functional as F
import numpy as np
import cv2

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        target_layer.register_forward_hook(self.save_activation)
        # For PyTorch 1.8+, recommend register_full_backward_hook
        try:
            target_layer.register_full_backward_hook(self.save_gradient)
        except AttributeError:
            target_layer.register_backward_hook(self.save_gradient)
        
    def save_activation(self, module, input, output):
        self.activations = output
        
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def generate_heatmap(self, input_image, original_image=None):
        self.model.eval()
        output = self.model(input_image)
        pred_class = output.argmax(dim=1).item()
        
        self.model.zero_grad()
        output[0, pred_class].backward()
        
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        for i in range(self.activations.shape[1]):
            self.activations[:, i, :, :] *= pooled_gradients[i]
            
        heatmap = torch.mean(self.activations, dim=1).squeeze()
        heatmap = F.relu(heatmap)
        heatmap /= torch.max(heatmap)
        heatmap = heatmap.cpu().detach().numpy()
        
        heatmap = cv2.resize(heatmap, (224, 224))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        if original_image is not None:
            # Combine the heatmap with the original image
            superimposed_img = heatmap * 0.4 + original_image * 0.6
            return superimposed_img
        return heatmap
