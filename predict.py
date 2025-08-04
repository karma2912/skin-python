# predict.py
"""
Prediction script for the HAM10000 Skin Cancer Classification model.
- Loads the trained EnhancedModel.
- Uses the correct albumentations transforms for prediction.
- Predicts the class for a single image ('test.png').
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import numpy as np

# --- CONFIGURATION ---
# Path to the trained model weights
MODEL_PATH = os.path.join('model', 'skin-model.pth')
# Path to the image you want to test
IMAGE_PATH = 'test.jpg'

# These must match the settings used during training
MODEL_NAME = 'tf_efficientnet_b3_ns'
IMG_SIZE = 256
NUM_CLASSES = 7
DROPOUT_RATE = 0.4

# The 7 classes in alphabetical order, as used in training
CLASS_NAMES = [
    'akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'
]

# Set the device to use for prediction
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. MODEL DEFINITION ---
# The exact same EnhancedModel class from your training script is required here
# to correctly load the model architecture.
class EnhancedModel(nn.Module):
    """Enhanced model with better regularization and multi-scale features."""
    def __init__(self, model_name, num_classes, dropout_rate=0.3):
        super(EnhancedModel, self).__init__()
        self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0, global_pool='')

        # Get feature dimension dynamically
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            feature_dim = features.shape[1]

        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.global_max_pool = nn.AdaptiveMaxPool2d(1)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(feature_dim, feature_dim // 2),
            nn.BatchNorm1d(feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.25),
            nn.Linear(feature_dim // 2, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        avg_pool = self.global_avg_pool(features).flatten(1)
        max_pool = self.global_max_pool(features).flatten(1)
        combined = torch.cat([avg_pool, max_pool], dim=1)
        return self.classifier(combined)


# --- 2. IMAGE TRANSFORMS ---
# The exact same validation transforms from your training script.
def get_validation_transforms(img_size):
    """Get validation transforms using albumentations."""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


# --- 3. PREDICTION FUNCTION ---
def predict(image_path, model, device):
    """
    Loads an image, preprocesses it, and returns the model's prediction.
    """
    # Load the image and convert to RGB
    image = Image.open(image_path).convert('RGB')
    # Convert PIL image to numpy array for albumentations
    image_np = np.array(image)

    # Get the validation transformations
    val_transform = get_validation_transforms(IMG_SIZE)
    # Apply the transformations
    transformed = val_transform(image=image_np)
    image_tensor = transformed['image']

    # Add a batch dimension and move the tensor to the correct device
    image_tensor = image_tensor.unsqueeze(0).to(device)

    # Set the model to evaluation mode and perform prediction
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        # Apply softmax to get probabilities
        probabilities = F.softmax(outputs, dim=1)
        # Get the top prediction
        top_prob, top_idx = torch.max(probabilities, 1)

    # Extract results
    predicted_class = CLASS_NAMES[top_idx.item()]
    confidence = top_prob.item()
    all_probs = probabilities.cpu().numpy()[0]

    return predicted_class, confidence, all_probs


# --- 4. MAIN EXECUTION BLOCK ---
if __name__ == "__main__":
    # Check if the model file and image file exist
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at {MODEL_PATH}")
        exit()
    if not os.path.exists(IMAGE_PATH):
        print(f"Error: Test image not found at {IMAGE_PATH}")
        exit()

    # Load the trained model
    print(f"Loading model from {MODEL_PATH}...")
    # Initialize the model structure
    model = EnhancedModel(
        model_name=MODEL_NAME,
        num_classes=NUM_CLASSES,
        dropout_rate=DROPOUT_RATE
    )
    # Load the saved weights
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    # Move model to the appropriate device
    model.to(device)
    print("Model loaded successfully.")

    # Make a prediction
    print(f"\nMaking prediction for {IMAGE_PATH}...")
    predicted_label, confidence_score, all_probabilities = predict(IMAGE_PATH, model, device)

    # Display the results
    print("\n" + "="*30)
    print("      PREDICTION RESULTS")
    print("="*30)
    print(f"-> Most Likely Class: {predicted_label.upper()}")
    print(f"-> Confidence Score:  {confidence_score:.4f} ({confidence_score*100:.2f}%)")
    print("-" * 30)
    print("Full Class Probabilities:")
    for i, prob in enumerate(all_probabilities):
        print(f"  - {CLASS_NAMES[i]:<6}: {prob:.4f} ({prob*100:.2f}%)")
    print("="*30)