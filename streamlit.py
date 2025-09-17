import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
from torchvision.models import mobilenet_v3_large
from classifier_heads import classifier_head_batchnorm

class BatchNormClassifier(nn.Module):
    """Architecture 1: BatchNorm + Dropout + Dense Layer"""
    def __init__(self, num_classes):
        super(BatchNormClassifier, self).__init__()
        # Load pre-trained MobileNetV3 Large backbone
        self.backbone = mobilenet_v3_large(pretrained=True)
        feature_dim = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Identity() 
        self.classifier = classifier_head_batchnorm(feature_dim, num_classes)
    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)

# --- Model and Class Names Loading ---
@st.cache_resource
def load_model_and_classes(model_path):
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    model_class = checkpoint['model_class']
    num_classes = checkpoint['num_classes']
    class_names = checkpoint['class_names']
    model = model_class(num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, class_names

def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

def predict(model, class_names, image):
    input_tensor = preprocess_image(image)
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)[0]
        confidence, predicted = torch.max(probabilities, 0)
        predicted_class = class_names[predicted.item()]
    return predicted_class, confidence.item(), probabilities

# --- Streamlit UI ---
st.title("Cashew Type Classifier (BatchNorm Model)")
st.write("Upload an image of a cashew to predict its type.")

model_path = "model_batchnorm_classifier.pth"
if not os.path.exists(model_path):
    st.error(f"Model file not found: {model_path}")
    st.stop()

model, class_names = load_model_and_classes(model_path)

uploaded_file = st.file_uploader("Choose a cashew image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)
    st.write("\nPredicting...")
    predicted_class, confidence, probabilities = predict(model, class_names, image)
    st.success(f"Predicted Cashew Type: {predicted_class}")
    st.write(f"Confidence: {confidence:.2%}")

    # Show top 3 predictions
    top3_indices = torch.topk(probabilities, 3).indices.tolist()
    st.write("Top 3 Predictions:")
    for i, idx in enumerate(top3_indices):
        st.write(f"{i+1}. {class_names[idx]}: {probabilities[idx].item():.2%}")
