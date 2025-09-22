import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
from torchvision.models import mobilenet_v3_large
from classifier_heads import classifier_head_batchnorm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Inject CSS to hide Streamlit footer and warning/alert boxes
_hide_streamlit_style = """
<style>
/* Hide Streamlit footer (top-right/bottom-right "Created by / Made with Streamlit") */
footer {visibility: hidden !important;}
/* Hide Streamlit alert/warning/error boxes rendered in the page */
div[role="alert"], .stAlert, .stWarning, .stException, .css-1b0w7o2 {display: none !important;}
/* Hide Streamlit "Made with Streamlit" link if present */
a[href^="https://streamlit.io"] {display: none !important;}
</style>
"""
st.markdown(_hide_streamlit_style, unsafe_allow_html=True)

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
    """
    Load a checkpoint robustly:
      - Try the safe weights-only load first.
      - If it fails due to custom classes, attempt to allowlist the local BatchNormClassifier.
      - If still failing, fall back to full unpickling (weights_only=False) but only log the event.
    """
    checkpoint = None

    # 1) Try the default safe weights-only load
    try:
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=True)
    except Exception as e:
        logger.info("weights-only load failed, attempting allowlist or fallback: %s", e)
        # 2) Try to allowlist the local class. Use add_safe_globals if available,
        #    and also try the safe_globals context manager for compatibility.
        try:
            # Prefer persistent allowlist if available
            if hasattr(torch.serialization, "add_safe_globals"):
                try:
                    torch.serialization.add_safe_globals([BatchNormClassifier])
                except Exception:
                    # ignore if adding fails for any reason
                    pass

            # Try a second weights-only load now that we've attempted to allowlist
            try:
                checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=True)
            except Exception:
                # If a context manager API exists, try it as well (some PyTorch versions)
                safe_ctx = getattr(torch.serialization, "safe_globals", None)
                if safe_ctx is not None:
                    try:
                        with safe_ctx([BatchNormClassifier]):
                            checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=True)
                    except Exception as e2:
                        logger.info("weights-only load with safe_globals failed: %s", e2)
                        checkpoint = None
                else:
                    checkpoint = None
        except Exception as e3:
            logger.info("allowlist attempt failed: %s", e3)
            checkpoint = None

    # 3) Final fallback: full unpickling (may execute arbitrary code) — log only
    if checkpoint is None:
        logger.warning(
            "Checkpoint requires full unpickling. Re-loading with weights_only=False — ensure you trust the file source."
        )
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)

    # Extract metadata
    model_class = checkpoint.get('model_class') if isinstance(checkpoint, dict) else None
    num_classes = checkpoint.get('num_classes') if isinstance(checkpoint, dict) else None
    class_names = checkpoint.get('class_names') if isinstance(checkpoint, dict) else None

    # Determine state dict or full model
    state_dict = None
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get('model_state_dict') or checkpoint.get('state_dict')

    # Resolve model class to an actual callable
    if isinstance(model_class, str):
        # Map known saved class names to local classes
        if model_class.endswith('BatchNormClassifier') or model_class == 'BatchNormClassifier':
            model_cls = BatchNormClassifier
        else:
            logger.warning("Unknown saved model_class '%s', defaulting to BatchNormClassifier.", model_class)
            model_cls = BatchNormClassifier
    elif callable(model_class):
        model_cls = model_class
    else:
        # No model_class saved; assume BatchNormClassifier
        model_cls = BatchNormClassifier

    # Instantiate or recover model
    model = None
    if state_dict is not None:
        if num_classes is None:
            # Try infer num_classes from state_dict classifier weight shape
            try:
                for k, v in state_dict.items():
                    if k.endswith('.weight') and getattr(v, "ndim", None) == 2:
                        out_features = v.shape[0]
                        num_classes = out_features
                        break
            except Exception:
                pass
        if num_classes is None:
            num_classes = 2  # safe default
        model = model_cls(num_classes)
        model.load_state_dict(state_dict)
    else:
        # checkpoint may itself be a full model object
        if isinstance(checkpoint, nn.Module):
            model = checkpoint
        elif isinstance(checkpoint, dict) and isinstance(checkpoint.get('model'), nn.Module):
            model = checkpoint['model']
        else:
            # As last resort instantiate model_cls with num_classes (default to 2)
            if num_classes is None:
                num_classes = 2
            model = model_cls(num_classes)
            # If there are weights elsewhere, try loading them
            if isinstance(checkpoint, dict):
                sd = checkpoint.get('state_dict') or checkpoint.get('model_state_dict')
                if sd:
                    model.load_state_dict(sd)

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
        predicted_class = class_names[predicted.item()] if class_names else str(predicted.item())
    return predicted_class, confidence.item(), probabilities

# --- Streamlit UI ---
st.title("Cashew Type Classifier (BatchNorm Model)")
st.write("Upload an image of a cashew to predict its type.")

model_path = "model_batchnorm_classifier.pth"
if not os.path.exists(model_path):
    st.error(f"Model file not found: {model_path}")
    st.stop()

# Wrap load in try/except to avoid Streamlit showing internal error tracebacks
try:
    model, class_names = load_model_and_classes(model_path)
except Exception as e:
    logger.exception("Failed to load model: %s", e)
    st.error("Failed to load model.")
    st.stop()

uploaded_file = st.file_uploader("Choose a cashew image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)
    st.write("\nPredicting...")
    predicted_class, confidence, probabilities = predict(model, class_names, image)
    st.success(f"Predicted Cashew Type: {predicted_class}")
    st.write(f"Confidence: {confidence:.2%}")

    # Show top 3 predictions
    top3_indices = torch.topk(probabilities, 3).indices.tolist()
    st.write("Top 3 Predictions:")
    for i, idx in enumerate(top3_indices):
        label = class_names[idx] if class_names else str(idx)
        st.write(f"{i+1}. {label}: {probabilities[idx].item():.2%}")
    
    # Clear uploader from Streamlit session state and free resources so the upload does not persist in the UI
    try:
        if "cashew_upload" in st.session_state:
            del st.session_state["cashew_upload"]
    except Exception:
        pass
    try:
        if hasattr(uploaded_file, "close"):
            uploaded_file.close()
    except Exception:
        pass
    import gc
    gc.collect()
    # Optionally force a rerun to immediately remove the uploader UI:
    # st.experimental_rerun()