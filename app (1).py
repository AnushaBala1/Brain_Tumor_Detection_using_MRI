import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import cv2
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(page_title="🧠 Brain Tumor Detection & Explainability", layout="wide")
st.title("🧠 Brain Tumor Detection with Explainable AI (Grad-CAM)")
st.write("Upload an MRI scan to classify the tumor type and visualize model attention using Grad-CAM.")

@st.cache_resource
def load_classifier():
    model = load_model("tumor_classifier_best.keras")
    return model

classifier = load_classifier()

class_labels = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

def preprocess_image(img, target_size=(224, 224)):
    """Resize and normalize the image."""
    img = img.resize(target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

def get_gradcam_heatmap(model, img_array, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) == 0:
        return np.zeros_like(heatmap)
    heatmap /= np.max(heatmap)
    return heatmap

def overlay_heatmap(heatmap, original_image, alpha=0.4):
    """Overlay Grad-CAM heatmap on original image."""
    heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original_image, 1 - alpha, heatmap, alpha, 0)
    return overlay

uploaded_file = st.file_uploader("📤 Upload MRI Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original MRI Image")
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, use_column_width=True)

        img_preprocessed = preprocess_image(img)
        prediction = classifier.predict(img_preprocessed)
        predicted_class = class_labels[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        st.markdown(f"### 🩸 Predicted Tumor Type: **{predicted_class}**")
        st.markdown(f"**Confidence:** {confidence:.2f}%")

    with col2:
        st.subheader("Explainability (Grad-CAM Visualization)")

        last_conv_layer = "block5_conv3" 
        heatmap = get_gradcam_heatmap(classifier, img_preprocessed, last_conv_layer)

        img_np = np.array(img)
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        overlay = overlay_heatmap(heatmap, img_np)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        st.image(overlay_rgb, caption="Model Attention (Grad-CAM Heatmap)", use_column_width=True)

        st.markdown("""
        🔍 **Interpretation:**  
        - The red/yellow regions indicate where the model focused while classifying.  
        - These areas most influenced the model’s tumor type decision.
        """)

st.markdown("---")
