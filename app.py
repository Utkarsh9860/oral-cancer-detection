
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2

from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Oral Cancer Detection",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 AI-Based Oral Cancer Detection")
st.write(
    "Upload an oral image to obtain a model prediction "
    "and Grad-CAM visualization."
)

st.warning(
    "Academic research prototype only. "
    "This application is not a medical diagnostic tool."
)

# -----------------------------
# LOAD TRAINED MODEL
# -----------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "oral_cancer_final.keras",
        compile=False
    )

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# Find MobileNetV2 feature extractor
base_model = next(
    layer for layer in model.layers
    if isinstance(layer, tf.keras.Model)
    and "mobilenet" in layer.name.lower()
)

# Create Grad-CAM model
grad_model = tf.keras.Model(
    inputs=model.inputs,
    outputs=[base_model.output, model.output]
)

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------

def predict_image(image):

    original = np.array(image.convert("RGB"))

    resized = cv2.resize(original, (224, 224))

    processed = preprocess_input(
        resized.astype(np.float32)
    )

    input_image = np.expand_dims(processed, axis=0)

    # Prediction
    cancer_score = float(
        model.predict(input_image, verbose=0)[0][0]
    )

    non_cancer_score = 1.0 - cancer_score

    if cancer_score >= 0.5:
        result = "Cancer"
        confidence = cancer_score
        class_score_index = 0
    else:
        result = "Non-Cancer"
        confidence = non_cancer_score
        class_score_index = 1

    # Grad-CAM
    with tf.GradientTape() as tape:

        feature_maps, predictions = grad_model(
            input_image,
            training=False
        )

        if class_score_index == 0:
            score = predictions[:, 0]
        else:
            score = 1.0 - predictions[:, 0]

    gradients = tape.gradient(score, feature_maps)

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    feature_maps = feature_maps[0]

    heatmap = tf.reduce_sum(
        feature_maps * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    heatmap = heatmap.numpy()

    # Create visualization
    heatmap_resized = cv2.resize(
        heatmap,
        (original.shape[1], original.shape[0])
    )

    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    heatmap_color = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    heatmap_color = cv2.cvtColor(
        heatmap_color,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original, 0.6,
        heatmap_color, 0.4,
        0
    )

    return (
        result,
        confidence,
        original,
        heatmap_color,
        overlay,
        cancer_score,
        non_cancer_score
    )


# -----------------------------
# IMAGE UPLOAD
# -----------------------------

uploaded_file = st.file_uploader(
    "Upload Oral Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.subheader("Uploaded Image")
    st.image(image, width="stretch")

    if st.button("Analyze Image", type="primary"):

        with st.spinner("Analyzing image..."):

            try:
                (
                    result,
                    confidence,
                    original,
                    heatmap,
                    overlay,
                    cancer_score,
                    non_cancer_score
                ) = predict_image(image)

                st.divider()

                st.subheader("Prediction Result")

                st.write(f"### {result}")

                st.metric(
                    "Model Score",
                    f"{confidence * 100:.2f}%"
                )

                st.write("Class scores")

                st.write(
                    f"Cancer: {cancer_score * 100:.2f}%"
                )

                st.progress(cancer_score)

                st.write(
                    f"Non-Cancer: {non_cancer_score * 100:.2f}%"
                )

                st.progress(non_cancer_score)

                st.divider()

                st.subheader("Grad-CAM Visualization")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.image(
                        original,
                        caption="Original Image",
                        width="stretch"
                    )

                with col2:
                    st.image(
                        heatmap,
                        caption="Grad-CAM Heatmap",
                        width="stretch"
                    )

                with col3:
                    st.image(
                        overlay,
                        caption="Grad-CAM Overlay",
                        width="stretch"
                    )

                st.caption(
                    "Grad-CAM highlights image regions influencing "
                    "the model's selected prediction. It does not "
                    "confirm the presence or absence of cancer."
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")

st.divider()

st.caption(
    "Developed using TensorFlow, MobileNetV2, "
    "Streamlit and Grad-CAM."
)
