
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="LeafCare AI",
    page_icon="🌿",
    layout="wide"
)

# Disease information
DISEASE_INFO = {
    "Tomato___Early_blight": {
        "name": "Early Blight",
        "description": "Early Blight is a fungal disease that causes dark brown spots with circular rings on tomato leaves.",
        "advice": "Remove affected leaves and maintain proper spacing between plants."
    },
    "Tomato___Late_blight": {
        "name": "Late Blight",
        "description": "Late Blight is a serious disease that causes dark, water-soaked patches on tomato leaves.",
        "advice": "Remove infected plant material and avoid overhead watering."
    },
    "Tomato___healthy": {
        "name": "Healthy Leaf",
        "description": "No signs of Early Blight or Late Blight were detected in this image.",
        "advice": "Continue regular plant care and monitoring."
    }
}

CLASS_NAMES = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy"
]

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "model/tomato_disease_model.keras"
    )

model = load_model()


# Custom CSS
st.markdown("""
<style>

/* Main application background and text */
.stApp {
    background-color: #F4F8F1;
    color: #24382A;
}

/* Main content */
[data-testid="stAppViewContainer"] {
    background-color: #F4F8F1;
}

[data-testid="stHeader"] {
    background-color: transparent;
}

/* Headings */
h1, h2, h3, h4 {
    color: #245B38 !important;
    font-weight: 700 !important;
}

/* Normal text */
p, span, label, li, div {
    color: #344B39;
}

/* Main title */
.main-title {
    color: #1E5631 !important;
    font-size: 44px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 5px;
}

/* Subtitle */
.subtitle {
    color: #526B58 !important;
    text-align: center;
    font-size: 17px;
    margin-bottom: 30px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border: 1px solid #D5E4D3;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stFileUploaderDropzone"] {
    background-color: #F7FBF5 !important;
    border: 1px dashed #B8D0B7 !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background-color: #E8F1E5 !important;
    color: #245B38 !important;
    border: 1px solid #B8D0B7 !important;
}

[data-testid="stFileUploader"] * {
    color: #344B39 !important;
}

/* Result card */
.result-card {
    background-color: #FFFFFF;
    padding: 28px;
    border-radius: 16px;
    border: 1px solid #DCE9DC;
    margin-top: 20px;
}

.result-card h2 {
    color: #245B38 !important;
}

.result-card h3 {
    color: #347C4B !important;
}

.result-card p,
.result-card b {
    color: #344B39 !important;
}

/* Buttons */
.stButton button {
    background-color: #347C4B !important;
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    padding: 12px 24px;
    font-weight: 600;
}

.stButton button:hover {
    background-color: #245B38 !important;
    color: #FFFFFF !important;
}

/* Information messages */
[data-testid="stAlert"] {
    background: #EAF4E7 !important;
    border: 1px solid #C9DEC5 !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] * {
    background: transparent !important;
    color: #245B38 !important;
}

/* Footer */
.footer {
    color: #657B69 !important;
    text-align: center;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="main-title">🌿 LeafCare AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Tomato Leaf Disease Detection Using CNN</div>',
    unsafe_allow_html=True
)

st.divider()

# Introduction
st.subheader("Welcome to LeafCare AI")

st.write(
    "Upload a tomato leaf image to check whether it is "
    "Healthy, affected by Early Blight, or affected by Late Blight."
)

# Upload section
st.subheader("Upload Tomato Leaf Image")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Tomato Leaf",
            use_container_width=True
        )

    with col2:
        st.write("### Image Details")
        st.write(f"Image size: {image.size[0]} × {image.size[1]} pixels")
        st.write("Image uploaded successfully.")

        if st.button("Analyze Leaf", use_container_width=True):

            # Prepare image
            resized_image = image.resize((128, 128))
            image_array = np.array(resized_image)
            image_array = np.expand_dims(image_array, axis=0)

            # Prediction
            with st.spinner("Analyzing leaf image..."):
                predictions = model.predict(
                    image_array,
                    verbose=0
                )

            predicted_index = int(np.argmax(predictions[0]))
            confidence = float(predictions[0][predicted_index]) * 100

            predicted_class = CLASS_NAMES[predicted_index]
            result = DISEASE_INFO[predicted_class]

            # Display result
            st.divider()
            st.subheader("Analysis Result")

            st.markdown(
                f"""
                <div class="result-card">
                    <h2 style="color:#245b38;">
                        {result['name']}
                    </h2>
                    <h3 style="color:#347c4b;">
                        Confidence: {confidence:.2f}%
                    </h3>
                    <p>{result['description']}</p>
                    <hr>
                    <b>Suggested Care:</b>
                    <p>{result['advice']}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.caption(
                "Educational prototype only. This prediction is not "
                "a professional agricultural diagnosis."
            )

else:
    st.info("Please upload a tomato leaf image to begin.")

# Footer
st.divider()

st.markdown(
    "<center>LeafCare AI | CNN-Based Plant Disease Classification</center>",
    unsafe_allow_html=True
)
