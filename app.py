import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import os

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Rainfall Prediction",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

MODEL_PATH = "Final_Rainfall_CNN_Model.keras"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #071a3d 0%,
        #102b59 40%,
        #29245c 75%,
        #4a235f 100%
    );
    background-attachment: fixed;
    color: white;
}

/* Remove default header */
header[data-testid="stHeader"] {
    background: transparent;
}

/* Main content width */
.block-container {
    padding-top: 2rem;
    padding-bottom: 4rem;
    max-width: 1200px;
}

/* Navbar */
.navbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 20px 30px;
    border-radius: 18px;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
    backdrop-filter: blur(15px);
    margin-bottom: 45px;
}

.nav-logo {
    font-size: 25px;
    font-weight: 800;
    color: white;
    letter-spacing: 1px;
}

.nav-tagline {
    color: #cbd5ff;
    font-size: 14px;
}

/* Hero section */
.hero {
    text-align: center;
    padding: 35px 10px 45px 10px;
}

.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.2);
    color: #f3c8ff;
    padding: 9px 20px;
    border-radius: 30px;
    font-size: 14px;
    margin-bottom: 20px;
}

.hero h1 {
    font-size: 55px;
    font-weight: 850;
    color: white;
    margin-bottom: 15px;
}

.hero h1 span {
    background: linear-gradient(90deg, #64d8ff, #f4a4ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    font-size: 18px;
    color: #d5ddff;
    max-width: 650px;
    margin: auto;
    line-height: 1.7;
}

/* Section heading */
.section-heading {
    font-size: 32px;
    font-weight: 800;
    color: white;
    text-align: center;
    margin-top: 55px;
    margin-bottom: 12px;
}

.section-subtitle {
    text-align: center;
    color: #cbd5ff;
    font-size: 15px;
    margin-bottom: 30px;
}

/* Glass cards */
.glass-card {
    background: rgba(255,255,255,0.09);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 22px;
    padding: 28px;
    backdrop-filter: blur(15px);
    box-shadow: 0 12px 35px rgba(0,0,0,0.15);
    transition: all 0.3s ease;
    height: 100%;
}

.glass-card:hover {
    transform: translateY(-7px);
    background: rgba(255,255,255,0.14);
    box-shadow: 0 18px 40px rgba(0,0,0,0.25);
}

.card-icon {
    font-size: 38px;
    margin-bottom: 15px;
}

.card-title {
    color: #ffffff;
    font-size: 21px;
    font-weight: 750;
    margin-bottom: 12px;
}

.card-description {
    color: #d5ddff;
    font-size: 15px;
    line-height: 1.7;
}

/* Upload section */
.upload-card {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 25px;
    padding: 30px;
    box-shadow: 0 15px 40px rgba(0,0,0,0.18);
}

/* Streamlit uploader */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.06);
    border: 1px dashed rgba(190,190,255,0.5);
    border-radius: 15px;
    padding: 15px;
}

/* Buttons */
.stButton > button {
    width: 100%;
    border: none;
    border-radius: 13px;
    padding: 13px 20px;
    color: white;
    font-size: 17px;
    font-weight: 750;
    background: linear-gradient(90deg, #398cff, #bd65e9);
    transition: all 0.3s ease;
}

.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(130,100,255,0.4);
    color: white;
}

/* Prediction result */
.result-card {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 22px;
    padding: 30px;
    text-align: center;
    margin-top: 25px;
    animation: fadeIn 0.7s ease;
}

.result-title {
    color: white;
    font-size: 30px;
    font-weight: 850;
    margin-bottom: 12px;
}

.result-value {
    color: #dce5ff;
    font-size: 17px;
    margin-top: 10px;
}

/* About section */
.about-card {
    background: rgba(255,255,255,0.09);
    border: 1px solid rgba(255,255,255,0.17);
    border-radius: 22px;
    padding: 35px;
    text-align: center;
    margin-top: 20px;
}

.about-text {
    color: #dce5ff;
    font-size: 17px;
    line-height: 1.9;
    max-width: 850px;
    margin: auto;
}

/* Footer */
.footer {
    text-align: center;
    padding: 35px 10px 10px 10px;
    margin-top: 60px;
    border-top: 1px solid rgba(255,255,255,0.15);
    color: #cbd5ff;
    font-size: 14px;
}

.footer strong {
    color: white;
}

/* Animations */
@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(15px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Image */
[data-testid="stImage"] img {
    border-radius: 18px;
}

/* Mobile responsive */
@media (max-width: 700px) {
    .hero h1 {
        font-size: 37px;
    }

    .section-heading {
        font-size: 26px;
    }

    .navbar {
        flex-direction: column;
        gap: 8px;
        text-align: center;
    }

    .glass-card {
        margin-bottom: 15px;
    }
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# NAVIGATION BAR
# --------------------------------------------------

st.markdown("""
<div class="navbar">
    <div class="nav-logo">🌧️ RAINFALL</div>
    <div class="nav-tagline">Deep Learning Based Prediction</div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div style="text-align:center; padding:35px 10px 45px 10px;">
    <div style="
        display:inline-block;
        background:rgba(255,255,255,0.12);
        border:1px solid rgba(255,255,255,0.2);
        color:#f3c8ff;
        padding:9px 20px;
        border-radius:30px;
        margin-bottom:20px;">
        🌦️ Cloud Image Classification
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown(
    "<h1 style='text-align:center; color:white; font-size:55px;'>"
    "Rainfall <span style='color:#f4a4ff;'>Prediction</span></h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; color:#d5ddff; font-size:18px;'>"
    "Upload a cloud image and explore its rainfall classification "
    "using a Convolutional Neural Network."
    "</p>",
    unsafe_allow_html=True
)


# --------------------------------------------------
# PREDICTION SECTION
# --------------------------------------------------

st.markdown("""
""", unsafe_allow_html=True)


st.markdown('<div class="upload-card">', unsafe_allow_html=True)

st.markdown("### 📤 Upload an Image")

uploaded_file = st.file_uploader(
    "Choose a cloud image",
    type=["jpg", "jpeg", "png"],
    help="Upload an image in JPG, JPEG or PNG format."
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.markdown("### 🖼️ Uploaded Image")

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.image(
            image,
            caption="Your uploaded cloud image",
            use_container_width=True
        )

    with col2:
        st.markdown("""
        <div class="glass-card">
            <div class="card-title">Image Details</div>
            <div class="card-description">
                Your image has been uploaded successfully.
                <br><br>
                Supported format: JPG, JPEG, PNG
                <br><br>
                The image will be resized before prediction.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")


if st.button("🌧️ Predict Rainfall", use_container_width=True):

    if model is None:
        st.error(
            "Model file not found. Please place "
            "Final_Rainfall_CNN_Model.keras in the project folder."
        )

    else:
        with st.spinner("Analyzing cloud image..."):

            try:
                # Resize image
                processed_image = image.resize((150, 150))

                # Convert image to array
                image_array = np.array(
                    processed_image,
                    dtype=np.float32
                )

                # Add batch dimension
                image_array = np.expand_dims(image_array, axis=0)

                # Model prediction
                prediction = model.predict(image_array, verbose=0)

                # Extract probability
                rain_probability = float(
                    np.array(prediction).flatten()[0]
                )

                # Calculate probabilities
                rain_percentage = rain_probability * 100
                no_rain_percentage = (1 - rain_probability) * 100

                # Classification
                if rain_probability >= 0.5:
                    result = "Yes, Rain 🌧️"
                    confidence = rain_percentage
                else:
                    result = "No Rain ☀️"
                    confidence = no_rain_percentage

                # Display result
                st.markdown("---")

                st.markdown(
                    f"<h2 style='text-align:center; color:white;'>"
                    f"Prediction: {result}</h2>",
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"<h3 style='text-align:center; color:#dce5ff;'>"
                    f"Probability: {confidence:.2f}%</h3>",
                    unsafe_allow_html=True
                )

                st.progress(int(round(confidence)))

            except Exception as e:
                st.error(f"Prediction error: {e}")


# --------------------------------------------------
# HOW IT WORKS SECTION
# --------------------------------------------------

st.markdown("""
<div class="section-heading">⚙️ How It Works</div>

<div class="section-subtitle">
    Three simple steps to get your rainfall classification.
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="glass-card">
        <div class="card-icon">📤</div>
        <div class="card-title">Step 1: Upload</div>
        <div class="card-description">
            Upload a cloud image in JPG, JPEG or PNG format
            from your device.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="glass-card">
        <div class="card-icon">🔍</div>
        <div class="card-title">Step 2: Analyze</div>
        <div class="card-description">
            The uploaded image is resized and processed
            by our Convolutional Neural Network.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="glass-card">
        <div class="card-icon">🌧️</div>
        <div class="card-title">Step 3: Predict</div>
        <div class="card-description">
            The model classifies the cloud image into
            Rain and No Rain categories.
        </div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# ABOUT SECTION
# --------------------------------------------------

st.markdown("""
<div class="section-heading">💡 About The Project</div>

<div class="about-card">
    <div class="about-text">
        A deep learning-based project that uses
        Convolutional Neural Networks (CNNs) to
        classify cloud images into Rain and No Rain
        categories.
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    <strong>🌧️ Rainfall Prediction</strong>
    <br><br>
    Powered by Deep Learning
    <br>
    © 2026 Rainfall Prediction Project
</div>
""", unsafe_allow_html=True)
