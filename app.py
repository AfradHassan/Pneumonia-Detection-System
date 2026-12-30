import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError


# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="Pneumonia AI | X-ray Classifier",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 0%, rgba(29, 112, 190, .10), transparent 28rem),
            radial-gradient(circle at 95% 12%, rgba(20, 184, 166, .08), transparent 25rem),
            #f5f8fc;
    }

    [data-testid="stHeader"] { background: rgba(245, 248, 252, .82); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10243d 0%, #142f4d 100%);
    }
    [data-testid="stSidebar"] * { color: #edf5ff; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #d5e2f1; }

    .block-container {
        max-width: 1220px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 2.1rem 2.2rem;
        border-radius: 24px;
        color: white;
        background: linear-gradient(120deg, #102b49 0%, #155b83 58%, #0f8b8d 100%);
        box-shadow: 0 16px 38px rgba(16, 43, 73, .16);
        margin-bottom: 1.35rem;
    }
    .hero-kicker {
        color: #bde9f1;
        text-transform: uppercase;
        letter-spacing: .13em;
        font-size: .72rem;
        font-weight: 800;
        margin-bottom: .55rem;
    }
    .hero h1 {
        color: white;
        font-size: clamp(2rem, 4vw, 3.1rem);
        font-weight: 800;
        line-height: 1.08;
        margin: 0;
    }
    .hero p {
        color: #e1f1f7;
        font-size: 1.02rem;
        max-width: 720px;
        margin: .8rem 0 0 0;
    }
    .hero-chip {
        display: inline-block;
        margin-top: 1.15rem;
        padding: .38rem .75rem;
        border: 1px solid rgba(255,255,255,.28);
        background: rgba(255,255,255,.12);
        border-radius: 999px;
        color: white;
        font-size: .78rem;
        font-weight: 600;
    }

    .section-heading {
        color: #15324f;
        font-size: 1.23rem;
        font-weight: 800;
        margin: .3rem 0 .25rem 0;
    }
    .section-subtitle {
        color: #61748a;
        font-size: .91rem;
        margin-bottom: 1rem;
    }
    .soft-card {
        background: #ffffff;
        border: 1px solid #e2eaf2;
        border-radius: 18px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 5px 18px rgba(22, 49, 77, .045);
    }
    .result-normal {
        background: #eaf8f1;
        border: 1px solid #b9e7cf;
        border-radius: 18px;
        padding: 1.3rem 1.4rem;
    }
    .result-pneumonia {
        background: #fff3e9;
        border: 1px solid #ffd5b5;
        border-radius: 18px;
        padding: 1.3rem 1.4rem;
    }
    .result-label {
        color: #587086;
        text-transform: uppercase;
        letter-spacing: .1em;
        font-size: .72rem;
        font-weight: 800;
    }
    .result-value {
        color: #15324f;
        font-size: clamp(1.35rem, 3vw, 2rem);
        font-weight: 800;
        margin-top: .25rem;
    }
    .small-note {
        color: #65788d;
        font-size: .82rem;
    }
    div.stButton > button[kind="primary"] {
        border: 0;
        border-radius: 12px;
        min-height: 3rem;
        font-weight: 700;
        background: linear-gradient(100deg, #12618a, #078b8b);
        box-shadow: 0 7px 16px rgba(8, 111, 137, .18);
    }
    div.stButton > button[kind="primary"]:hover {
        border: 0;
        filter: brightness(1.06);
    }
    [data-testid="stFileUploader"] {
        background: #f8fbfe;
        border: 1.5px dashed #9eb8cb;
        border-radius: 16px;
        padding: .5rem;
    }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Model and class labels
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "pneumonia_detection_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
IMAGE_SIZE = (224, 224)


@st.cache_resource(show_spinner="Loading the trained AI model...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH.name}")
    return tf.keras.models.load_model(str(MODEL_PATH), compile=False)


@st.cache_data
def load_class_names():
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class mapping file not found: {CLASS_NAMES_PATH.name}"
        )
    with CLASS_NAMES_PATH.open("r", encoding="utf-8") as file:
        names = json.load(file)

    if not isinstance(names, list) or len(names) != 2:
        raise ValueError("class_names.json must contain exactly two class names.")
    return [str(name) for name in names]


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🫁 Pneumonia AI")
    st.markdown("**Chest X-ray classification**")
    st.markdown("---")

    st.markdown("### About this project")
    st.markdown(
        "A student research prototype using a "
        "**MobileNetV2 transfer-learning model** to classify "
        "uploaded chest X-ray images."
    )

    st.markdown("### Supported classes")
    st.markdown("- NORMAL")
    st.markdown("- VIRAL PNEUMONIA")

    st.markdown("---")
    st.markdown("### Model information")
    st.markdown(
        "- Input size: **224 × 224**\n"
        "- Architecture: **MobileNetV2**\n"
        "- Framework: **TensorFlow / Keras**"
    )
    st.markdown("---")
    st.caption("Academic project • Not a medical device")


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Deep learning · Image classification</div>
        <h1>Chest X-ray<br>Analysis Studio</h1>
        <p>
            Upload a chest X-ray image to explore the output of our
            MobileNetV2-based two-class research model.
        </p>
        <span class="hero-chip">NORMAL&nbsp;&nbsp;·&nbsp;&nbsp;VIRAL PNEUMONIA</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="soft-card" style="border-left: 4px solid #d18a26; margin-bottom: 1.25rem;">
        <strong style="color:#704a12;">Research-use notice</strong>
        <div class="small-note" style="margin-top:.25rem;">
            This tool is an educational prototype, not a clinically validated
            diagnostic system. Its output must not be used for diagnosis,
            treatment, or medical decision-making. Consult a qualified
            healthcare professional for medical concerns.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Main upload and preview area
# ---------------------------------------------------------
left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.markdown('<div class="section-heading">01 · Upload an X-ray</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Choose a JPG, JPEG, or PNG image from your device.</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Select chest X-ray image",
        type=["jpg", "jpeg", "png"],
        help="For this prototype, use a clear chest X-ray image.",
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        st.markdown(
            """
            <div class="soft-card" style="text-align:center; padding:2.2rem 1rem;">
                <div style="font-size:2.4rem;">🩻</div>
                <div style="font-weight:700; color:#24445f; margin-top:.5rem;">
                    Your image preview will appear here
                </div>
                <div class="small-note">Upload an image to continue</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        image = None
    else:
        try:
            image = ImageOps.exif_transpose(
                Image.open(uploaded_file)
            ).convert("RGB")
            st.image(
                image,
                caption=f"Uploaded image · {uploaded_file.name}",
                use_container_width=True,
            )
        except (UnidentifiedImageError, OSError, ValueError):
            image = None
            st.error("The selected file could not be opened as an image.")

with right:
    st.markdown('<div class="section-heading">02 · Run classification</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">The image is resized and passed to the saved model.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="soft-card">
            <div style="font-weight:700; color:#24445f;">How it works</div>
            <ol style="color:#61748a; padding-left:1.2rem; margin-bottom:.2rem;">
                <li>Upload a supported image.</li>
                <li>Preview the selected X-ray.</li>
                <li>Run the trained classification model.</li>
                <li>Review the two class scores.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    predict_clicked = st.button(
        "✨  Analyze X-ray image",
        type="primary",
        use_container_width=True,
        disabled=image is None,
    )

    st.caption("Image input is resized to 224 × 224 pixels before inference.")


# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------
if predict_clicked and image is not None:
    try:
        class_names = load_class_names()
        model = load_model()

        resized_image = image.resize(IMAGE_SIZE)
        image_array = np.asarray(resized_image, dtype=np.float32)
        image_batch = np.expand_dims(image_array, axis=0)

        with st.spinner("Running model inference..."):
            scores = np.asarray(
                model.predict(image_batch, verbose=0)[0],
                dtype=np.float32,
            )

        if scores.ndim != 1 or len(scores) != len(class_names):
            raise ValueError(
                "Model output does not match the two configured class names."
            )

        predicted_index = int(np.argmax(scores))
        predicted_class = class_names[predicted_index]
        score_percent = float(scores[predicted_index] * 100)
        is_normal = "normal" in predicted_class.lower()

        st.session_state["prediction_result"] = {
            "class_names": class_names,
            "scores": scores.tolist(),
            "predicted_class": predicted_class,
            "score_percent": score_percent,
            "is_normal": is_normal,
        }

    except Exception as error:
        st.error("The model could not complete the prediction.")
        st.exception(error)


# ---------------------------------------------------------
# Results
# ---------------------------------------------------------
result = st.session_state.get("prediction_result")

if result is not None:
    st.markdown("---")
    st.markdown('<div class="section-heading">03 · Classification result</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">These values show the model output for the uploaded image.</div>',
        unsafe_allow_html=True,
    )

    result_class = "result-normal" if result["is_normal"] else "result-pneumonia"
    result_icon = "✓" if result["is_normal"] else "!"
    result_cols = st.columns([1.35, 0.85], gap="large")

    with result_cols[0]:
        st.markdown(
            f"""
            <div class="{result_class}">
                <div class="result-label">Predicted dataset class</div>
                <div class="result-value">{result_icon}&nbsp; {result["predicted_class"]}</div>
                <div class="small-note" style="margin-top:.45rem;">
                    Highest model score among the two supported classes
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with result_cols[1]:
        st.metric(
            "Top model score",
            f'{result["score_percent"]:.2f}%',
            help="Softmax output score; not a calibrated clinical probability.",
        )

    st.markdown("#### Class score breakdown")
    score_cols = st.columns(len(result["class_names"]))
    for index, class_name in enumerate(result["class_names"]):
        value = float(result["scores"][index])
        with score_cols[index]:
            st.metric(class_name, f"{value * 100:.2f}%")
            st.progress(float(np.clip(value, 0.0, 1.0)))

    st.caption(
        "Scores are outputs of the trained classifier and may not be calibrated. "
        "They do not represent diagnostic certainty."
    )


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.markdown("---")
footer_left, footer_right = st.columns([2, 1])
with footer_left:
    st.markdown(
        "**Pneumonia Detection System**  \n"
        "<span class='small-note'>Student research project · MobileNetV2 · TensorFlow/Keras</span>",
        unsafe_allow_html=True,
    )
with footer_right:
    st.markdown(
        "<div style='text-align:right;' class='small-note'>"
        "Developed by Afrad Hassan &amp; Tanzin Hossain<br>"
        "East Delta University"
        "</div>",
        unsafe_allow_html=True,
    )
