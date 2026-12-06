
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Pneumonia Detection System",
    page_icon="🫁",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "pneumonia_detection_model.keras"
    )

model = load_model()

# Load class names
with open("class_names.json", "r") as f:
    CLASS_NAMES = json.load(f)

# Application heading
st.title("🫁 Pneumonia Detection System")

st.markdown(
    "### Deep Learning Based Chest X-Ray Classification"
)

st.info(
    "This application is an academic research prototype. "
    "It is not intended for clinical diagnosis."
)

st.divider()

# Upload image
uploaded_file = st.file_uploader(
    "Upload a Chest X-Ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Chest X-Ray",
        use_container_width=True
    )

    if st.button("Predict", type="primary"):

        with st.spinner("Analyzing image..."):

            resized_image = image.resize((224, 224))

            image_array = np.array(
                resized_image,
                dtype=np.float32
            )

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            prediction = model.predict(
                image_array,
                verbose=0
            )[0]

            predicted_index = int(np.argmax(prediction))

            predicted_class = CLASS_NAMES[predicted_index]

            confidence = float(
                prediction[predicted_index] * 100
            )

        st.divider()

        st.subheader("Prediction Result")

        if predicted_index == 0:
            st.success("Predicted Class: NORMAL")
        else:
            st.warning(
                "Predicted Class: VIRAL PNEUMONIA"
            )

        st.metric(
            "Confidence Score",
            f"{confidence:.2f}%"
        )

        st.subheader("Class Probabilities")

        for i, name in enumerate(CLASS_NAMES):

            probability = float(prediction[i])

            st.write(
                f"{name}: {probability * 100:.2f}%"
            )

            st.progress(probability)

        st.caption(
            "Experimental model output only. "
            "Do not use this result for medical decisions."
        )

st.divider()

st.caption("Pneumonia Detection System | Student Research Project | Developed by Afrad Hassan & Tanzim Hossain | East Delta University")
