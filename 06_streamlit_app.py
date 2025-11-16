import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

st.title("🦅 Aerial Object Classification (Bird vs Drone)")

uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
model_path = "models/placeholder_best_tl_model.h5"

if uploaded:
    img = Image.open(uploaded).convert('RGB')
    img_resized = img.resize((224,224))
    st.image(img_resized, caption="Uploaded Image", use_column_width=True)
    if os.path.exists(model_path):
        model = tf.keras.models.load_model(model_path)
        x = np.array(img_resized)/255.0
        pred = model.predict(np.expand_dims(x, axis=0))[0][0]
        label = "Drone" if pred > 0.5 else "Bird"
        st.write(f"Prediction: {label} (confidence: {pred:.3f})")
    else:
        st.warning("Model file not found. Place your trained model at 'models/placeholder_best_tl_model.h5'")
