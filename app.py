import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input, decode_predictions
import numpy as np
from PIL import Image
import pandas as pd

@st.cache_resource
def load_model():
    return ResNet50(weights='imagenet')

def predict_landmark(image, model):
    img = image.resize((224, 224))
    img = np.array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    
    predictions = model.predict(img)
    decoded = decode_predictions(predictions, top=5)[0]
    
    results = []
    for i, (imagenet_id, label, score) in enumerate(decoded):
        results.append({
            'Rank': i+1,
            'Label': label.replace('_', ' ').title(),
            'Confidence': f"{score:.2%}"
        })
    return results

st.set_page_config(page_title="Landmark Detection", layout="wide")
st.title("🗺️ Landmark Recognition")

st.sidebar.header("About")
st.sidebar.info("Upload an image to identify landmarks and objects using ResNet50 pre-trained on ImageNet.")

model = load_model()

uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])

if uploaded_file:
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Uploaded Image")
        st.image(image, use_column_width=True)
    
    with col2:
        st.subheader("Predictions")
        with st.spinner("Analyzing..."):
            results = predict_landmark(image, model)
            df = pd.DataFrame(results)
            st.dataframe(df, use_container_width=True)
            
            st.success(f"Top prediction: {results[0]['Label']} with {results[0]['Confidence']} confidence")
