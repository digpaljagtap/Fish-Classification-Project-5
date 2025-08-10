import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# -------------------------------
# Load the saved model
# -------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_transfer_model.h5")  # Update if needed

model = load_model()

# Class labels 
class_labels = [
    "animal fish",
    "animal fish bass",
    "fish sea_food black_sea_sprat",
    "fish sea_food gilt_head_bream",
    "fish sea_food hourse_mackerel",
    "fish sea_food red_mullet",
    "fish sea_food red_sea_bream",
    "fish sea_food sea_bass",
    "fish sea_food shrimp",
    "fish sea_food striped_red_mullet",
    "fish sea_food trout"
]


# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Fish Classifier", page_icon="🐟")
st.title("🐟 Fish Species Classifier")
st.write("Upload an image of a fish, and the model will predict its category with confidence score.")

# File uploader
uploaded_file = st.file_uploader("Upload a fish image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)

    # Preprocess the image
    img = image.load_img(uploaded_file, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Rescale

    # Prediction
    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence_score = predictions[0][predicted_class_index] * 100

    # Ensure same length
    if len(class_labels) != predictions.shape[1]:
        st.error(f"Mismatch: {len(class_labels)} labels vs {predictions.shape[1]} model outputs.")
    else:
        # Show only predicted result
        st.subheader(f"Predicted Category: **{class_labels[predicted_class_index]}**")
        st.write(f"Confidence Score: **{confidence_score:.2f}%**")
