import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input, decode_predictions
import numpy as np
import cv2
from PIL import Image
import argparse

def load_image(image_path):
    img = Image.open(image_path)
    img = img.resize((224, 224))
    img = np.array(img)
    return img

def predict_landmark(image_path, model):
    img = load_image(image_path)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    
    predictions = model.predict(img)
    decoded = decode_predictions(predictions, top=1)[0][0]
    
    return decoded[1], decoded[2]

print("[INFO] Loading landmark detection model...")
model = ResNet50(weights='imagenet')

ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", required=True, help="path to input image")
args = vars(ap.parse_args())

print("[INFO] Detecting landmark...")
landmark_id, confidence = predict_landmark(args["image"], model)

print(f"Prediction: {landmark_id.replace('_', ' ').title()}")
print(f"Confidence: {confidence:.2%}")

img = cv2.imread(args["image"])
cv2.putText(img, f"{landmark_id.replace('_', ' ')}: {confidence:.2%}", (10, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
cv2.imshow("Landmark Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
