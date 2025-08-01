import gradio as gr
import pickle
import numpy as np

# Load trained model
with open("purchase_model.pkl", "rb") as f:
    model = pickle.load(f)

# Define prediction function
def predict_purchase(age, salary):
    features = np.array([[age, salary]])
    prediction = model.predict(features)
    return "Purchased ✅" if prediction[0] == 1 else "Not Purchased ❌"

# Gradio interface
iface = gr.Interface(
    fn=predict_purchase,
    inputs=[
        gr.Slider(18, 60, step=1, label="Age"),
        gr.Number(label="Estimated Salary")
    ],
    outputs="text",
    title="Social Network Purchase Prediction",
    description="Enter age and estimated salary to predict whether the user will purchase or not."
)

iface.launch()
