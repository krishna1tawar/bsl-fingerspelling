# BSL Fingerspelling – Hand Gesture Recognition (MediaPipe + TensorFlow)

This project trains a TensorFlow **Sequential** model on landmark features to recognize **hand gestures** captured from a webcam using **MediaPipe Hands** and **OpenCV**. After training, the model is saved as `bsl_fingerspelling_model.h5` and used for **real‑time prediction** from the camera.

## ✨ What’s inside
- Feature extraction from MediaPipe Hands landmarks
- Train/validation split (`train_test_split`) and model training (`model.fit`)
- Saved Keras model: `bsl_fingerspelling_model.h5`
- Live inference with `cv2.VideoCapture(0)` and MediaPipe

## 🛠 Tech Stack
- Python 3.x
- TensorFlow / Keras (Sequential API)
- MediaPipe (Hands)
- OpenCV (cv2)
- NumPy, scikit-learn
- Matplotlib (optional for plots)

## 📁 Suggested Folder Structure
```
bsl-fingerspelling/
├─ notebook.ipynb
├─ models/
│  └─ bsl_fingerspelling_model.h5
├─ utils/
│  └─ (optional helper scripts)
├─ requirements.txt
└─ README.md
```

> Tip: keep large raw datasets out of Git (or add them to `.gitignore`).

## ▶️ How to run locally

1) **Create env & install dependencies**
```bash
pip install -r requirements.txt
```
2) **Train the model (in the notebook)**  
   Open Jupyter, run the cells that train and save:
```python
model.save("models/bsl_fingerspelling_model.h5")
```
3) **Run live inference** (from a Python script or last cells in the notebook)  
Make sure your webcam works and MediaPipe can access it:
```python
cap = cv2.VideoCapture(0)
# ... preprocess landmarks -> model.predict(...) ...
```

## 🚀 (Optional) Streamlit demo
Create an `app.py` that loads the saved model and shows predictions.  
Deploy easily on **Hugging Face Spaces** (Streamlit SDK).

## 📄 License
Educational use. Modify as you wish.
