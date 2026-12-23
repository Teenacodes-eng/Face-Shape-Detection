
# ✨ Face Shape Detection App

An AI-based Face Shape Detection web application built using Python, Streamlit, OpenCV and MediaPipe.

## 📌 About the Project

Face Shape Detection App analyzes facial landmarks from uploaded camera photos and estimates the user's face shape.

It helps users identify their approximate face shape based on facial proportions.

## 🚀 Features

- 📸 Capture face photos using the camera.
- 🔍 Detect facial landmarks using MediaPipe.
- 💜 Estimate face shape.
- 📊 Display facial measurements.
- 🖼️ Show face landmark previews.
- 📈 Compare results from three photos.
- 🎨 User-friendly and attractive interface.

## 🛠️ Technologies Used

- Python
- Streamlit
- OpenCV
- MediaPipe
- NumPy
- Pillow

## 📂 Project Structure

Face-Shape-Detection/
│
├── Face_app.py
├── requirements.txt
└── README.md

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Teenacodes-eng
```

### 2. Open the project folder

```bash
cd Face-Shape-Detection
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run Face_app.py
```

## 🔬 How It Works

1. The user captures three face photos.
2. MediaPipe detects facial landmarks.
3. Facial measurements are calculated.
4. The application estimates the face shape.
5. Results and measurements are displayed.

## 📋 Face Shapes

- Oval
- Round
- Square
- Heart
- Diamond

## ⚠️ Disclaimer

The face shape result is an approximate estimation based on facial landmarks. It is not a scientifically validated classification.

## 👩‍💻 Developed With

Python and Streamlit.

