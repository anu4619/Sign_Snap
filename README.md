# SignSnap: Traffic Sign Recognition with Deep Learning

## Overview

**SignSnap** is a deep learning-based traffic sign recognition application that classifies traffic signs using a Convolutional Neural Network (CNN) trained on the German Traffic Sign Recognition Benchmark (GTSRB) dataset.

Built with Python, TensorFlow, OpenCV, and Streamlit, the application provides an interactive interface for recognizing traffic signs through image uploads or a live camera feed. It displays the predicted traffic sign along with its classification confidence.

The project aims to support road safety by making traffic sign recognition accessible through a simple, user-friendly application.

## Features

- **Image-Based Recognition:** Upload a traffic sign image and receive an instant prediction.
- **Live Camera Recognition:** Recognize traffic signs directly through your device's webcam.
- **CNN-Based Classification:** Uses a trained deep learning model to classify traffic signs into 43 categories.
- **Confidence Score:** Displays the model's prediction confidence for each recognized sign.
- **Audio Feedback:** Provides spoken descriptions of detected traffic signs using text-to-speech.
- **Interactive Interface:** Simple and minimal Streamlit interface with instructions and application information.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Image Processing | OpenCV, NumPy |
| Web Framework | Streamlit |
| Webcam Integration | Streamlit-WebRTC |
| Audio Feedback | pyttsx3 |
| Dataset | German Traffic Sign Recognition Benchmark (GTSRB) |

## Model Information

- **Architecture:** Convolutional Neural Network (CNN)
- **Dataset:** GTSRB
- **Number of Classes:** 43
- **Input Image Size:** 30 × 30 pixels
- **Output:** Predicted traffic sign category and confidence score

## Application Usage

1. Open the SignSnap application.
2. Choose one of the available recognition modes:
   - **Upload Image:** Upload a JPG, JPEG, or PNG image containing a traffic sign.
   - **Live Camera:** Enable webcam access to recognize traffic signs from the camera feed.
3. The application processes the image and passes it to the trained CNN model.
4. The predicted traffic sign and its confidence score are displayed on the screen.
5. Audio feedback is available through the text-to-speech functionality where supported.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/anu4619/sign_snap.git
cd sign_snap
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux/macOS:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Project Structure

```text
sign_snap/
│
├── app.py
├── TSR.keras
├── requirements.txt
├── README.md
└── .gitignore
```

## Deployment

SignSnap is designed to run locally using Streamlit and can also be deployed through **Streamlit Community Cloud**.

The deployed application supports image upload-based recognition. Live camera functionality depends on browser camera permissions and WebRTC connectivity.

## Contributing

Contributions are welcome! Feel free to open issues or submit pull requests to improve SignSnap.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

## Contributors

- Anushka Nagdeote
- Bhavika Puppalwar
- Riddhi Dani
- Tanmay Sayare
- Nandini Giri

**Guide:** Dr. Sunita Rawat