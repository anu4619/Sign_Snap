
import cv2
import os
import time
import queue
import threading
import numpy as np
import streamlit as st

from tensorflow.keras.models import load_model
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av
import pyttsx3


# ============================================================
# 1. LOAD MODEL
# ============================================================

MODEL_PATH = os.path.join(os.path.dirname(__file__), "Backend\\TSR.keras")


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


# ============================================================
# 2. TRAFFIC SIGN CLASSES
# ============================================================

classes = {
    1: 'Speed limit (20km/h)',
    2: 'Speed limit (30km/h)',
    3: 'Speed limit (50km/h)',
    4: 'Speed limit (60km/h)',
    5: 'Speed limit (70km/h)',
    6: 'Speed limit (80km/h)',
    7: 'End of speed limit (80km/h)',
    8: 'Speed limit (100km/h)',
    9: 'Speed limit (120km/h)',
    10: 'No passing',
    11: 'No passing veh over 3.5 tons',
    12: 'Right-of-way at intersection',
    13: 'Priority road',
    14: 'Yield',
    15: 'Stop',
    16: 'No vehicles',
    17: 'Veh > 3.5 tons prohibited',
    18: 'No entry',
    19: 'General caution',
    20: 'Dangerous curve left',
    21: 'Dangerous curve right',
    22: 'Double curve',
    23: 'Bumpy road',
    24: 'Slippery road',
    25: 'Road narrows on the right',
    26: 'Road work',
    27: 'Traffic signals',
    28: 'Pedestrians',
    29: 'Children crossing',
    30: 'Bicycles crossing',
    31: 'Beware of ice/snow',
    32: 'Wild animals crossing',
    33: 'End speed + passing limits',
    34: 'Turn right ahead',
    35: 'Turn left ahead',
    36: 'Ahead only',
    37: 'Go straight or right',
    38: 'Go straight or left',
    39: 'Keep right',
    40: 'Keep left',
    41: 'Roundabout mandatory',
    42: 'End of no passing',
    43: 'End no passing veh > 3.5 tons'
}


# ============================================================
# 3. CONFIGURATION
# ============================================================

CONFIDENCE_THRESHOLD = 0.75

BUFFER_SIZE = 5

DISPLAY_TIME_LIMIT = 3

COOLDOWN_PERIOD = 5

MIN_CONTOUR_AREA = 1000


# ============================================================
# 4. AUDIO FEEDBACK
# ============================================================

def audio_worker(speech_queue):
    """
    Runs text-to-speech in a separate background thread.
    The engine is initialized inside its own thread.
    """

    try:
        engine = pyttsx3.init()

        while True:
            sign_name = speech_queue.get()

            if sign_name is None:
                break

            try:
                engine.say(sign_name)
                engine.runAndWait()

            except Exception as e:
                print(f"Audio error: {e}")

    except Exception as e:
        print(f"Could not initialize audio engine: {e}")


# ============================================================
# 5. IMAGE PREPROCESSING
# ============================================================

def preprocess_image(img):

    img = cv2.resize(img, (30, 30))

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = np.expand_dims(img, axis=0)

    return img


# ============================================================
# 6. TRAFFIC SIGN VIDEO PROCESSOR
# ============================================================

class TrafficSignProcessor(VideoProcessorBase):

    def __init__(self, model):

        self.model = model

        self.last_detected_sign = None

        self.last_announcement_time = 0

        self.last_display_time = 0

        self.prediction_buffer = []

        # Queue prevents audio from blocking video processing.
        self.speech_queue = queue.Queue(maxsize=1)

        self.audio_thread = threading.Thread(
            target=audio_worker,
            args=(self.speech_queue,),
            daemon=True
        )

        self.audio_thread.start()

    # --------------------------------------------------------
    # SPEAK
    # --------------------------------------------------------

    def speak(self, sign_name):

        try:
            self.speech_queue.put_nowait(sign_name)

        except queue.Full:
            # Avoid accumulating old announcements.
            pass

    # --------------------------------------------------------
    # SMOOTH PREDICTIONS
    # --------------------------------------------------------

    def update_heading_with_smoothing(self, sign_name, confidence):

        self.prediction_buffer.append((sign_name, confidence))

        if len(self.prediction_buffer) > BUFFER_SIZE:
            self.prediction_buffer.pop(0)

        predicted_signs = [
            prediction[0]
            for prediction in self.prediction_buffer
        ]

        most_common_sign = max(
            set(predicted_signs),
            key=predicted_signs.count
        )

        # Require consistent predictions.
        if predicted_signs.count(most_common_sign) > BUFFER_SIZE // 2:

            current_time = time.time()

            if (
                most_common_sign != self.last_detected_sign
                or current_time - self.last_announcement_time > COOLDOWN_PERIOD
            ):

                self.last_detected_sign = most_common_sign

                self.last_announcement_time = current_time

                self.last_display_time = current_time

                # Audio announcement.
                self.speak(most_common_sign)

                return most_common_sign

        return None

    # --------------------------------------------------------
    # DETECT TRAFFIC SIGNS
    # --------------------------------------------------------

    def detect_sign(self, frame):

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        edges = cv2.Canny(
            blurred,
            50,
            150
        )

        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:

            area = cv2.contourArea(contour)

            if area > MIN_CONTOUR_AREA:

                x, y, w, h = cv2.boundingRect(contour)

                roi = frame[y:y + h, x:x + w]

                if roi.size == 0:
                    continue

                # Preprocess image.
                preprocessed = preprocess_image(roi)

                # Predict traffic sign.
                prediction = self.model.predict(
                    preprocessed,
                    verbose=0
                )

                sign_class = np.argmax(prediction) + 1

                confidence = float(np.max(prediction))

                if confidence < CONFIDENCE_THRESHOLD:
                    continue

                sign_name = classes.get(sign_class)

                if sign_name is None:
                    continue

                # Update prediction smoothing.
                final_sign = self.update_heading_with_smoothing(
                    sign_name,
                    confidence
                )

                # Draw bounding box.
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                # Show current prediction.
                cv2.putText(
                    frame,
                    f"{sign_name} ({confidence * 100:.1f}%)",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

        return frame

    # --------------------------------------------------------
    # DISPLAY PERSISTENT DETECTION
    # --------------------------------------------------------

    def display_persistent_sign(self, frame):

        current_time = time.time()

        if (
            self.last_detected_sign
            and current_time - self.last_display_time < DISPLAY_TIME_LIMIT
        ):

            cv2.rectangle(
                frame,
                (0, 0),
                (frame.shape[1], 65),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                frame,
                f"Detected: {self.last_detected_sign}",
                (20, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        return frame

    # --------------------------------------------------------
    # PROCESS WEBCAM FRAME
    # --------------------------------------------------------

    def recv(self, video_frame):

        frame = video_frame.to_ndarray(format="bgr24")

        # Traffic sign detection.
        frame = self.detect_sign(frame)

        # Persistent detection display.
        frame = self.display_persistent_sign(frame)

        return av.VideoFrame.from_ndarray(
            frame,
            format="bgr24"
        )


def predict_uploaded_image(model, image):

    # Resize and preprocess using your existing function
    processed_image = preprocess_image(image)

    # Model prediction
    prediction = model.predict(processed_image, verbose=0)

    # Get predicted class and confidence
    predicted_class = np.argmax(prediction) + 1
    confidence = float(np.max(prediction))

    # Get traffic sign name
    sign_name = classes.get(predicted_class, "Unknown")

    return sign_name, confidence

# ============================================================
# 7. STREAMLIT USER INTERFACE
# ============================================================

def main():

    st.set_page_config(
        page_title="SignSnap",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # --------------------------------------------------------
    # MINIMAL CSS
    # --------------------------------------------------------

    st.markdown("""
        <style>
        .stApp {
            background-color: #0e1117;
        }

        [data-testid="stSidebar"] {
            background-color: #262730;
        }

        .main-title {
            font-size: 36px;
            font-weight: 700;
            color: #f0f2f6;
            margin-bottom: 0px;
        }

        .subtitle {
            font-size: 15px;
            color: #9ca3af;
            margin-top: 4px;
            margin-bottom: 25px;
        }

        .section-title {
            font-size: 19px;
            font-weight: 600;
            margin-bottom: 10px;
        }

        .footer {
            color: #808495;
            font-size: 12px;
            text-align: center;
        }
        </style>
    """, unsafe_allow_html=True)

    # --------------------------------------------------------
    # SIDEBAR
    # --------------------------------------------------------

    with st.sidebar:

        st.markdown("## SignSnap")

        st.caption("Traffic Sign Recognition System")

        st.divider()

        st.markdown("### Instructions")

        with st.expander("How to use SignSnap", expanded=False):

            st.markdown("""
            **Getting started**

            1. Choose webcam detection or image upload.
            2. For webcam detection, click START.
            3. For image testing, upload a traffic sign image.
            4. Wait for the model to identify the sign.
            5. View the prediction and confidence.
            6. Listen to the audio announcement when supported.
            """)

        with st.expander("About the application"):

            st.markdown("""
            SignSnap is a traffic sign recognition application
            powered by a trained deep learning model.

            It recognizes 43 traffic sign categories and
            provides visual predictions and audio feedback.
            """)

        st.divider()

        st.caption(
            "Built using Python, TensorFlow, OpenCV and Streamlit."
        )

    # --------------------------------------------------------
    # MAIN PAGE
    # --------------------------------------------------------

    st.markdown(
        '<div class="main-title">SignSnap</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Real-time traffic sign recognition using deep learning'
        '</div>',
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    try:
        model = get_model()

    except Exception as e:
        st.error(f"Unable to load the recognition model: {e}")
        st.stop()

    # --------------------------------------------------------
    # DETECTION MODE
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">Test Traffic Sign Recognition</div>',
        unsafe_allow_html=True
    )

    detection_mode = st.radio(
        "Choose detection method",
        ["Upload Image", "Live Camera"],
        horizontal=True
    )

    st.divider()

    # --------------------------------------------------------
    # IMAGE UPLOAD TESTING
    # --------------------------------------------------------

    if detection_mode == "Upload Image":

        st.markdown("### Upload a Traffic Sign")

        st.caption(
            "Upload an image containing a clearly visible traffic sign."
        )

        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file is not None:

            file_bytes = np.frombuffer(
                uploaded_file.getvalue(),
                np.uint8
            )

            image = cv2.imdecode(
                file_bytes,
                cv2.IMREAD_COLOR
            )

            if image is None:

                st.error("Unable to read the uploaded image.")

            else:

                image_rgb = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                image_col, result_col = st.columns([1, 1])

                with image_col:

                    st.markdown("**Uploaded Image**")

                    st.image(
                        image_rgb,
                        use_container_width=True
                    )

                with result_col:

                    st.markdown("**Prediction Results**")

                    sign_name, confidence = predict_uploaded_image(
                        model,
                        image
                    )

                    st.markdown(f"### {sign_name}")

                    st.metric(
                        "Confidence",
                        f"{confidence * 100:.2f}%"
                    )

                    st.progress(confidence)

                    if confidence >= CONFIDENCE_THRESHOLD:

                        st.success("Traffic sign recognized successfully!")

                    else:

                        st.warning(
                            "Low confidence prediction. "
                            "Try a clearer image."
                        )

    # --------------------------------------------------------
    # LIVE CAMERA
    # --------------------------------------------------------

    else:

        st.markdown("### Live Detection")

        st.caption(
            "Start your webcam to detect traffic signs in real time."
        )

        webrtc_ctx = webrtc_streamer(
            key="signsnap-webcam",

            video_processor_factory=lambda: TrafficSignProcessor(model),

            media_stream_constraints={
                "video": True,
                "audio": False
            },

            async_processing=True
        )

        if webrtc_ctx.state.playing:

            st.success(
                "Camera active. Looking for traffic signs..."
            )

        else:

            st.info(
                "Camera is inactive. Click START to begin detection."
            )

    # --------------------------------------------------------
    # FOOTER
    # --------------------------------------------------------

    st.divider()

    st.markdown(
        '<div class="footer">'
        'SignSnap | Traffic Sign Recognition'
        '</div>',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
