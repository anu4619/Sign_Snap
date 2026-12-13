import os
import time
import queue
import threading
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
from tensorflow.keras.models import load_model

# ============================================================
# 1. MODEL AND CLASS LABELS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "TSR.keras"

classes = {
    1: "Speed limit (20km/h)",
    2: "Speed limit (30km/h)",
    3: "Speed limit (50km/h)",
    4: "Speed limit (60km/h)",
    5: "Speed limit (70km/h)",
    6: "Speed limit (80km/h)",
    7: "End of speed limit (80km/h)",
    8: "Speed limit (100km/h)",
    9: "Speed limit (120km/h)",
    10: "No passing",
    11: "No passing veh over 3.5 tons",
    12: "Right-of-way at intersection",
    13: "Priority road",
    14: "Yield",
    15: "Stop",
    16: "No vehicles",
    17: "Veh > 3.5 tons prohibited",
    18: "No entry",
    19: "General caution",
    20: "Dangerous curve left",
    21: "Dangerous curve right",
    22: "Double curve",
    23: "Bumpy road",
    24: "Slippery road",
    25: "Road narrows on the right",
    26: "Road work",
    27: "Traffic signals",
    28: "Pedestrians",
    29: "Children crossing",
    30: "Bicycles crossing",
    31: "Beware of ice/snow",
    32: "Wild animals crossing",
    33: "End speed + passing limits",
    34: "Turn right ahead",
    35: "Turn left ahead",
    36: "Ahead only",
    37: "Go straight or right",
    38: "Go straight or left",
    39: "Keep right",
    40: "Keep left",
    41: "Roundabout mandatory",
    42: "End of no passing",
    43: "End no passing veh > 3.5 tons",
}

CONFIDENCE_THRESHOLD = 0.75
MIN_CONTOUR_AREA = 700
MAX_CANDIDATES_PER_FRAME = 5
BUFFER_SIZE = 5
COOLDOWN_SECONDS = 5
PERSIST_SECONDS = 3


@st.cache_resource
def get_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            "Place TSR.keras in the same folder as app.py."
        )
    return load_model(str(MODEL_PATH))


# ============================================================
# 2. IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image_bgr):
    """Prepare a BGR image crop for the 30x30 RGB model input."""
    resized = cv2.resize(image_bgr, (30, 30), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return np.expand_dims(rgb, axis=0)


def predict_crop(model, crop):
    prediction = model.predict(preprocess_image(crop), verbose=0)[0]
    class_id = int(np.argmax(prediction)) + 1
    confidence = float(np.max(prediction))
    return classes.get(class_id, "Unknown"), confidence


# ============================================================
# 3. CANDIDATE REGION PROPOSALS
# ============================================================

def find_sign_candidates(frame):
    """
    Propose possible traffic-sign regions using common sign colors.
    This is a lightweight heuristic, not a trained object detector.
    """
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Red signs have hue values near both ends of OpenCV's HSV range.
    red_low = cv2.inRange(hsv, np.array([0, 65, 55]), np.array([12, 255, 255]))
    red_high = cv2.inRange(hsv, np.array([170, 65, 55]), np.array([180, 255, 255]))
    blue = cv2.inRange(hsv, np.array([90, 55, 45]), np.array([135, 255, 255]))
    yellow = cv2.inRange(hsv, np.array([15, 65, 65]), np.array([38, 255, 255]))

    mask = cv2.bitwise_or(red_low, red_high)
    mask = cv2.bitwise_or(mask, blue)
    mask = cv2.bitwise_or(mask, yellow)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []
    frame_area = width * height

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_CONTOUR_AREA or area > frame_area * 0.45:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if h == 0:
            continue

        aspect_ratio = w / float(h)
        if not 0.55 <= aspect_ratio <= 1.45:
            continue

        # Add a small margin around the proposed sign.
        pad_x = int(w * 0.12)
        pad_y = int(h * 0.12)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(width, x + w + pad_x)
        y2 = min(height, y + h + pad_y)

        candidates.append((area, x1, y1, x2, y2))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[:MAX_CANDIDATES_PER_FRAME]


# ============================================================
# 4. OPTIONAL SERVER-SIDE AUDIO
# ============================================================

def audio_worker(speech_queue):
    """
    pyttsx3 speaks from the machine running Streamlit.
    On Streamlit Community Cloud that is the remote server, not
    the visitor's browser, so browser-side audio is not guaranteed.
    """
    try:
        import pyttsx3

        engine = pyttsx3.init()
        while True:
            phrase = speech_queue.get()
            if phrase is None:
                break
            try:
                engine.say(phrase)
                engine.runAndWait()
            except Exception as exc:
                print(f"Speech playback error: {exc}")
    except Exception as exc:
        print(f"Text-to-speech is unavailable in this environment: {exc}")


# ============================================================
# 5. LIVE VIDEO PROCESSOR
# ============================================================

class TrafficSignProcessor(VideoProcessorBase):
    def __init__(self, model):
        self.model = model
        self.prediction_history = []
        self.last_announced_sign = None
        self.last_announcement_time = 0.0
        self.current_sign = None
        self.current_confidence = 0.0
        self.last_detection_time = 0.0

        self.speech_queue = queue.Queue(maxsize=1)
        self.audio_thread = threading.Thread(
            target=audio_worker,
            args=(self.speech_queue,),
            daemon=True,
        )
        self.audio_thread.start()

    def queue_speech(self, phrase):
        try:
            self.speech_queue.put_nowait(phrase)
        except queue.Full:
            pass

    def update_prediction(self, sign_name, confidence):
        self.prediction_history.append((sign_name, confidence))
        self.prediction_history = self.prediction_history[-BUFFER_SIZE:]

        names = [item[0] for item in self.prediction_history]
        stable_name = max(set(names), key=names.count)

        if names.count(stable_name) >= 3:
            stable_confidences = [
                score for name, score in self.prediction_history
                if name == stable_name
            ]
            self.current_sign = stable_name
            self.current_confidence = float(np.mean(stable_confidences))
            self.last_detection_time = time.time()

            now = time.time()
            if (
                stable_name != self.last_announced_sign
                or now - self.last_announcement_time >= COOLDOWN_SECONDS
            ):
                self.last_announced_sign = stable_name
                self.last_announcement_time = now
                self.queue_speech(stable_name)

    def recv(self, video_frame):
        frame = video_frame.to_ndarray(format="bgr24")
        candidates = find_sign_candidates(frame)

        best_result = None

        for area, x1, y1, x2, y2 in candidates:
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                continue

            try:
                sign_name, confidence = predict_crop(self.model, crop)
            except Exception as exc:
                print(f"Prediction error: {exc}")
                continue

            if best_result is None or confidence > best_result[0]:
                best_result = (confidence, sign_name, x1, y1, x2, y2)

        if best_result is not None:
            confidence, sign_name, x1, y1, x2, y2 = best_result

            if confidence >= CONFIDENCE_THRESHOLD:
                self.update_prediction(sign_name, confidence)
                box_color = (40, 200, 80)
                label = f"{sign_name} | {confidence * 100:.1f}%"
            else:
                box_color = (0, 165, 255)
                label = f"Uncertain | {confidence * 100:.1f}%"

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            text_y = max(25, y1 - 10)
            cv2.putText(
                frame,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                box_color,
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame,
                "Searching for traffic signs...",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Persistent result banner.
        if (
            self.current_sign
            and time.time() - self.last_detection_time < PERSIST_SECONDS
        ):
            banner = f"Detected: {self.current_sign} ({self.current_confidence * 100:.1f}%)"
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 55), (20, 20, 20), -1)
            cv2.putText(
                frame,
                banner,
                (15, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (80, 220, 110),
                2,
                cv2.LINE_AA,
            )

        return av.VideoFrame.from_ndarray(frame, format="bgr24")


# ============================================================
# 6. STREAMLIT USER INTERFACE
# ============================================================

def main():
    st.set_page_config(
        page_title="SignSnap",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .stApp { background-color: #0e1117; }
        [data-testid="stSidebar"] { background-color: #262730; }
        .main-title {
            font-size: 36px;
            font-weight: 700;
            color: #f0f2f6;
            margin-bottom: 0;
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
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("## SignSnap")
        st.caption("Traffic Sign Recognition System")
        st.divider()

        with st.expander("Instructions"):
            st.markdown(
                """
                1. Choose **Upload Image** or **Live Camera**.
                2. For live detection, allow camera access and click **START**.
                3. Hold a traffic sign clearly in front of the camera.
                4. View the predicted class and confidence on the video.
                5. Audio playback depends on the environment running the app.
                """
            )

        with st.expander("About"):
            st.markdown(
                """
                SignSnap uses a convolutional neural network trained to
                classify 43 traffic-sign categories. The live camera mode
                proposes possible sign regions using color and shape
                heuristics, then classifies those regions with the model.
                """
            )

        st.divider()
        st.caption("Python · TensorFlow · OpenCV · Streamlit")

    st.markdown('<div class="main-title">SignSnap</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Real-time traffic sign recognition using deep learning</div>',
        unsafe_allow_html=True,
    )

    try:
        model = get_model()
    except Exception as exc:
        st.error(f"Unable to load the recognition model: {exc}")
        st.stop()

    st.markdown(
        '<div class="section-title">Test Traffic Sign Recognition</div>',
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Choose detection method",
        ["Upload Image", "Live Camera"],
        horizontal=True,
        label_visibility="collapsed",
    )
    st.divider()

    if mode == "Upload Image":
        st.markdown("### Upload a Traffic Sign")
        st.caption("Upload an image containing one clearly visible traffic sign.")

        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is not None:
            file_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if image_bgr is None:
                st.error("Unable to read the uploaded image.")
            else:
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                left, right = st.columns(2)

                with left:
                    st.markdown("**Uploaded Image**")
                    st.image(image_rgb, use_container_width=True)

                with right:
                    st.markdown("**Prediction Results**")
                    sign_name, confidence = predict_crop(model, image_bgr)
                    st.markdown(f"### {sign_name}")
                    st.metric("Confidence", f"{confidence * 100:.2f}%")
                    st.progress(min(max(confidence, 0.0), 1.0))

                    if confidence >= CONFIDENCE_THRESHOLD:
                        st.success("Prediction passed the confidence threshold.")
                    else:
                        st.warning(
                            "Low-confidence prediction. Try a clearer image "
                            "showing one traffic sign."
                        )

    else:
        st.markdown("### Live Detection")
        st.caption(
            "Click START, allow browser camera access, and hold a traffic "
            "sign in view."
        )

        webrtc_ctx = webrtc_streamer(
            key="signsnap-live-camera",
            video_processor_factory=lambda: TrafficSignProcessor(model),
            media_stream_constraints={"video": True, "audio": False},
            rtc_configuration={
                "iceServers": [
                    {"urls": ["stun:stun.l.google.com:19302"]}
                ]
            },
            async_processing=True,
        )

        if webrtc_ctx.state.playing:
            st.success("Camera connected. Looking for traffic signs...")
        else:
            st.info("Camera is inactive. Click START to begin.")

        st.caption(
            "If the preview does not appear, check browser camera permissions "
            "and make sure the page is opened over HTTPS."
        )

    st.divider()
    st.markdown(
        '<div class="footer">SignSnap | Traffic Sign Recognition</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
