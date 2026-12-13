
import queue
import threading
import time
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import (
    VideoProcessorBase,
    WebRtcMode,
    webrtc_streamer,
)
from tensorflow.keras.models import load_model


# ============================================================
# 1. MODEL, LABELS AND CONFIGURATION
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

PREDICTION_BUFFER_SIZE = 5
MIN_STABLE_PREDICTIONS = 3
ANNOUNCEMENT_COOLDOWN = 5
PERSISTENT_DISPLAY_SECONDS = 3

# Run CNN prediction every third frame to reduce CPU load.
PROCESS_EVERY_N_FRAMES = 3


# ============================================================
# 2. LOAD MODEL
# ============================================================

@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {MODEL_PATH.name}. "
            "Place TSR.keras in the same folder as app.py."
        )

    return load_model(str(MODEL_PATH))


# ============================================================
# 3. IMAGE PREPROCESSING AND CLASSIFICATION
# ============================================================

def preprocess_image(image_bgr):
    """
    Model input: 30x30 RGB image.
    No normalization is applied, matching the original model pipeline.
    """
    resized = cv2.resize(
        image_bgr,
        (30, 30),
        interpolation=cv2.INTER_AREA,
    )

    image_rgb = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB,
    )

    return np.expand_dims(image_rgb, axis=0)


def predict_crop(model, crop):
    prediction = model.predict(
        preprocess_image(crop),
        verbose=0,
    )[0]

    class_index = int(np.argmax(prediction)) + 1
    confidence = float(np.max(prediction))

    return classes.get(class_index, "Unknown"), confidence


# ============================================================
# 4. TRAFFIC SIGN REGION DETECTION
# ============================================================

def find_sign_candidates(frame):
    """
    Propose possible traffic-sign regions using red, blue and
    yellow color masks.

    This is a heuristic, not a trained object detector.
    """

    height, width = frame.shape[:2]

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV,
    )

    # Red color mask
    red_low = cv2.inRange(
        hsv,
        np.array([0, 65, 55]),
        np.array([12, 255, 255]),
    )

    red_high = cv2.inRange(
        hsv,
        np.array([170, 65, 55]),
        np.array([180, 255, 255]),
    )

    # Blue color mask
    blue = cv2.inRange(
        hsv,
        np.array([90, 55, 45]),
        np.array([135, 255, 255]),
    )

    # Yellow color mask
    yellow = cv2.inRange(
        hsv,
        np.array([15, 65, 65]),
        np.array([38, 255, 255]),
    )

    mask = cv2.bitwise_or(red_low, red_high)
    mask = cv2.bitwise_or(mask, blue)
    mask = cv2.bitwise_or(mask, yellow)

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2,
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1,
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    candidates = []
    frame_area = width * height

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_CONTOUR_AREA:
            continue

        if area > frame_area * 0.45:
            continue

        x, y, box_width, box_height = cv2.boundingRect(contour)

        if box_height == 0:
            continue

        aspect_ratio = box_width / float(box_height)

        if not 0.55 <= aspect_ratio <= 1.45:
            continue

        # Add padding around the candidate region.
        pad_x = int(box_width * 0.12)
        pad_y = int(box_height * 0.12)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)

        x2 = min(width, x + box_width + pad_x)
        y2 = min(height, y + box_height + pad_y)

        candidates.append(
            (area, x1, y1, x2, y2)
        )

    candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    return candidates[:MAX_CANDIDATES_PER_FRAME]


# ============================================================
# 5. PYTTSX3 AUDIO WORKER
# ============================================================

def audio_worker(speech_queue):
    """
    Runs pyttsx3 in a separate thread.

    When running locally, audio is played through the computer
    hosting Streamlit.
    """

    try:
        import pyttsx3

        engine = pyttsx3.init()

        engine.setProperty("rate", 165)
        engine.setProperty("volume", 1.0)

        while True:

            phrase = speech_queue.get()

            if phrase is None:
                break

            try:
                engine.say(phrase)
                engine.runAndWait()

            except Exception as exc:
                print(f"Audio playback error: {exc}")

        engine.stop()

    except Exception as exc:
        print(
            "Could not initialize pyttsx3. "
            f"Audio error: {exc}"
        )


# ============================================================
# 6. LIVE VIDEO PROCESSOR
# ============================================================

class TrafficSignProcessor(VideoProcessorBase):

    def __init__(self, model):

        self.model = model

        self.frame_count = 0

        self.last_box = None
        self.last_box_label = None
        self.last_box_color = (0, 165, 255)

        self.prediction_history = []

        self.current_sign = None
        self.current_confidence = 0.0
        self.last_detection_time = 0.0

        self.last_announced_sign = None
        self.last_announcement_time = 0.0

        # Audio queue and background thread
        self.speech_queue = queue.Queue(maxsize=2)

        self.audio_thread = threading.Thread(
            target=audio_worker,
            args=(self.speech_queue,),
            daemon=True,
        )

        self.audio_thread.start()

    # --------------------------------------------------------
    # AUDIO
    # --------------------------------------------------------

    def queue_speech(self, phrase):

        try:
            self.speech_queue.put_nowait(phrase)

        except queue.Full:

            # Remove an outdated announcement.
            try:
                self.speech_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                self.speech_queue.put_nowait(phrase)
            except queue.Full:
                pass

    # --------------------------------------------------------
    # PREDICTION SMOOTHING
    # --------------------------------------------------------

    def update_prediction(self, sign_name, confidence):

        self.prediction_history.append(
            (sign_name, confidence)
        )

        self.prediction_history = (
            self.prediction_history[-PREDICTION_BUFFER_SIZE:]
        )

        names = [
            name for name, _ in self.prediction_history
        ]

        stable_name = max(
            set(names),
            key=names.count,
        )

        if names.count(stable_name) < MIN_STABLE_PREDICTIONS:
            return

        stable_scores = [
            score
            for name, score in self.prediction_history
            if name == stable_name
        ]

        self.current_sign = stable_name

        self.current_confidence = float(
            np.mean(stable_scores)
        )

        self.last_detection_time = time.time()

        now = time.time()

        should_announce = (
            stable_name != self.last_announced_sign
            or now - self.last_announcement_time
            >= ANNOUNCEMENT_COOLDOWN
        )

        if should_announce:

            self.last_announced_sign = stable_name
            self.last_announcement_time = now

            self.queue_speech(stable_name)

    # --------------------------------------------------------
    # CLASSIFY DETECTED REGIONS
    # --------------------------------------------------------

    def classify_frame_regions(self, frame):

        candidates = find_sign_candidates(frame)

        best_result = None

        for area, x1, y1, x2, y2 in candidates:

            crop = frame[y1:y2, x1:x2]

            if (
                crop.size == 0
                or crop.shape[0] < 10
                or crop.shape[1] < 10
            ):
                continue

            try:
                sign_name, confidence = predict_crop(
                    self.model,
                    crop,
                )

            except Exception as exc:
                print(f"Prediction error: {exc}")
                continue

            if (
                best_result is None
                or confidence > best_result[0]
            ):
                best_result = (
                    confidence,
                    sign_name,
                    x1,
                    y1,
                    x2,
                    y2,
                )

        if best_result is None:

            self.last_box = None
            self.last_box_label = None

            return

        (
            confidence,
            sign_name,
            x1,
            y1,
            x2,
            y2,
        ) = best_result

        self.last_box = (x1, y1, x2, y2)

        if confidence >= CONFIDENCE_THRESHOLD:

            self.last_box_color = (40, 200, 80)

            self.last_box_label = (
                f"{sign_name} | {confidence * 100:.1f}%"
            )

            self.update_prediction(
                sign_name,
                confidence,
            )

        else:

            self.last_box_color = (0, 165, 255)

            self.last_box_label = (
                f"Uncertain | {confidence * 100:.1f}%"
            )

    # --------------------------------------------------------
    # DRAW PERSISTENT PREDICTION
    # --------------------------------------------------------

    def display_persistent_sign(self, frame):

        if (
            self.current_sign
            and time.time() - self.last_detection_time
            < PERSISTENT_DISPLAY_SECONDS
        ):

            banner = (
                f"Detected: {self.current_sign} "
                f"({self.current_confidence * 100:.1f}%)"
            )

            cv2.rectangle(
                frame,
                (0, 0),
                (frame.shape[1], 55),
                (20, 20, 20),
                -1,
            )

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

        return frame

    # --------------------------------------------------------
    # PROCESS EACH WEBCAM FRAME
    # --------------------------------------------------------

    def recv(self, video_frame):

        # Convert incoming WebRTC frame to OpenCV format.
        frame = video_frame.to_ndarray(
            format="bgr24"
        )

        self.frame_count += 1

        # Run recognition every third frame.
        # All frames are still returned to the browser.
        if self.frame_count % PROCESS_EVERY_N_FRAMES == 0:

            self.classify_frame_regions(frame)

        # Draw the detected region.
        if (
            self.last_box is not None
            and self.last_box_label
        ):

            x1, y1, x2, y2 = self.last_box

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                self.last_box_color,
                2,
            )

            cv2.putText(
                frame,
                self.last_box_label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                self.last_box_color,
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

        frame = self.display_persistent_sign(frame)

        # Always return the processed frame to the browser.
        return av.VideoFrame.from_ndarray(
            frame,
            format="bgr24",
        )


# ============================================================
# 7. STREAMLIT UI
# ============================================================

def main():

    st.set_page_config(
        page_title="SignSnap",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # --------------------------------------------------------
    # CSS
    # --------------------------------------------------------

    st.markdown(
        """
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

    # --------------------------------------------------------
    # SIDEBAR
    # --------------------------------------------------------

    with st.sidebar:

        st.markdown("## SignSnap")

        st.caption("Traffic Sign Recognition System")

        st.divider()

        with st.expander("Instructions"):

            st.markdown(
                """
                1. Choose Upload Image or Live Camera.
                2. For live detection, click START.
                3. Allow browser camera access.
                4. Hold a traffic sign clearly in front
                   of the camera.
                5. View the predicted class and confidence.
                6. Stable predictions are announced using
                   pyttsx3 through the local computer's speakers.
                """
            )

        with st.expander("About"):

            st.markdown(
                """
                SignSnap uses a convolutional neural network
                trained to classify 43 traffic-sign categories.

                In live mode, possible sign regions are proposed
                using color and shape heuristics. The CNN then
                classifies those image regions.
                """
            )

        st.divider()

        st.caption(
            "Python · TensorFlow · OpenCV · Streamlit"
        )

    # --------------------------------------------------------
    # MAIN HEADER
    # --------------------------------------------------------

    st.markdown(
        '<div class="main-title">SignSnap</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="subtitle">'
        'Real-time traffic sign recognition using deep learning'
        '</div>',
        unsafe_allow_html=True,
    )

    # Load model
    try:

        model = get_model()

    except Exception as exc:

        st.error(
            f"Unable to load the recognition model: {exc}"
        )

        st.stop()

    st.markdown(
        '<div class="section-title">'
        'Test Traffic Sign Recognition'
        '</div>',
        unsafe_allow_html=True,
    )

    detection_mode = st.radio(
        "Choose detection method",
        ["Upload Image", "Live Camera"],
        horizontal=True,
        label_visibility="collapsed",
    )

    st.divider()

    # ========================================================
    # IMAGE UPLOAD MODE
    # ========================================================

    if detection_mode == "Upload Image":

        st.markdown("### Upload a Traffic Sign")

        st.caption(
            "Upload an image containing one clearly visible traffic sign."
        )

        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is not None:

            file_bytes = np.frombuffer(
                uploaded_file.getvalue(),
                dtype=np.uint8,
            )

            image_bgr = cv2.imdecode(
                file_bytes,
                cv2.IMREAD_COLOR,
            )

            if image_bgr is None:

                st.error(
                    "Unable to read the uploaded image."
                )

            else:

                image_rgb = cv2.cvtColor(
                    image_bgr,
                    cv2.COLOR_BGR2RGB,
                )

                image_col, result_col = st.columns(2)

                with image_col:

                    st.markdown("**Uploaded Image**")

                    st.image(
                        image_rgb,
                        use_container_width=True,
                    )

                with result_col:

                    st.markdown("**Prediction Results**")

                    sign_name, confidence = predict_crop(
                        model,
                        image_bgr,
                    )

                    st.markdown(f"### {sign_name}")

                    st.metric(
                        "Confidence",
                        f"{confidence * 100:.2f}%",
                    )

                    st.progress(
                        min(max(confidence, 0.0), 1.0)
                    )

                    if confidence >= CONFIDENCE_THRESHOLD:

                        st.success(
                            "Prediction passed the confidence threshold."
                        )

                    else:

                        st.warning(
                            "Low-confidence prediction. Try a clearer "
                            "image showing one traffic sign."
                        )

    # ========================================================
    # LIVE WEBCAM MODE
    # ========================================================

    else:

        st.markdown("### Live Detection")

        st.caption(
            "Click START, allow camera access, and hold a traffic "
            "sign in front of the camera."
        )

        webrtc_ctx = webrtc_streamer(
            key="signsnap-local-webcam",

            mode=WebRtcMode.SENDRECV,

            video_processor_factory=lambda: TrafficSignProcessor(
                model
            ),

            media_stream_constraints={
                "video": True,
                "audio": False,
            },

            video_html_attrs={
                "autoPlay": True,
                "playsInline": True,
                "controls": False,
                "style": {
                    "width": "100%",
                    "objectFit": "cover",
                },
            },

            async_processing=True,
        )

        if webrtc_ctx.state.playing:

            st.success(
                "Camera connected. Looking for traffic signs..."
            )

            st.caption(
                "Keep this application running locally to hear "
                "pyttsx3 announcements through your speakers."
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
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
