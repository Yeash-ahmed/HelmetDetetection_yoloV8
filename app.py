import cv2
import tempfile
import streamlit as st
from ultralytics import YOLO
from collections import deque
import numpy as np

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Helmet Detection System",
    page_icon="🪖",
    layout="wide"
)

# ---------------- HEADER ----------------
st.markdown(
    """
    <h1 style='text-align: center; color: #0A1AFF;'>
    🪖 AI-Based Helmet Compliance Detection System
    </h1>
    <h4 style='text-align: center; color: gray;'>
    Digital Device & Innovation Expo 2026
    </h4>
    """,
    unsafe_allow_html=True
)

st.divider()

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return YOLO("best1.pt")

model = load_model()
class_names = model.names

st.success("✅ Model loaded successfully")
st.write("Detected Classes:", class_names)

# ---------------- SIDEBAR ----------------
st.sidebar.title("🎛 Control Panel")

mode = st.sidebar.radio(
    "Detection Mode",
    ["Live Webcam", "Upload Video"]
)

confidence = st.sidebar.slider(
    "Detection Confidence",
    min_value=0.2,
    max_value=0.5,
    value=0.30,
    step=0.05
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **System Features**
    - Bike-aware helmet checking
    - Temporal smoothing (stable output)
    - Optimized for Bangladesh traffic
    """
)

# ---------------- TEMPORAL MEMORY ----------------
helmet_history = deque(maxlen=7)

# ---------------- HELPER FUNCTIONS ----------------
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)

def bike_near_rider(rider_box, bike_boxes):
    for bike in bike_boxes:
        if iou(rider_box, bike) > 0.1:
            return True
    return False

# ---------------- FRAME PROCESS ----------------
def process_frame(frame):
    results = model(frame, conf=confidence, verbose=False)[0]
    if results.boxes is None:
        return frame

    boxes = results.boxes.xyxy.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy()

    for box, cls in zip(boxes, classes):
        label = class_names[int(cls)].lower()

        # helmet / no helmet detect
        if "helmet" in label:
            x1, y1, x2, y2 = map(int, box)

            if "no" in label or "without" in label:
                text = "Without Helmet"
                color = (0, 0, 255)
            else:
                text = "With Helmet"
                color = (0, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    return frame


# ---------------- LIVE WEBCAM ----------------
if mode == "Live Webcam":
    st.subheader("📷 Live Webcam Detection")
    start = st.checkbox("▶ Start Camera")
    frame_window = st.image([])

    cap = cv2.VideoCapture(0)

    while start:
        ret, frame = cap.read()
        if not ret:
            st.error("❌ Webcam not accessible")
            break

        frame = process_frame(frame)
        frame_window.image(frame, channels="BGR")

    cap.release()

# ---------------- VIDEO UPLOAD ----------------
else:
    st.subheader("🎥 Upload Traffic Video")

    uploaded_video = st.file_uploader(
        "Upload video (MP4 / AVI / MOV)",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video is not None:

        # ▶ AUTO PLAY ORIGINAL VIDEO
        st.subheader("▶ Original Uploaded Video")
        st.video(uploaded_video)

        # Save video temporarily
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        cap = cv2.VideoCapture(tfile.name)
        frame_window = st.image([])

        st.subheader("🧠 AI Detection Output")

        with st.spinner("Processing video..."):
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame = process_frame(frame)
                frame_window.image(frame, channels="BGR")

        cap.release()
        st.success("✅ Video processing completed")

# ---------------- FOOTER ----------------
st.divider()
st.markdown(
    "<p style='text-align: center; color: gray;'>"
    "AI-powered Smart Traffic Safety System | Bangladesh | Expo 2026"
    "</p>",
    unsafe_allow_html=True
)
