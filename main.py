import threading
import time

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

from pathlib import Path
from PIL import Image, ImageOps
from trocr_pipeline import HandwritingOCR

st.set_page_config(page_title="Handwriting OCR", page_icon="📝", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = "microsoft/trocr-base-handwritten" #Original wasn't working on my laptop


#---DOCUMENT SCANNER---
def order_points(pts):
    pts = np.array(pts, dtype="float32")
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype="float32")


def find_document(arr):
    h, w = arr.shape[:2]
    scale = 500 / max(h, w)
    small = cv2.resize(arr, None, fx=scale, fy=scale)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 0.2 * small.shape[0] * small.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if (len(approx) == 4 and cv2.isContourConvex(approx)
                and cv2.contourArea(approx) > min_area):
            return order_points(approx.reshape(4, 2) / scale)
    return None


def warp_document(arr, corners):
    tl, tr, br, bl = corners
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                   dtype="float32")
    matrix = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(arr, matrix, (width, height))


def scan_document(pil_img):
    arr = np.array(pil_img)
    corners = find_document(arr)
    if corners is None:
        return pil_img
    return Image.fromarray(warp_document(arr, corners))


class ScannerProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None     
        self.corners = None

    def recv(self, frame):
        img = frame.to_ndarray(format="rgb24")
        corners = find_document(img)
        with self.lock:
            self.latest_frame = img.copy()
            self.corners = corners
        shown = img.copy()
        if corners is not None:
            cv2.polylines(shown, [corners.astype(np.int32)], True, (0, 255, 0), 4)
        return av.VideoFrame.from_ndarray(shown, format="rgb24")

@st.cache_resource
def get_ocr_model() -> HandwritingOCR:
    return HandwritingOCR(MODEL_DIR)

def run_ocr(scanned):
    with st.spinner("Reading handwriting..."):
        try:
            st.session_state.scanned_image = scanned
            st.session_state.extracted_text = ocr.predict_paragraph(scanned)
            st.success("Conversion Successful!")
        except Exception as e:
            st.error(f"Model error:{e}")

if "extracted_text" not in st.session_state:
    st.session_state.extracted_text = ""
if "last_processed_id" not in st.session_state:
    st.session_state.last_processed_id = None
if "scanned_image" not in st.session_state:
    st.session_state.scanned_image = None

st.title("Handwriting OCR Converter")
st.write("Scan Handwriting or Document to be converted to text")

try:
    with st.spinner("Loading OCR handwriting Model"):
        ocr = get_ocr_model()
except Exception as e:
    st.error(f"Model failed to load {e}")
    st.stop()

tab_cam, tab_upload = st.tabs(["Camera", "Upload Image"])

with tab_cam:
    ctx = webrtc_streamer(
        key="scanner",
        video_processor_factory=ScannerProcessor,
        media_stream_constraints={"video": True, "audio": False},
    )
    st.caption("Line the page up until the green outline appears, then press Capture.")
    if st.button("Capture", type="primary", disabled=not (ctx.video_processor and ctx.state.playing)):
        proc = ctx.video_processor
        with proc.lock:
            frame = None if proc.latest_frame is None else proc.latest_frame.copy()
            corners = proc.corners
        if frame is None:
            st.warning("No camera frame yet, try again.")
        else:
            if corners is not None:
                frame = warp_document(frame, corners)
            run_ocr(Image.fromarray(frame))

with tab_upload:
    uploaded_file = st.file_uploader("Choose an Image", type=["png", "jpg", "jpeg", "bmp"])
    if uploaded_file is not None:
        upload_id = f"upload_{uploaded_file.name}_{uploaded_file.size}"
        if upload_id != st.session_state.last_processed_id:
            img = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
            run_ocr(scan_document(img))
            st.session_state.last_processed_id = upload_id
    else:
        st.session_state.last_processed_id = None

if st.session_state.scanned_image is not None:
    with st.expander("Scanned page (what the model received)"):
        st.image(st.session_state.scanned_image)

st.divider()
st.subheader("Scanned Text")

with st.form("editing_text_form"):
    edited_text = st.text_area(
        "Edit your converted text below:",
        value=st.session_state.extracted_text,
        height=200,
        placeholder="Scanned text will be displayed here..."
    )
    submitted = st.form_submit_button("Confirm", type="primary")
    if submitted:
        st.session_state.extracted_text = edited_text

if st.session_state.extracted_text.strip():
    st.caption("One-click copy box:")
    st.code(st.session_state.extracted_text, language=None)
    st.download_button(
        label="Download as .txt",
        data=st.session_state.extracted_text,
        file_name="converted_text.txt",
        mime="text/plain",
    )