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


def valid_quad(q, w, h):
    # q = 4 ordered corners (tl, tr, br, bl) on the small image of size w x h
    m = 0.02 * max(w, h)
    if (q[:, 0] < m).any() or (q[:, 0] > w - m).any() or (q[:, 1] < m).any() or (q[:, 1] > h - m).any():
        return False                          # the whole page must sit inside the frame
    for i in range(4):                        # corners should be roughly right angles
        a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        cosang = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)
        if abs(cosang) > 0.5:                 # outside roughly 60-120 degrees
            return False
    top, bottom = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])
    left, right = np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])
    if min(top, bottom) / max(top, bottom) < 0.6 or min(left, right) / max(left, right) < 0.6:
        return False                          # opposite sides should be similar in length
    return True


def find_document(arr):
    h, w = arr.shape[:2]
    scale = 500 / max(h, w)
    small = cv2.resize(arr, None, fx=scale, fy=scale)
    sh, sw = small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (7, 7), 0)
    area_img = sh * sw
    k = np.ones((5, 5), np.uint8)

    # different ways of separating the page from the background
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks = [
        cv2.morphologyEx(otsu, cv2.MORPH_OPEN, k),                      # bright page, darker desk
        cv2.morphologyEx(cv2.bitwise_not(otsu), cv2.MORPH_OPEN, k),     # dark page, brighter desk
        cv2.morphologyEx(
            cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 71, -5),
            cv2.MORPH_CLOSE, k, iterations=2),                          # uneven lighting
    ]
    for lo, hi in ((30, 100), (50, 150)):                               # edges, outlines filled in
        e = cv2.morphologyEx(cv2.Canny(gray, lo, hi), cv2.MORPH_CLOSE, k, iterations=3)
        cs, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(e)
        cv2.drawContours(filled, cs, -1, 255, -1)
        masks.append(filled)

    for m in masks:
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            if hull_area < 0.15 * area_img or hull_area > 0.90 * area_img:
                continue                      # too small, or nearly the whole frame
            peri = cv2.arcLength(hull, True)
            for eps in (0.02, 0.03, 0.04, 0.05):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4:
                    quad = order_points(approx.reshape(4, 2))
                    if valid_quad(quad, sw, sh):
                        return quad / scale
                    break
            # fallback: nearly rectangular blob, use its tilted bounding box
            rect = cv2.minAreaRect(hull)
            if rect[1][0] * rect[1][1] > 0 and hull_area / (rect[1][0] * rect[1][1]) > 0.85:
                quad = order_points(cv2.boxPoints(rect))
                if valid_quad(quad, sw, sh):
                    return quad / scale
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
        self.smooth = None       
        self.missed = 0          

    def recv(self, frame):
        img = frame.to_ndarray(format="rgb24")
        found = find_document(img)

        if found is not None:
            self.missed = 0
            if self.smooth is None or np.abs(found - self.smooth).max() > 0.15 * max(img.shape[:2]):
                self.smooth = found.astype("float32")          
            else:
                self.smooth = (0.8 * self.smooth + 0.2 * found).astype("float32")   
        else:
            self.missed += 1
            if self.missed > 10:                               
                self.smooth = None

        corners = None if self.smooth is None else self.smooth.copy()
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
st.info(
    "**Disclaimer & Limitations:**  \n"
    "- **English Only:** This model is trained exclusively on English handwriting and does not work well with other languages.  \n"
    "- **Not for Official Use:** This OCR doesnt not guarentee 100% accuracy and can misread characters."
)

try:
    with st.spinner("Loading OCR handwriting Model"):
        ocr = get_ocr_model()
except Exception as e:
    st.error(f"Model failed to load {e}")
    st.stop()

tab_cam, tab_upload = st.tabs(["Camera", "Upload Image"])

with tab_cam:
    stun_url = "stun:" + ".".join(["stun", "l", "google", "com"]) + ":19302"
    ctx = webrtc_streamer(
        key="scanner",
        video_processor_factory=ScannerProcessor,
        rtc_configuration={"iceServers": [{"urls": [stun_url]}]},
        media_stream_constraints={"video": True, "audio": False},
    )
    st.caption("Line the page up until the green outline appears, then press Capture.")
    if st.button("Capture", type="primary", disabled=not (ctx and ctx.video_processor and ctx.state.playing)):
        proc: ScannerProcessor = ctx.video_processor #type:ignore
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