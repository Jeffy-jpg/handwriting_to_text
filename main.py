import streamlit as st

from pathlib import Path
from PIL import Image
from trocr_pipeline import HandwritingOCR

st.set_page_config(
    page_title="Handwriting OCR",
    page_icon="📝",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = "microsoft/trocr-base-handwritten" #Original wasn't working on my laptop

@st.cache_resource
def get_ocr_model() -> HandwritingOCR:
    return HandwritingOCR(MODEL_DIR)

if "extracted_text" not in st.session_state:
    st.session_state.extracted_text = ""

if "last_processed_id" not in st.session_state:
    st.session_state.last_processed_id = None
    st.title = "Handwriting OCR Converter"
    st.write("Scan Handwriting or Document to be converted to text")

try:
    with st.spinner("Loading OCR handwiritng Model"):
        ocr = get_ocr_model()
except Exception as e:
    st.error(f"Model failed to load {e}")
    st.stop()

tab_cam, tab_upload = st.tabs(["Camera", "Upload Image"])

selected_image: Image.Image | None = None
image_id:str | None = None

with tab_cam:
    cam_photo = st.camera_input("Capture from camera")
    if cam_photo is not None:
        selected_image = Image.open(cam_photo).convert("RGB")
        image_id = f"cam_{cam_photo.name}_{cam_photo.size}"

with tab_upload:
    uploaded_file = st.file_uploader(
        "Choose an Image",
        type=["png", "jpg", "jpeg", "bmp"],
    )
    if uploaded_file is not None:
        selected_image = Image.open(uploaded_file).convert("RGB")
        image_id = f"upload_{uploaded_file.name}_{uploaded_file.size}"

if selected_image is not None and image_id != st.session_state.last_processed_id:
    with st.spinner("Reading handwriting..."):
        try:
            st.session_state.extracted_text = ocr.predict_paragraph(selected_image)
            st.session_state.last_processed_id = image_id
            st.success("Conversion Successful!")
        except Exception as e:
            st.error(f"Model error:{e}")
elif selected_image is None:
    st.session_state.last_processed_id = None

st.divider()
st.subheader("Scanned Text")

with st.form("editing_text_form"):
    edited_text = st.text_area(
        "Edit your converted text below:", 
        value = st.session_state.extracted_text,
        height= 200,
        placeholder="Scanned text will be displayed here..."
    )
    submitted = st.form_submit_button("Confirm", type = "primary")
    if submitted:
        st.session_state.extracted_text = edited_text

if st.session_state.extracted_text.strip():
    st.caption("One-click copy box:")
    st.code(st.session_state.extracted_text, language= None)
    st.download_button(
        label= "Download as .txt",
        data=st.session_state.extracted_text,
        file_name="converted_text.txt",
        mime="text/plain",
    )