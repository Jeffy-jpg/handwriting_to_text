import streamlit as st

    def CheckResult(self):
        if self.result is None:                 # still running, check again shortly
            self.after(100, self.CheckResult)
            return
        kind, value = self.result
        self.left_btn.configure(state="normal")
        self.right_btn.configure(state="normal")
        if kind == "err":
            messagebox.showerror("Model error", value)
            self.ShowText("")
        else:
            self.ShowText(value)
        self.SetDefault()

    def Capture(self):
        if self.current_frame is None:
            messagebox.showerror("Camera error", "No camera feed available.")
            return False
        self.PauseFeed()
        self.captured_image = self.current_frame.copy()
        print("picture taken.")
        return True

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
            messagebox.showerror("Upload error", f"Could not open image:\n{e}")
            return
        self.PauseFeed()
        self.ShowImage(self.captured_image)
        print(f"Uploaded: {path}")
        self.ShowConfirmButtons()

    def ShowText(self, text):
        self.text_entry.delete("1.0", "end")
        self.text_entry.insert("1.0", text)

    def CopyText(self):
        text = self.text_entry.get("1.0", "end-1c")
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update()
        print("text successfully copied")

    def StartCamera(self):
        self.cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cam.isOpened():
            self.cam = None
            self.cam_label.configure(text="Camera not found")
            return
        self.feed_running = True
        self.UpdateFeed()

    def UpdateFeed(self):
        if not self.feed_running or self.cam is None:
            return
        ok, frame = self.cam.read()
        if ok:
            self.current_frame = PILImage.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            self.ShowImage(self.current_frame)
        self.feed_job = self.after(30, self.UpdateFeed)

    def PauseFeed(self):
        self.feed_running = False
        if self.feed_job is not None:
            self.after_cancel(self.feed_job)
            self.feed_job = None

    def ShowImage(self, pil_img):
        s = self.cam_display_frame._get_widget_scaling()      # Windows display scaling
        w = int(self.cam_display_frame.winfo_width() / s) - 4
        h = int(self.cam_display_frame.winfo_height() / s) - 4
        if w < 10 or h < 10:
            return
        scale = min(w / pil_img.width, h / pil_img.height)
        size = (int(pil_img.width * scale), int(pil_img.height * scale))
        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=size)
        self.cam_label.configure(image=ctk_img)
        self.cam_label.image = ctk_img 

    def OnClose(self):
        self.PauseFeed()
        if self.cam is not None:
            self.cam.release()
        self.destroy()

    #---MAIN APP---       
    def __init__(self):
        super().__init__()
        self.captured_image = None
        self.cam = None
        self.current_frame = None  
        self.feed_running = False
        self.feed_job = None

        self.title("Text Converter")
        self.geometry("1000x800")
        self.resizable(True, True)
        self._set_appearance_mode("dark")

        #----WINDOW CONFIGURATION----
        self.grid_columnconfigure(0, weight = 1)
        self.grid_rowconfigure(0, weight =2)
        self.grid_rowconfigure(1, weight =1)

        self.top = ctk.CTkFrame(self)
        self.top.grid(row=0, column=0, padx=10,
                           pady=10, sticky="nsew")

        self.bottom_row = ctk.CTkFrame(self)
        self.bottom_row.grid(row=1, column=0, padx=10,
                             pady=10, sticky="nsew")


        #---TOP PANEL GRID CONFIGURATION---
        self.top.grid_rowconfigure(0, weight=9)
        self.top.grid_rowconfigure(1, weight=1)
        self.top.grid_columnconfigure(0, weight=1)


        #---Camera Frame---
        #TODO CHANGE COLOUR
        self.cam_display_frame = ctk.CTkFrame(self.top, corner_radius= 0,
                                               fg_color= "red")
        self.cam_display_frame.grid(row=0, column=0, sticky="nsew")
        self.cam_display_frame.pack_propagate(False)

        #camera feed
        self.cam_label = ctk.CTkLabel(self.cam_display_frame, text="")
        self.cam_label.pack(expand=True, fill="both")

        self.ocr = None
        self.ocr_error = None
        self.result = None

        #---Button Frame
        self.cam_btn_frame = ctk.CTkFrame(self.top, corner_radius= 0,
                                          fg_color="transparent")
        self.cam_btn_frame.grid(row=1, column=0, sticky="nsew")

        #centers buttons at the bottom
        center_wrapper00 = ctk.CTkFrame(self.cam_btn_frame, corner_radius=0)
        center_wrapper00.pack(expand=True)

        #button to capture and swapped to button to cancel
        self.left_btn = ctk.CTkButton(center_wrapper00, text = 'Capture [◉"]',
                                             font=("arial", 20, "bold"), corner_radius=8,
                                             command=self.ButtonSwap)
        self.left_btn.pack(side=LEFT, ipadx = 20, ipady = 20, padx=(0, 10))

        #button to upload and then swapped to confirm
        self.right_btn = ctk.CTkButton(center_wrapper00, text="Upload 🢁", font=("arial", 20, "bold"), corner_radius=8,
                                       command=self.Upload)
        self.right_btn.pack(side=RIGHT, ipadx = 20, ipady = 20, padx=(10, 0)) 

        #---BOTTOM PANEL CONFIGURATION


        #using an imput frame so the text can be edited
        #TODO CHANGE COLOUR
        self.input_frame= ctk.CTkFrame(self.bottom_row, corner_radius= 0, fg_color="blue")
        self.input_frame.pack(side = TOP, fill= BOTH, expand=True)

        self.text_entry = ctk.CTkTextbox(self.input_frame,
                                       font=("arial", 12))
        self.text_entry.pack(fill = BOTH, expand = True)
        self.text_entry.insert("0.0", "Scanned will be displayed here...")


        #copy button at the bottom of the frame
        #TODO CHANGE COLOUR
        self.btn_frame= ctk.CTkFrame(self.bottom_row, corner_radius=0, fg_color="orange")
        self.btn_frame.pack(side=BOTTOM, fill= BOTH, expand=False)


        self.copy_btn=ctk.CTkButton(self.btn_frame, text = "Copy Text", font=("arial", 20, "bold"),
                                    command = self.CopyText)
        self.copy_btn.pack(pady=10, ipadx = 10, ipady = 10)
        self.LoadModel()
        self.StartCamera()
        self.protocol("WM_DELETE_WINDOW", self.OnClose)
        
app = App()
app.mainloop()       
