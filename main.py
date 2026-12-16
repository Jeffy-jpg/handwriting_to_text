import customtkinter as ctk
import tkinter as tk
from tkinter import *
import cv2
from PIL import Image as PILImage
from tkinter import filedialog, messagebox
import threading
from trocr_pipeline import HandwritingOCR
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "trocr-base-handwritten"

class App (ctk.CTk):

#---FUNCTIONS FOR THE BUTTONS AT THE BOTTOM OF THE TOP FRAME  
    def SetDefault(self):
        default_fg = ctk.ThemeManager.theme["CTkButton"]["fg_color"]
        default_hover = ctk.ThemeManager.theme["CTkButton"]["hover_color"]
        self.captured_image = None
        self.left_btn.configure(text='Capture [◉"]', command=self.ButtonSwap,
                                fg_color=default_fg, hover_color=default_hover)
        self.right_btn.configure(text="Upload 🢁", command=self.Upload,
                                 fg_color=default_fg, hover_color=default_hover)
        self.ResumeFeed()          

    def ResumeFeed(self):
        if self.cam is None:
            return
        self.PauseFeed()           
        self.feed_running = True
        self.UpdateFeed()

    def ButtonSwap(self):
        if not self.Capture():
            return
        self.ShowConfirmButtons()

    def ShowConfirmButtons(self):
        self.left_btn.configure(text="Cancel ⓧ", command=self.SetDefault,
                                fg_color="#E63946", hover_color="#B51724")
        self.right_btn.configure(text="Confirm ✔", command=self.ConfirmAction,
                                 fg_color="#28A745", hover_color="#218838")

    def ConfirmAction(self):
        image = self.captured_image
        if image is None:
            return
        if self.ocr is None:
            msg = self.ocr_error or "The model is still loading, try again in a few seconds."
            messagebox.showerror("Model not ready", msg)
            return
        self.ShowText("Processing...")
        self.left_btn.configure(state="disabled")
        self.right_btn.configure(state="disabled")
        self.result = None
        threading.Thread(target=self.PredictWorker, args=(image,), daemon=True).start()
        self.after(100, self.CheckResult) 

    def LoadModel(self):
        threading.Thread(target=self.LoadWorker, daemon=True).start()

    def LoadWorker(self):
        try:
            self.ocr = HandwritingOCR(MODEL_DIR)
            print("OCR model loaded")
        except Exception as e:
            self.ocr_error = str(e)
            print("OCR load failed:", e)
    
    def PredictWorker(self, image):
        try:
            self.result = ("ok", self.ocr.predict_paragraph(image))
        except Exception as e:
            self.result = ("err", str(e))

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

    def Upload(self):
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.captured_image = PILImage.open(path).convert("RGB")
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

    def ResumeFeed(self):
        if self.cam is not None and not self.feed_running:
            self.feed_running = True
            self.UpdateFeed()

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
        self.ocr = None
        self.ocr_error = None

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
        self.StartCamera()
        self.protocol("WM_DELETE_WINDOW", self.OnClose)
        self.LoadModel()
        
app = App()
app.mainloop()       