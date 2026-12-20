## Installation & Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd handwriting_to_text
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install streamlit streamlit-webrtc av torch torchvision transformers opencv-python-headless Pillow numpy
   ```
   *(Or install directly from the requirements file: `pip install -r requirements.txt`)*

4. **Run the Streamlit app:**
   ```bash
   streamlit run main.py
   ```
