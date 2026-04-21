# Image Colorization API

This backend provides an API to colorize grayscale images using a pre-trained deep learning model based on OpenCV and Caffe.

## Structure
- `main.py`: The FastAPI server entry point.
- `models/`: Directory containing the Caffe `.prototxt` and `.caffemodel` files, as well as `pts_in_hull.npy`.
- `utils/colorizer.py`: Logic for image colorization using the pre-trained model.

## Setup

1. Make sure you have Python 3.8+ installed.
2. Create and activate a virtual environment:
   ```powershell
   # Windows
   python -m venv venv
   .\venv\Scripts\activate
   ```
   ```bash
   # Linux/macOS
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install the dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Running the Server

Start the API server using uvicorn:
```powershell
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

## API Endpoints

### `GET /`
Check API status.

### `POST /colorize`
Upload an image (`file` parameter, multipart/form-data) to get a colorized JPEG in return.
