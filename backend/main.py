from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
from utils.colorizer import ImageColorizer
import io

app = FastAPI(title="Image Colorization API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    colorizer = ImageColorizer(models_dir="models")
except Exception as e:
    print(f"Error loading models: {e}")
    colorizer = None

@app.get("/")
def read_root():
    return {"status": "ok", "message": "Image Colorization API is running. POST to /colorize with a grayscale image."}

@app.post("/colorize")
async def colorize_image(file: UploadFile = File(...)):
    if colorizer is None:
        raise HTTPException(status_code=500, detail="Models failed to load. Please check the 'models' directory.")
        
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        # Process the image
        colorized_img = colorizer.colorize(img)
        
        # Encode back to JPEG
        _, encoded_img = cv2.imencode('.jpg', colorized_img)
        return Response(content=encoded_img.tobytes(), media_type="image/jpeg")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image processing failed: {str(e)}")
