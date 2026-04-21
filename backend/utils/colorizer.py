import numpy as np
import cv2
import os

class ImageColorizer:
    def __init__(self, models_dir="models"):
        self.prototxt = os.path.join(models_dir, "colorization_deploy_v2.prototxt")
        self.model = os.path.join(models_dir, "colorization_release_v2.caffemodel")
        self.points = os.path.join(models_dir, "pts_in_hull.npy")
        
        if not all(os.path.exists(f) for f in [self.prototxt, self.model, self.points]):
            raise FileNotFoundError(f"One or more model files missing in {models_dir}")

        self.net = cv2.dnn.readNetFromCaffe(self.prototxt, self.model)
        self.pts = np.load(self.points)

        # Load cluster centers into the model
        class8 = self.net.getLayerId("class8_ab")
        conv8 = self.net.getLayerId("conv8_313_rh")

        self.pts = self.pts.transpose().reshape(2, 313, 1, 1)
        self.net.getLayer(class8).blobs = [self.pts.astype("float32")]
        self.net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]

    def colorize(self, image_input):
        """
        Colorizes a grayscale image.
        image_input can be a file path or a numpy array (BGR).
        """
        if isinstance(image_input, str):
            image = cv2.imread(image_input)
        else:
            image = image_input

        if image is None:
            raise ValueError("Invalid image input")

        scaled = image.astype("float32") / 255.0
        lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)

        L = lab[:, :, 0]
        L_resized = cv2.resize(L, (224, 224))
        L_resized -= 50

        self.net.setInput(cv2.dnn.blobFromImage(L_resized))
        ab = self.net.forward()[0, :, :, :].transpose((1, 2, 0))

        ab = cv2.resize(ab, (image.shape[1], image.shape[0]))

        L = lab[:, :, 0]
        colorized = np.concatenate((L[:, :, np.newaxis], ab), axis=2)

        colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
        colorized = np.clip(colorized, 0, 1)
        colorized = (255 * colorized).astype("uint8")

        return colorized
