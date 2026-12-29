import cv2
import numpy as np
from tensorflow.keras.models import load_model
from pathlib import Path
from PIL import Image, ImageOps

class ToolClassifier:
    
    def __init__(
        self,
        model_path="models/baseline/keras_model.h5",
        labels_path="models/baseline/labels.txt"
    ):
        
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )
            
        if not self.labels_path.is_file():
            raise FileNotFoundError(
                f"Labels not found: {self.labels_path}"
            )
            
        self.model = load_model(
            str(self.model_path),
            compile=False
        )
        
        with open(self.labels_path, "r", encoding="utf-8") as file:
            self.labels = file.read().splitlines()
            
        print("AI model loaded succcessfully")
        print("Available classes:", self.labels)
        

    def preprocess_image(self, frame):

        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(rgb_image)

        image = ImageOps.fit(
            image,
            (224, 224),
            Image.Resampling.LANCZOS
        )

        image_array = np.asarray(image, dtype=np.float32)

        normalised_image = (image_array / 127.5) - 1

        input_data = np.expand_dims(normalised_image, axis=0)

        return input_data
    
    def predict(self, frame):

        input_data = self.preprocess_image(frame)

        predictions = self.model.predict(
            input_data,
            verbose=0
        )

        class_index = np.argmax(predictions[0])

        confidence = float(predictions[0][class_index])

        label = self.labels[class_index]

        label = label.split(" ", 1)[1]

        return label, confidence


if __name__ == "__main__":

    classifier = ToolClassifier()

    frame = cv2.imread(
        "data/training/spanner/spanner_001.jpg"
    )

    if frame is not None:

        label, confidence = classifier.predict(frame)

        print(f"Predicted tool: {label}")
        print(f"Confidence: {confidence:.2%}")

    else:
        print("Failed to load test image")
    