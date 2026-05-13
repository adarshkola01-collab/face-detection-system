import cv2
import numpy as np
from mtcnn import MTCNN

class FaceDetector:
    def __init__(self):

        # Haar Cascade
        self.haar_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        # MTCNN detector
        self.mtcnn_detector = MTCNN()

    # Haar detection
    def detect_haar(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = self.haar_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        return faces

    # CNN detection
    def detect_cnn(self, image):

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = self.mtcnn_detector.detect_faces(rgb_image)

        faces = []

        for result in results:

            x, y, w, h = result['box']

            faces.append((x, y, w, h))

        return faces

    # Draw rectangles
    def draw_faces(self, image, faces, color=(0, 255, 0), thickness=2):

        for (x, y, w, h) in faces:

            cv2.rectangle(
                image,
                (x, y),
                (x+w, y+h),
                color,
                thickness
            )

        return image

    # Webcam function
    def run_webcam(self):

        cap = cv2.VideoCapture(0)

        method = 'haar'

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # Haar mode
            if method == 'haar':

                faces = self.detect_haar(frame)

                color = (255, 0, 0)

            # CNN mode
            else:

                faces = self.detect_cnn(frame)

                color = (0, 255, 0)

            # Draw faces
            frame = self.draw_faces(frame, faces, color)

            # Text on screen
            cv2.putText(
                frame,
                f"Method: {method.upper()} | Faces: {len(faces)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.imshow("Face Detection", frame)

            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF

            if key == ord('h'):
                method = 'haar'

            elif key == ord('m'):
                method = 'cnn'

            elif key == ord('q'):
                break

        cap.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":

    print("Starting Face Detection")

    print("Press h for Haar Cascade")

    print("Press m for MTCNN CNN")

    print("Press q to Quit")

    detector = FaceDetector()

    detector.run_webcam()