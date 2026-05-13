# Face Detection System using Python (Haar Cascade + MTCNN)

##  Overview
This project is a real-time face detection system built using Python and OpenCV.  
It supports **two detection methods**:
- Haar Cascade Classifier (fast traditional method)
- MTCNN(Multi-task Cascaded Convolutional Neural Network)

The system uses a webcam to detect faces in real-time and allows switching between detection methods using keyboard controls.

---

##  Features
- Real-time face detection using webcam
- Two detection modes:
  - Haar Cascade (fast)
  - MTCNN CNN (more accurate)
- Live switching between models during runtime
- Displays number of detected faces on screen
- Draws bounding boxes around detected faces

---

##  Tech Stack
- Python
- OpenCV
- NumPy
- MTCNN (TensorFlow/Keras backend)

---

##  How to Run
### 1. Install dependencies
pip install opencv-python numpy mtcnn
python face_detection.py
