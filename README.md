# Live Attendance System by Face Detection

A face recognition attendance system built for the Programming for AI lab final project. It detects faces, converts them into FaceNet embeddings, and classifies them with an SVM. A live webcam app then recognizes people and marks their attendance.


## Table of Contents
1. [Overview](#overview)
2. [Pipeline](#pipeline)
3. [Project Structure](#project-structure)
4. [Tech Stack](#tech-stack)
5. [Dataset](#dataset)
6. [Installation](#installation)
7. [Usage](#usage)
8. [Implementation Details](#implementation-details)
9. [Attendance Output](#attendance-output)
10. [Results](#results)
11. [Limitations](#limitations)
12. [Future Work](#future-work)

---

## Overview
The system recognizes people from a live camera feed and records who is present. Anyone outside the training dataset is labeled **Unknown**.

## Pipeline

```
Image -> MTCNN face detection -> Crop and resize to 160x160
      -> FaceNet embedding (512-D) -> Linear SVM classifier
      -> Probability >= 0.6 ? Name : "Unknown"
      -> Mark "Present" in attendance.csv
```

## Project Structure

```
.
├── Lab_Final_Project_Face_Recognition_Attendance.ipynb   # Phases 1-3 (Google Colab)
├── main.py                                               # Real-time recognition (OpenCV window)
├── haarcascade_frontalface_default.xml                   # Face detector for the live app
├── faces_embeddings_done_4classes.npz                    # Saved embeddings + labels (generated)
├── svm_model_160x160.pkl                                 # Trained SVM model (generated)
├── recognized_persons.txt                                # Roll numbers allowed for attendance
├── attendance.csv                                        # Attendance output (generated)
└── dataset/
    ├── SP22-BAI-016/
    ├── SP22-BAI-024/
    ├── SP22-BAI-051/
    └── sir_ahmed_qasim/
```

## Tech Stack
- Python 3.10
- OpenCV, NumPy, Matplotlib
- TensorFlow / Keras
- MTCNN: face detection while building the dataset
- Haar Cascade: face detection in the live app
- keras-facenet: 512-D face embeddings
- scikit-learn: LabelEncoder, SVM
- Flask and Flask-SocketIO: web interface for the final app
- Google Colab and PyCharm

## Dataset
- One folder per person; the folder name is the class label.
- 4 classes: three students and one teacher (`sir_ahmed_qasim`).
- Between 6 and 12 images per class.
- Images have different sizes (for example about 1200x1600 and 960x1280).
- Images are kept on Google Drive at `MyDrive/face_recognition/dataset`.

## Installation

```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

pip install mtcnn keras-facenet opencv-python numpy tensorflow scikit-learn matplotlib flask flask-socketio
```

## Usage

### Step 1: Train (Google Colab)
1. Upload the dataset to `MyDrive/face_recognition/dataset`.
2. Open the notebook in Colab and run all cells.
3. Download the two generated files:
   - `faces_embeddings_done_4classes.npz`
   - `svm_model_160x160.pkl`
4. Put them in the project folder, next to `main.py`.

### Step 2: Run the live app
Update the file paths at the top of `main.py` first. They currently point to a local Windows folder.

```bash
python main.py
```

- The webcam opens and each detected face gets a box and a name label.
- Every 5th frame is processed to keep the video smooth.
- Press `Esc` to quit.

### Step 3: Web version (Flask)
The notebook's Phase 4 wraps the same recognition in a Flask app:
- `/` serves the page (`templates/index.html`).
- `/video_feed` streams the processed video.
- A SocketIO notification such as "SP22-BAI-009 marked as present!" is sent the first time someone is recognized.

```bash
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

## Implementation Details

### Phase 1: Manual preprocessing
- Read an image with OpenCV and convert BGR to RGB.
- EDA: class distribution, pixel intensity histogram, color channel distribution and image shapes.
- Detect a face with MTCNN, draw its bounding box, then crop and resize it to 160x160.

### Phase 2: Automated preprocessing
The `FACELOADING` class automates the manual steps:
- `extract_face()` reads an image, detects the face, crops it and resizes it.
- `load_faces()` goes through a folder and skips images that fail.
- `load_classes()` loads every class and assigns labels from folder names.
- `plot_images()` shows the extracted faces for a visual check.

### Phase 3: Model training
- FaceNet turns each 160x160 face into a 512-D embedding.
- Embeddings and labels are saved to `faces_embeddings_done_4classes.npz`.
- Labels are encoded with `LabelEncoder`, and data is split with `train_test_split` (`random_state=17`).
- The classifier is `SVC(kernel='linear', probability=True)`.
- The model is saved with `pickle` as `svm_model_160x160.pkl`.
- A test image of the teacher was correctly predicted as `sir_ahmed_qasim`.

### Phase 4: Local deployment
- Faces are found with a Haar Cascade (`detectMultiScale(gray, 1.3, 5)`).
- Each face is cropped, resized to 160x160, embedded, and classified with `predict_proba`.
- If the highest probability is **0.6 or more**, the person is identified. Otherwise the label is **Unknown**.
- In the Flask version, a person listed in `recognized_persons.txt` is marked **Present** once per session.

## Attendance Output
`attendance.csv` is created at startup. Everyone listed in `recognized_persons.txt` starts as **Absent**.

| Name | Status |
|------|--------|
| SP22-BAI-016 | Present |
| SP22-BAI-024 | Absent |
| SP22-BAI-051 | Absent |

## Results
- Training accuracy: **1.0 (100%)**.
- The dataset has only about 38 images, so this does not show how well the model works on new faces.
- Unknown people are rejected using the 0.6 confidence threshold.

## Limitations
- Very small dataset; only 4 people can be recognized.
- Lighting, head pose, glasses and caps affect accuracy.
- Haar Cascade misses faces more often than MTCNN.
- No liveness detection, so a photo could fool the system.
- Attendance has no timestamps and is stored only in a CSV file.

## Future Work
- Collect more images per person in varied conditions.
- Use MTCNN or a similar deep detector in the live app.
- Add liveness detection against photo spoofing.
- Store attendance with timestamps in a database.
- Add an admin dashboard and support for more classes.

## Acknowledgements
Thanks to Sir Hafiz Syed Ahmed Qasim for his guidance.

## License
For educational use.
