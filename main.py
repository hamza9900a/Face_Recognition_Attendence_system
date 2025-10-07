# import ssl
import cv2 as cv
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
import pickle
from keras_facenet import FaceNet
# import urllib.request
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


# ssl._create_default_https_context = ssl._create_unverified_context

facenet = FaceNet()
faces_embeddings = np.load("D:/UNI/4th semester/programming for ai/lab final project/files/faces_embeddings_done_4classes.npz")
Y = faces_embeddings['arr_1']
encoder = LabelEncoder()
encoder.fit(Y)
haarcascade = cv.CascadeClassifier("haarcascade_frontalface_default.xml")
model = pickle.load(open("D:/UNI/4th semester/programming for ai/lab final project/files/svm_model_160x160.pkl", 'rb'))

cap = cv.VideoCapture(0)

frame_skip = 5  # Process every 5th frame
count = 0

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    if count % frame_skip == 0:
        rgb_img = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        gray_img = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        faces = haarcascade.detectMultiScale(gray_img, 1.3, 5)

        for x, y, w, h in faces:
            img = rgb_img[y:y + h, x:x + w]
            img = cv.resize(img, (160, 160))
            img = np.expand_dims(img, axis=0)

            # Get the facial embeddings using FaceNet
            ypred = facenet.embeddings(img)

            # Make predictions using the trained SVM model
            face_probabilities = model.predict_proba(ypred)

            # Get the class label with the highest probability
            predicted_class = np.argmax(face_probabilities)

            # Get the probability of the predicted class
            max_probability = np.max(face_probabilities)

            # Set a threshold for classifying as "Unknown"
            confidence_threshold = 0.6

            # Check if the maximum probability is below the threshold
            if max_probability >= confidence_threshold:
                final_name = encoder.inverse_transform([predicted_class])[0]
            else:
                # Set predicted class to "Unknown"
                final_name = "Unknown"

            cv.rectangle(frame, (x,y), (x+w,y+h), (255.0,255), 10)
            cv.putText(frame, str(final_name), (x,y-10), cv.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3, cv.LINE_AA)
            cv.imshow("Face Recognition:", frame)
            if cv.waitKey(1) & ord('q') == 27:
                break

cap.release()
cv.destroyAllWindows()



