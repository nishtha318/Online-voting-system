import cv2
import pickle
import numpy as np
import os

# --- Directory Setup ---
if not os.path.exists('data/'):
    os.makedirs('data/')

# --- Camera (MacBook fix + faster resolution) ---
video = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
video.set(cv2.CAP_PROP_FRAME_WIDTH, 320)   # faster
video.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)  # faster

# --- Face Detection ---
facedetect = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

faces_data = []

# ---------------------------
# NEW: Ask for Name + Aadhaar
# ---------------------------
person_name = input("Enter person's name: ")
aadhar = input("Enter Aadhaar number: ")

# store as "Name|Aadhaar"
name = f"{person_name}|{aadhar}"

# ---------------------------
framesTotal = 50
captureEvery = 1
counter = 0

# --- Capture Loop ---
while True:
    ret, frame = video.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.1, 3)

    cv2.putText(frame, f"Captured: {len(faces_data)}/{framesTotal}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    if len(faces) == 0:
        cv2.imshow("frame", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        if counter % captureEvery == 0 and len(faces_data) < framesTotal:
            face = frame[y:y + h, x:x + w]
            face = cv2.resize(face, (100, 100))
            faces_data.append(face)

        counter += 1

    cv2.imshow("frame", frame)

    if len(faces_data) >= framesTotal:
        break

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
video.release()
cv2.destroyAllWindows()

faces_data = np.asarray(faces_data)
faces_data = faces_data.reshape(len(faces_data), -1)

# Save this user's face data
with open(f"data/{aadhar}.pkl", "wb") as f:
    pickle.dump(faces_data, f)

# Save/update names list
if 'names.pkl' not in os.listdir('data/'):
    names = [name] * len(faces_data)
else:
    with open("data/names.pkl", "rb") as f:
        names = pickle.load(f)
    names.extend([name] * len(faces_data))

with open("data/names.pkl", "wb") as f:
    pickle.dump(names, f)

# Save/update faces dataset
if 'faces_data.pkl' not in os.listdir('data/'):
    all_faces_data = faces_data
else:
    with open("data/faces_data.pkl", "rb") as f:
        all_faces_data = pickle.load(f)
    all_faces_data = np.vstack((all_faces_data, faces_data))

with open("data/faces_data.pkl", "wb") as f:
    pickle.dump(all_faces_data, f)
