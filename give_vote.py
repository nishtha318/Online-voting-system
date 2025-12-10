# give_vote.py
from sklearn.neighbors import KNeighborsClassifier
import cv2
import pickle
import numpy as np
import os
import csv
import time
from datetime import datetime

# macOS text-to-speech helper
def speak(text):
    os.system('say "{}"'.format(text.replace('"', '')))

# Check if voter (by aadhaar) has already voted
def has_voted_by_aadhar(aadhar, csv_path='voting_records.csv'):
    if not os.path.isfile(csv_path):
        return False
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        next(reader, None)  # Skip header if present
        for row in reader:
            if len(row) > 1 and row[1] == aadhar:
                return True
    return False

# Append vote to CSV (stores name + aadhaar)
def record_vote(name, aadhar, vote, csv_path='voting_records.csv'):
    file_exists = os.path.isfile(csv_path)
    current_date = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['NAME', 'AADHAAR', 'VOTE', 'DATE', 'TIME'])
        writer.writerow([name, aadhar, vote, current_date, current_time])

# -------------------------
# Setup camera
# -------------------------
video = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)  # macOS backend
# optional: reduce resolution for speed
video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Face detector
facedetect = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Ensure data folder exists
if not os.path.exists('data/'):
    os.makedirs('data/')

# Load dataset
with open('data/names.pkl', 'rb') as f:
    LABELS = pickle.load(f)

with open('data/faces_data.pkl', 'rb') as f:
    FACES = pickle.load(f)

# Train KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(FACES, LABELS)

# Voting options
CANDIDATES = ['Candidate A', 'Candidate B', 'Candidate C', 'Candidate D']

# State variables
voter_recognized = False
voter_name = None
voter_aadhar = None
voting_mode = False
selected_vote = None

print("Voting System Started")
print("Press 'q' to quit")
print("Voting options: Press 1, 2, 3, or 4 to vote for candidates")

while True:
    ret, frame = video.read()
    if not ret:
        cv2.waitKey(1)
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3, 5)

    # Use camera frame as UI background (no external background image)
    display = frame.copy()

    # If no face detected, show waiting message
    if len(faces) == 0:
        cv2.putText(display, "Please position your face", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        voter_recognized = False
        voting_mode = False
    else:
        # Process only the first detected face to keep flow simple
        (x, y, w, h) = faces[0]
        cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Only run recognition when we are not already in voting mode for the same person
        if not voter_recognized:
            face = frame[y:y+h, x:x+w]
            face_resized = cv2.resize(face, (100, 100)).flatten().reshape(1, -1)

            full_label = knn.predict(face_resized)[0]  # expected "Name|Aadhaar"
            if "|" in full_label:
                person_name, aadhar = full_label.split("|", 1)
            else:
                person_name = full_label
                aadhar = ""

            voter_name = person_name
            voter_aadhar = aadhar

            # Check by aadhaar if possible, otherwise fallback to name check
            already = False
            if aadhar:
                already = has_voted_by_aadhar(aadhar)
            else:
                # fallback: check by name
                already = has_voted_by_aadhar(person_name)  # will generally be false; keep for safety

            if already:
                cv2.putText(display, f"Welcome {voter_name}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
                cv2.putText(display, "You have already voted!", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                voter_recognized = True
                voting_mode = False
            else:
                # New voter: greet once and enable voting
                speak(f"Welcome {voter_name}. Please select your vote")
                voter_recognized = True
                voting_mode = True

        # If recognized or in voting mode, show options UI
        if voter_recognized:
            cv2.putText(display, "Welcome " + (voter_name or "Guest"), (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            if voting_mode:
                cv2.putText(display, "Select your vote:", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                y_offset = 130
                for i, candidate in enumerate(CANDIDATES, 1):
                    cv2.putText(display, f"{i}. {candidate}", (20, y_offset),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    y_offset += 40

    cv2.imshow("Voting System", display)

    # Handle keyboard input
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    # Handle vote selection (only if in voting mode and voter recognized)
    if voting_mode and voter_recognized and (voter_aadhar or voter_name):
        if key == ord('1'):
            selected_vote = CANDIDATES[0]
        elif key == ord('2'):
            selected_vote = CANDIDATES[1]
        elif key == ord('3'):
            selected_vote = CANDIDATES[2]
        elif key == ord('4'):
            selected_vote = CANDIDATES[3]

        # If vote selected, save it
        if selected_vote:
            record_vote(voter_name, voter_aadhar, selected_vote)
            speak("Thank you for voting")
            print(f"Vote recorded: {voter_name} ({voter_aadhar}) voted for {selected_vote}")

            # Reset for next voter
            selected_vote = None
            voting_mode = False
            voter_recognized = False
            voter_name = None
            voter_aadhar = None
            time.sleep(1)  # brief pause to avoid immediate re-detection

video.release()
cv2.destroyAllWindows()
