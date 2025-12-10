# voting_backend_step1.py
import os
import csv
import time
from datetime import datetime
import pickle
import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

# -------------------------
# Configuration
# -------------------------
DATA_DIR = 'data'
NAMES_PKL = os.path.join(DATA_DIR, 'names.pkl')
FACES_PKL = os.path.join(DATA_DIR, 'faces_data.pkl')
VOTING_CSV = 'voting_records.csv'
CANDIDATES = ['Candidate A', 'Candidate B', 'Candidate C', 'Candidate D']
COL_NAMES = ['NAME', 'AADHAAR', 'VOTE', 'DATE', 'TIME']

# -------------------------
# Utilities
# -------------------------
def speak(text: str):
    os.system('say "{}"'.format(text.replace('"', '')))

# -------------------------
# Face Recognizer class
# -------------------------
class FaceRecognizer:
    """
    Loads the precomputed face data and trains a KNN once.
    """
    def __init__(self, names_pkl=NAMES_PKL, faces_pkl=FACES_PKL, n_neighbors=5):
        if not os.path.exists(names_pkl) or not os.path.exists(faces_pkl):
            raise FileNotFoundError("Required data files not found in 'data/'.")
        with open(names_pkl, 'rb') as f:
            self.labels = pickle.load(f)
        with open(faces_pkl, 'rb') as f:
            self.faces = pickle.load(f)
        self.knn = KNeighborsClassifier(n_neighbors=n_neighbors)
        self.knn.fit(self.faces, self.labels)

    def predict(self, face_image_flattened):
        """
        Returns the raw stored label (e.g. "Name|Aadhaar")
        """
        return self.knn.predict(face_image_flattened)[0]

# -------------------------
# Voter Manager class
# -------------------------
class VoterManager:
    """
    CSV storage: NAME, AADHAAR, VOTE, DATE, TIME
    has_voted_by_aadhar checks Aadhaar column.
    """
    def __init__(self, csv_path=VOTING_CSV):
        self.csv_path = csv_path
        if not os.path.isfile(self.csv_path):
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(COL_NAMES)

    def has_voted_by_aadhar(self, aadhar: str) -> bool:
        if not os.path.isfile(self.csv_path) or not aadhar:
            return False
        with open(self.csv_path, 'r') as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                # row[1] is Aadhaar column
                if len(row) > 1 and row[1] == aadhar:
                    return True
        return False

    def record_vote(self, name: str, aadhar: str, vote: str):
        current_date = datetime.now().strftime("%Y-%m-%d")
        current_time = datetime.now().strftime("%H:%M:%S")
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([name, aadhar, vote, current_date, current_time])

# -------------------------
# App Session class
# -------------------------
class AppSession:
    """
    Simple state machine to prevent repeated recognition until reset.
    """
    def __init__(self):
        self.state = 'idle'
        self.current_voter_name = None
        self.current_voter_aadhar = None
        self.state_timestamp = time.time()

    def set_state(self, new_state: str):
        self.state = new_state
        self.state_timestamp = time.time()

    def time_in_state(self):
        return time.time() - self.state_timestamp

# -------------------------
# Main loop (camera-only UI)
# -------------------------

def main():
    face_recognizer = FaceRecognizer()
    voter_manager = VoterManager()
    session = AppSession()

    facedetect = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    video = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

    # Optional: set resolution (adjust to your preference)
    video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Voting System (camera-only) started. Press 'q' to quit.")

    try:
        while True:
            ret, frame = video.read()
            if not ret:
                cv2.waitKey(1)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = facedetect.detectMultiScale(gray, 1.3, 5)

            display = frame.copy()

            # No face
            if len(faces) == 0:
                if session.state != 'idle':
                    session.set_state('idle')
                    session.current_voter_name = None
                    session.current_voter_aadhar = None
                cv2.putText(display, "Please position your face", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                # Process first face only
                (x, y, w, h) = faces[0]
                cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)

                # Only run recognition when idle
                if session.state == 'idle':
                    face_crop = frame[y:y+h, x:x+w]
                    face_resized = cv2.resize(face_crop, (100, 100)).flatten().reshape(1, -1)
                    full_label = face_recognizer.predict(face_resized)

                    # Split label into name and aadhaar
                    if "|" in full_label:
                        name, aadhar = full_label.split("|", 1)
                    else:
                        name = full_label
                        aadhar = ""

                    session.current_voter_name = name
                    session.current_voter_aadhar = aadhar
                    session.set_state('recognized')

                    # Check if already voted using Aadhaar if available
                    if aadhar and voter_manager.has_voted_by_aadhar(aadhar):
                        cv2.putText(display, f"Welcome {name}", (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
                        cv2.putText(display, "You have already voted!", (20, 80),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        # Reset state after informing
                        session.set_state('idle')
                        session.current_voter_name = None
                        session.current_voter_aadhar = None
                    else:
                        speak(f"Welcome {name}. Please select your vote.")
                        cv2.putText(display, f"Welcome {name}", (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
                        cv2.putText(display, "Select your vote:", (20, 80),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

                        y_offset = 130
                        for i, candidate in enumerate(CANDIDATES, 1):
                            cv2.putText(display, f"{i}. {candidate}", (20, y_offset),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                            y_offset += 40
                else:
                    # Already recognized - show UI and name
                    if session.current_voter_name:
                        name = session.current_voter_name
                        cv2.putText(display, f"Welcome {name}", (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

                        # Double-check if they voted in the meantime
                        if session.current_voter_aadhar and voter_manager.has_voted_by_aadhar(session.current_voter_aadhar):
                            cv2.putText(display, "You have already voted!", (20, 80),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                            session.set_state('idle')
                            session.current_voter_name = None
                            session.current_voter_aadhar = None
                        else:
                            cv2.putText(display, "Select your vote:", (20, 80),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                            y_offset = 130
                            for i, candidate in enumerate(CANDIDATES, 1):
                                cv2.putText(display, f"{i}. {candidate}", (20, y_offset),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                                y_offset += 40

            cv2.imshow("Voting System", display)

            # Keyboard handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

            # Accept votes when recognized
            if session.state == 'recognized' and session.current_voter_name:
                name = session.current_voter_name
                aadhar = session.current_voter_aadhar

                # only accept vote if not already recorded
                if not aadhar or not voter_manager.has_voted_by_aadhar(aadhar):
                    vote_selected = None
                    if key == ord('1'):
                        vote_selected = CANDIDATES[0]
                    elif key == ord('2'):
                        vote_selected = CANDIDATES[1]
                    elif key == ord('3'):
                        vote_selected = CANDIDATES[2]
                    elif key == ord('4'):
                        vote_selected = CANDIDATES[3]

                    if vote_selected:
                        session.set_state('voting')
                        voter_manager.record_vote(name, aadhar, vote_selected)
                        speak("Thank you for voting")
                        print(f"Vote recorded: {name} ({aadhar}) -> {vote_selected}")

                        # Reset session for next voter
                        session.set_state('idle')
                        session.current_voter_name = None
                        session.current_voter_aadhar = None
                        # small delay to avoid immediate re-detection
                        time.sleep(1)

    finally:
        video.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
