# LAB 4.1 Face Detection & Recognition

from deepface import DeepFace
import cv2
import os

DATABASE_PATH = "./database"

def run_realtime_recognition():
    cap = cv2.VideoCapture(0)
    print("Press 'c' to capture and identify | 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Face Recognition", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('c'):
            temp_path = "temp.jpg"
            cv2.imwrite(temp_path, frame)
            print("Identifying...")
            try:
                result = DeepFace.find(img_path=temp_path, db_path=DATABASE_PATH, enforce_detection=False)
                if result and len(result[0]) > 0:
                    identity = result[0].iloc[0]['identity']
                    name = os.path.basename(os.path.dirname(identity))
                    print("Identified as:", name)
                else:
                    print("Unknown person")
            except Exception as e:
                print("Error:", e)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_realtime_recognition()
