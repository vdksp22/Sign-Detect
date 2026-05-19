import cv2
import mediapipe as mp
import numpy as np
import os

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

DATA_DIR = "dataset/not_help"
os.makedirs(DATA_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)

sequence = []
sample_count = 0

with mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while True:
        ret, frame = cap.read()

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                landmarks = []

                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                sequence.append(landmarks)

                if len(sequence) == 30:
                    np.save(
                        os.path.join(DATA_DIR, f"{sample_count}.npy"),
                        sequence
                    )

                    sample_count += 1
                    sequence = []

                    print(f"Saved sample {sample_count}")

        cv2.putText(
            frame,
            f"Samples: {sample_count}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("HELP Sign Collection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()