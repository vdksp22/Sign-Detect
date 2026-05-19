import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("help_sign_model.h5")

actions = np.array(['HELP', 'NOT HELP'])

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

sequence = []

cap = cv2.VideoCapture(0)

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

                sequence = sequence[-30:]

                if len(sequence) == 30:

                    prediction = model.predict(
                        np.expand_dims(sequence, axis=0),
                        verbose=0
                    )[0]

                    action = actions[np.argmax(prediction)]

                    confidence = np.max(prediction)

                    cv2.putText(
                        frame,
                        f"{action} ({confidence:.2f})",
                        (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,255,0),
                        2
                    )

        cv2.imshow("HELP Sign Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()