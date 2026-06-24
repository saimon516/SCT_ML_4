import cv2
import mediapipe as mp

# MediaPipe Setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# Finger Counter Function
def count_fingers(hand_landmarks):
    fingers = []

    # Thumb
    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    tips = [8, 12, 16, 20]

    for tip in tips:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers

# Webcam
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()

    if not success:
        break

    img = cv2.flip(img, 1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    gesture = "Show Hand"

    if results.multi_hand_landmarks:

        for handlms in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                img,
                handlms,
                mp_hands.HAND_CONNECTIONS
            )

            fingers = count_fingers(handlms)

            print(fingers)

            if fingers == [0, 0, 0, 0, 0]:
                gesture = "FIST"

            elif fingers == [0, 1, 1, 0, 0]:
                gesture = "PEACE"

            elif fingers == [1, 1, 1, 1, 1]:
                gesture = "OPEN PALM"

            elif fingers == [1, 0, 0, 0, 0]:
                gesture = "THUMBS UP"

            else:
                gesture = "HAND DETECTED"

    cv2.putText(
        img,
        gesture,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        3
    )

    cv2.imshow("Hand Gesture Recognition", img)

    key = cv2.waitKey(1)

    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()