import cv2
import time
import pyautogui
import mediapipe as mp

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Constants
scroll_speed = 300
scroll_delay = 1  # seconds
cam_width, cam_height = 640, 480

# Gesture detection
def detect_gesture(landmarks, handedness):
    fingers = []
    tips_ids = [mp_hands.HandLandmark.INDEX_FINGER_TIP,
                mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
                mp_hands.HandLandmark.RING_FINGER_TIP,
                mp_hands.HandLandmark.PINKY_TIP]

    for tip_id in tips_ids:
        if landmarks.landmark[tip_id].y < landmarks.landmark[tip_id - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    thumb_tip = landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]

    if handedness == 'Right':
        if thumb_tip.x < thumb_ip.x:
            fingers.append(1)
        else:
            fingers.append(0)
    else:  # Left hand
        if thumb_tip.x > thumb_ip.x:
            fingers.append(1)
        else:
            fingers.append(0)

    total_fingers = sum(fingers)

    if total_fingers == 5:
        return "scroll up"
    elif total_fingers == 0:
        return "scroll down"
    else:
        return "None"

# Open webcam
cap = cv2.VideoCapture(0)
cap.set(3, cam_width)
cap.set(4, cam_height)

last_scroll_time = time.time()
prev_time = 0

print('Gesture scroll control active\nFist = scroll down\nOpen hand = scroll up\nPress q to quit')

while cap.isOpened():
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    gesture = 'None'
    handedness_label = 'unknown'

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, hand_handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            handedness_label = hand_handedness.classification[0].label
            gesture = detect_gesture(hand_landmarks, handedness_label)

            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Perform scroll
            if (time.time() - last_scroll_time) > scroll_delay:
                if gesture == 'scroll down':
                    pyautogui.scroll(-scroll_speed)
                elif gesture == 'scroll up':
                    pyautogui.scroll(scroll_speed)
                last_scroll_time = time.time()

    # FPS calculation
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
    prev_time = curr_time

    # Overlay info
    cv2.putText(img, f"FPS: {int(fps)} | Hand: {handedness_label} | Gesture: {gesture}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    cv2.imshow("Gesture Scroll Control", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
