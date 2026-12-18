import cv2 as cv
from pynput.keyboard import Controller, Key
import mediapipe as mp

# Initialize MediaPipe hands
mpHands = mp.solutions.hands 
mpDraw = mp.solutions.drawing_utils
hands = mpHands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Initialize the keyboard controller
Keyboard = Controller()

# Function to check if hand is open
def isOpenHand(landmarks, hand_type):
    fingers = []  # List to store finger open/close status
    
    # Check thumb status for right and left hand
    if hand_type == 'Right':
        fingers.append(landmarks[4].x > landmarks[3].x)  # Right hand thumb open condition
    else:
        fingers.append(landmarks[4].x < landmarks[3].x)  # Left hand thumb open condition
    
    # Check other fingers (index, middle, ring, pinky)
    for tip in [8, 12, 16, 20]:  # These are the tips of the fingers
        fingers.append(landmarks[tip].y < landmarks[tip - 2].y)  # True if finger is open

    return sum(fingers) >= 4  # If 4 or more fingers are open, consider it open

# Set up webcam capture
cap = cv.VideoCapture(0)
cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)  # Set resolution to 640x480
cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)

# Initialize hand states
right_hand_close = False
left_hand_close = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv.flip(frame, 1)  # Flip the frame horizontally (for a mirrored effect)
    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)  # Convert frame to RGB

    # Process the frame to detect hands
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks and result.multi_handedness:
        # Process multiple hands detected
        for idx, hand_landmarks in enumerate(result.multi_hand_landmarks):
            hand_type = result.multi_handedness[idx].classification[0].label
            mpDraw.draw_landmarks(frame, hand_landmarks, mpHands.HAND_CONNECTIONS)  # Draw landmarks on the frame

            # Check if the hand is open or closed
            if isOpenHand(hand_landmarks.landmark, hand_type):
                if hand_type == 'Right' and right_hand_close:
                    print("Right hand open")
                    Keyboard.release(Key.right)
                    right_hand_close = False
                elif hand_type == 'Left' and left_hand_close:
                    print("Left hand open")
                    Keyboard.release(Key.left)
                    left_hand_close = False
            else:
                if hand_type == 'Right' and not right_hand_close:
                    print("Right hand closed")
                    Keyboard.press(Key.right)
                    right_hand_close = True
                elif hand_type == 'Left' and not left_hand_close:
                    print("Left hand closed")
                    Keyboard.press(Key.left)
                    left_hand_close = True
    
    cv.imshow("Hand Gesture Control", frame)  # Display the frame

    # Press 'ESC' to exit
    if cv.waitKey(1) & 0xFF == 27:
        break

# Release resources
cap.release()
cv.destroyAllWindows()
