import cv2
import mediapipe as mp  # type: ignore
import numpy as np

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Game settings
width, height = 800, 480
paddle_height = 100
paddle_width = 20
ball_radius = 15

# Paddle and ball position
left_paddle_y = height // 2 - paddle_height // 2
right_paddle_y = height // 2 - paddle_height // 2
ball_x, ball_y = width // 2, height // 2
ball_dx, ball_dy = 5, 5
score = 0

# Webcam capture
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (width, height))
    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks and results.multi_handedness:
        hands_data = list(zip(results.multi_hand_landmarks, results.multi_handedness))
        hands_data.sort(key=lambda x: x[0].landmark[0].x)  # sort by x position

        if len(hands_data) >= 1:
            # Leftmost hand → Left paddle
            left_wrist = hands_data[0][0].landmark[0]
            left_paddle_y = int(left_wrist.y * height) - paddle_height // 2
            left_paddle_y = max(0, min(left_paddle_y, height - paddle_height))

        if len(hands_data) == 2:
            # Rightmost hand → Right paddle
            right_wrist = hands_data[1][0].landmark[0]
            right_paddle_y = int(right_wrist.y * height) - paddle_height // 2
            right_paddle_y = max(0, min(right_paddle_y, height - paddle_height))

        # Draw landmarks
        for hand_landmarks, _ in hands_data:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Ball movement
    ball_x += ball_dx
    ball_y += ball_dy

    # Ball collision with top/bottom
    if ball_y <= 0 or ball_y >= height:
        ball_dy *= -1

    # Ball collision with left paddle
    if (ball_x - ball_radius <= paddle_width and
            left_paddle_y < ball_y < left_paddle_y + paddle_height):
        ball_dx *= -1
        score += 1

    # Ball collision with right paddle
    if (ball_x + ball_radius >= width - paddle_width and
            right_paddle_y < ball_y < right_paddle_y + paddle_height):
        ball_dx *= -1
        score += 1

    # Ball out of bounds → reset
    if ball_x < 0 or ball_x > width:
        ball_x, ball_y = width // 2, height // 2
        ball_dx = -ball_dx
        score = 0

    # Draw paddles
    cv2.rectangle(frame, (0, left_paddle_y), (paddle_width, left_paddle_y + paddle_height), (255, 0, 0), -1)
    cv2.rectangle(frame, (width - paddle_width, right_paddle_y), (width, right_paddle_y + paddle_height), (0, 0, 255), -1)

    # Draw ball
    cv2.circle(frame, (ball_x, ball_y), ball_radius, (0, 255, 0), -1)

    # Draw middle line
    cv2.line(frame, (width // 2, 0), (width // 2, height), (200, 200, 200), 1)

    # Show score
    cv2.putText(frame, f'Score: {score}', (width // 2 - 70, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Display frame
    cv2.imshow('CV Pong - Two Hand Control', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
