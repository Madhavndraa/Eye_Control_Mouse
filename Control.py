import cv2
import mediapipe as mp
import pyautogui
import numpy as np
from collections import deque
import time  # --- NEW: Import time for tracking durations

# Initialize video capture
vid = cv2.VideoCapture(0)
if not vid.isOpened():
    raise Exception("Could not open video device")

# MediaPipe face mesh setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Screen dimensions
screen_w, screen_h = pyautogui.size()

# Mouse control parameters
smoothing_factor = 5  # Higher = smoother but slower response
position_history = deque(maxlen=smoothing_factor)
click_threshold = 0.003  # Adjust based on your blinking sensitivity

# --- MODIFIED: New variables for click, drag, and cooldown ---
last_click_time = 0
click_cooldown = 1.0  # Seconds between allowed clicks

# Drag/Selection state variables
is_dragging = False
eyes_closed_start_time = None
DRAG_THRESHOLD = 0.4  # Seconds eyes must be closed to start drag

# Calibration variables (functionality remains the same)
calibration_points = []
calibration_data = []
is_calibrating = False


def calibrate_mouse():
    """Simple calibration routine"""
    global calibration_data
    print("Calibration started...")
    calibration_data = []

    # Get samples for different gaze positions
    for pos_name in ["center", "top", "bottom", "left", "right"]:
        input(f"Look {pos_name} and press Enter...")
        _, frame = vid.read()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        output = face_mesh.process(rgb_frame)

        if output.multi_face_landmarks:
            landmarks = output.multi_face_landmarks[0].landmark
            # Get relevant eye landmarks
            left_eye = [landmarks[145], landmarks[159]]  # Left eye top and bottom
            right_eye = [landmarks[374], landmarks[386]]  # Right eye top and bottom
            calibration_data.append((pos_name, left_eye, right_eye))

    print("Calibration completed!")
    return calibration_data


def apply_smoothing(current_pos):
    """Apply smoothing to mouse movements"""
    position_history.append(current_pos)
    if len(position_history) < smoothing_factor:
        return current_pos
    smoothed_pos = np.mean(position_history, axis=0)
    return smoothed_pos


try:
    # Main loop
    while True:
        ret, frame = vid.read()
        if not ret:
            break

        # Flip frame horizontally for more intuitive movement
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        output = face_mesh.process(rgb_frame)
        landmark_points = output.multi_face_landmarks
        frame_h, frame_w, _ = frame.shape

        if landmark_points:
            landmarks = landmark_points[0].landmark

            # Eye landmarks (using more points for better accuracy)
            left_eye_outer = landmarks[33]
            left_eye_inner = landmarks[133]
            right_eye_outer = landmarks[362]
            right_eye_inner = landmarks[263]

            # Calculate eye centers
            left_eye_center_x = (left_eye_outer.x + left_eye_inner.x) / 2
            left_eye_center_y = (left_eye_outer.y + left_eye_inner.y) / 2

            right_eye_center_x = (right_eye_outer.x + right_eye_inner.x) / 2
            right_eye_center_y = (right_eye_outer.y + right_eye_inner.y) / 2

            # Average both eyes for better stability
            gaze_x = (left_eye_center_x + right_eye_center_x) / 2
            gaze_y = (left_eye_center_y + right_eye_center_y) / 2

            # Map to screen coordinates (with padding to avoid edges)
            screen_x = np.interp(gaze_x, [0.2, 0.8], [0, screen_w])
            screen_y = np.interp(gaze_y, [0.2, 0.8], [0, screen_h])

            # Apply smoothing
            smoothed_pos = apply_smoothing((screen_x, screen_y))

            # Move mouse
            pyautogui.moveTo(smoothed_pos[0], smoothed_pos[1])

            # Draw eye landmarks
            for id in [33, 133, 362, 263, 145, 159, 374, 386]:
                landmark = landmarks[id]
                x = int(landmark.x * frame_w)
                y = int(landmark.y * frame_h)
                color = (0, 255, 0) if id in [145, 159, 374, 386] else (0, 0, 255)
                cv2.circle(frame, (x, y), 2, color, -1)

            # --- NEW AND IMPROVED BLINK/DRAG DETECTION LOGIC ---

            # Calculate eye openness
            left_eye_top = landmarks[159]
            left_eye_bottom = landmarks[145]
            left_eye_openness = left_eye_bottom.y - left_eye_top.y
            right_eye_top = landmarks[386]
            right_eye_bottom = landmarks[374]
            right_eye_openness = right_eye_bottom.y - right_eye_top.y

            # Determine if eyes are closed
            left_eye_closed = left_eye_openness < click_threshold
            right_eye_closed = right_eye_openness < click_threshold

            current_time = time.time()

            # STATE: Currently Dragging
            if is_dragging:
                cv2.putText(frame, "DRAGGING", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                # If eyes open, release the drag
                if not left_eye_closed and not right_eye_closed:
                    pyautogui.mouseUp()
                    is_dragging = False
                    eyes_closed_start_time = None
                    print("Drag Released")

            # STATE: Not Dragging - Check for new actions
            else:
                # Check for Drag Start (both eyes closed for a duration)
                if left_eye_closed and right_eye_closed:
                    if eyes_closed_start_time is None:
                        # Start timer when eyes first close
                        eyes_closed_start_time = current_time
                    elif current_time - eyes_closed_start_time > DRAG_THRESHOLD:
                        # If timer exceeds threshold, start drag
                        pyautogui.mouseDown()
                        is_dragging = True
                        print("Drag Started")

                # Check for Single Click (left eye wink)
                elif left_eye_closed and not right_eye_closed:
                    if current_time - last_click_time > click_cooldown:
                        pyautogui.click()
                        last_click_time = current_time
                        print("Left Click (Wink)")
                        cv2.putText(frame, "CLICK!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    # Reset drag timer if it was a wink
                    eyes_closed_start_time = None

                # If eyes are open, reset drag timer
                else:
                    eyes_closed_start_time = None

        # --- MODIFIED: Updated instructions on screen ---
        cv2.putText(frame, "Wink Left Eye to Click", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Close Both Eyes to Select/Drag", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow('Eye-Controlled Mouse', frame)

        # Exit on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        # Calibration on 'c' key
        elif cv2.waitKey(1) & 0xFF == ord('c'):
            calibrate_mouse()

finally:
    vid.release()
    cv2.destroyAllWindows()