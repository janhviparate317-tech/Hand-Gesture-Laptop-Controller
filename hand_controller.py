import cv2
import mediapipe as mp
import pyautogui
import math
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==============================
# SAFETY SETTINGS
# ==============================

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

screen_width, screen_height = pyautogui.size()

smoothening = 0.18
frame_margin = 0.10

current_x, current_y = pyautogui.position()


# ==============================
# CLICK SETTINGS
# ==============================

last_click_time = 0
click_cooldown = 0.7

left_pinched = False
right_pinched = False


# ==============================
# SCROLL SETTINGS
# ==============================

last_scroll_time = 0
scroll_cooldown = 0.10
scroll_sensitivity = 0.008
scroll_deadzone = 0.0015
scroll_amount = 3

previous_scroll_y = None
scroll_smoothed_y = None
scroll_accumulator = 0


# ==============================
# HAND DETECTION
# ==============================

base_options = python.BaseOptions(
    model_asset_path=r"C:\Users\HP\Desktop\hand-detection\hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)


# ==============================
# HELPER FUNCTIONS
# ==============================

def distance(p1, p2):

    return math.hypot(
        p1.x - p2.x,
        p1.y - p2.y
    )


def detect_gesture(hand):

    fingers = [
        (8, 6),
        (12, 10),
        (16, 14),
        (20, 18)
    ]

    extended = 0

    for tip, pip in fingers:

        if hand[tip].y < hand[pip].y:
            extended += 1

    if extended == 4:
        return "OPEN PALM"

    elif extended == 0:
        return "CLOSED FIST"

    elif extended == 2:

        if (
            hand[8].y < hand[6].y
            and hand[12].y < hand[10].y
            and hand[16].y > hand[14].y
            and hand[20].y > hand[18].y
        ):

            return "SCROLL"

    return "UNKNOWN"


# ==============================
# START CONTROLLER
# ==============================

print("HAND CONTROLLER STARTED")
print("Open palm = Move mouse")
print("Fist = Pause")
print("Thumb + Index = Left click")
print("Thumb + Middle = Right click")
print("Two fingers = Scroll")
print("ESC = Exit")


try:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        results = detector.detect(image)

        status = "NO HAND DETECTED"
        current_time = time.time()

        if results.hand_landmarks:

            hand = results.hand_landmarks[0]

            gesture = detect_gesture(hand)

            thumb = hand[4]
            index = hand[8]
            middle = hand[12]

            left_distance = distance(thumb, index)
            right_distance = distance(thumb, middle)

            left_now = left_distance < 0.045
            right_now = right_distance < 0.045


            # ==============================
            # MOUSE MOVEMENT
            # ==============================

            if gesture == "OPEN PALM":

                target_x = int(
                    (index.x - frame_margin)
                    / (1 - 2 * frame_margin)
                    * screen_width
                )

                target_y = int(
                    (index.y - frame_margin)
                    / (1 - 2 * frame_margin)
                    * screen_height
                )

                target_x = max(
                    0,
                    min(screen_width - 1, target_x)
                )

                target_y = max(
                    0,
                    min(screen_height - 1, target_y)
                )

                current_x += (
                    target_x - current_x
                ) * smoothening

                current_y += (
                    target_y - current_y
                ) * smoothening

                pyautogui.moveTo(
                    int(current_x),
                    int(current_y)
                )

                status = "MOUSE MOVING"


            # ==============================
            # SCROLL
            # ==============================

            elif gesture == "SCROLL":

                current_scroll_y = (
                    index.y + middle.y
                ) / 2

                if scroll_smoothed_y is None:

                    scroll_smoothed_y = current_scroll_y
                    previous_scroll_y = current_scroll_y

                else:

                    scroll_smoothed_y = (
                        0.7 * scroll_smoothed_y
                        + 0.3 * current_scroll_y
                    )

                    movement = (
                        scroll_smoothed_y
                        - previous_scroll_y
                    )

                    previous_scroll_y = scroll_smoothed_y

                    if abs(movement) > scroll_deadzone:

                        scroll_accumulator += movement

                    if (
                        abs(scroll_accumulator) >= scroll_sensitivity
                        and current_time - last_scroll_time > scroll_cooldown
                    ):

                        if scroll_accumulator > 0:

                            pyautogui.scroll(scroll_amount)
                            status = "SCROLL DOWN"

                        else:

                            pyautogui.scroll(-scroll_amount)
                            status = "SCROLL UP"

                        scroll_accumulator = 0
                        last_scroll_time = current_time


            # ==============================
            # RESET SCROLL
            # ==============================

            else:

                previous_scroll_y = None
                scroll_smoothed_y = None
                scroll_accumulator = 0


            # ==============================
            # LEFT CLICK
            # ==============================

            if (
                gesture != "SCROLL"
                and left_now
                and not left_pinched
                and current_time - last_click_time > click_cooldown
            ):

                pyautogui.click(button="left")

                last_click_time = current_time
                status = "LEFT CLICK"


            # ==============================
            # RIGHT CLICK
            # ==============================

            elif (
                gesture != "SCROLL"
                and right_now
                and not right_pinched
                and current_time - last_click_time > click_cooldown
            ):

                pyautogui.click(button="right")

                last_click_time = current_time
                status = "RIGHT CLICK"


            elif gesture == "CLOSED FIST":

                status = "MOUSE PAUSED"


            elif gesture == "UNKNOWN":

                status = "UNKNOWN GESTURE"


            left_pinched = left_now
            right_pinched = right_now


            # ==============================
            # DRAW HAND LANDMARKS
            # ==============================

            for point in hand:

                x = int(point.x * frame.shape[1])
                y = int(point.y * frame.shape[0])

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )


        else:

            left_pinched = False
            right_pinched = False

            previous_scroll_y = None
            scroll_smoothed_y = None
            scroll_accumulator = 0


        # ==============================
        # DISPLAY STATUS
        # ==============================

        cv2.putText(
            frame,
            status,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "Hand Gesture Laptop Controller",
            frame
        )


        # ==============================
        # EXIT
        # ==============================

        if cv2.waitKey(1) & 0xFF == 27:
            break


finally:

    cap.release()
    cv2.destroyAllWindows()
    detector.close()