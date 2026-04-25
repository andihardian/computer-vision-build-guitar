import cv2
import mediapipe as mp
import pygame
import os
import time

# ================= INIT =================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

pygame.mixer.init()

BASE_DIR = os.path.dirname(__file__)
sounds = {
    "C": pygame.mixer.Sound(os.path.join(BASE_DIR, "assets/C.wav")),
    "D": pygame.mixer.Sound(os.path.join(BASE_DIR, "assets/D.wav")),
    "Em": pygame.mixer.Sound(os.path.join(BASE_DIR, "assets/Em.wav")),
    "G": pygame.mixer.Sound(os.path.join(BASE_DIR, "assets/G.wav")),
}

tip_ids = [4, 8, 12, 16, 20]

current_chord = "C"
last_strum_time = 0
delay = 0.3

strings_y = [150, 180, 210, 240]
prev_y = None

# ================= UI FUNCTIONS =================
def draw_transparent_rect(img, pt1, pt2, color, alpha=0.5):
    overlay = img.copy()
    cv2.rectangle(overlay, pt1, pt2, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

def draw_glow_line(img, pt1, pt2, color):
    for i in range(1, 5):
        cv2.line(img, pt1, pt2, color, i*2, cv2.LINE_AA)

def draw_glow_circle(img, center, color):
    for i in range(1, 5):
        cv2.circle(img, center, i*6, color, 1, cv2.LINE_AA)
    cv2.circle(img, center, 8, color, -1)

# ================= FUNCTION =================
def count_fingers(lm_list):
    fingers = []

    if lm_list[tip_ids[0]][0] > lm_list[tip_ids[0]-1][0]:
        fingers.append(1)
    else:
        fingers.append(0)

    for i in range(1, 5):
        if lm_list[tip_ids[i]][1] < lm_list[tip_ids[i]-2][1]:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers.count(1)

# ================= LOOP =================
while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    # ===== DRAW STRINGS (GLOW) =====
    for y in strings_y:
        draw_glow_line(img, (100, y), (w-100, y), (200, 200, 255))

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            lm_list = []

            for id, lm in enumerate(handLms.landmark):
                cx, cy = int(lm.x*w), int(lm.y*h)
                lm_list.append((cx, cy))

            hand_x = lm_list[0][0]

            # ===== LEFT HAND (CHORD) =====
            if hand_x < w//2:
                total = count_fingers(lm_list)

                if total == 1:
                    current_chord = "C"
                elif total == 2:
                    current_chord = "D"
                elif total == 3:
                    current_chord = "Em"
                elif total >= 4:
                    current_chord = "G"

            # ===== RIGHT HAND (STRUM) =====
            else:
                x, y = lm_list[8]

                # pick glow
                draw_glow_circle(img, (x, y), (255, 100, 100))

                if prev_y is not None:
                    for sy in strings_y:
                        if abs(y - sy) < 10:
                            now = time.time()
                            if now - last_strum_time > delay:
                                sounds[current_chord].play()
                                last_strum_time = now

                prev_y = y

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    # ===== UI PANEL KIRI =====
    draw_transparent_rect(img, (10,10), (260,150), (30,30,30), 0.6)

    cv2.putText(img, "AIR GUITAR", (20,35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.putText(img, "1 = C   2 = D", (20,65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,220), 1)

    cv2.putText(img, "3 = Em  4 = G", (20,90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,220), 1)

    cv2.putText(img, "Right hand = strum", (20,120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)

    # ===== UI CHORD KANAN =====
    draw_transparent_rect(img, (w-260, 10), (w-10, 80), (20,20,20), 0.6)

    cv2.putText(img, "CHORD", (w-240, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

    cv2.putText(img, current_chord, (w-200, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

    # ===== SHOW =====
    cv2.imshow("Air Guitar AR", img)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()