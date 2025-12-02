"""
Data Collection Script
Collecting Data for Dataset
"""

import cv2
import os
from finger_utils import (
    calc_accum_avg,
    segment_hand,
    save_hand_sample,
    draw_roi,
    draw_info,
    roi_top, roi_bottom, roi_right, roi_left
)


print("Press SPACE to start, Q to quit")


# Создание папок
for i in range(6):
    os.makedirs(f'dataset/train/{i}', exist_ok=True)
    os.makedirs(f'dataset/test/{i}', exist_ok=True)

cap = cv2.VideoCapture(0)
num_frames = 0
current_gesture = 0
sample_count = 0
samples_per_gesture = 150
collecting = False

while current_gesture < 6:
    ret, frame = cap.read()
    frame_copy = frame.copy()
    roi = frame[roi_top:roi_bottom, roi_right:roi_left]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    if num_frames < 60:
        calc_accum_avg(gray)
        draw_info(frame_copy, f'CALIBRATING... {num_frames}/60', (150, 250), (0, 0, 255))
    else:
        hand = segment_hand(gray)

        if hand is not None:
            thresholded, hand_segment = hand

            if collecting and sample_count < samples_per_gesture:
                folder = 'train' if sample_count < 100 else 'test'
                filename = f'img_{sample_count:04d}.jpg'

                if save_hand_sample(thresholded, hand_segment,
                                    f'dataset/{folder}/{current_gesture}', filename):
                    sample_count += 1

                    if sample_count >= samples_per_gesture:
                        print(f"✓ Gesture {current_gesture} completed!")
                        collecting = False
                        sample_count = 0
                        current_gesture += 1
                        if current_gesture < 6:
                            print(f"→ Next: {current_gesture} fingers")

                # Progress bar
                progress = int((sample_count / samples_per_gesture) * 40)
                bar = '█' * progress + '░' * (40 - progress)
                draw_info(frame_copy, bar, (50, 450), (0, 255, 0), 0.7)

            cv2.drawContours(frame_copy, [hand_segment + (roi_right, roi_top)], -1, (0, 255, 0), 3)
            cv2.imshow('Hand', thresholded)

        draw_info(frame_copy, f'Gesture: {current_gesture} fingers', (10, 50), (255, 255, 255), 1.5, 3)
        draw_info(frame_copy, f'Samples: {sample_count}/{samples_per_gesture}', (10, 100))

        status = 'COLLECTING...' if collecting else 'Press SPACE'
        color = (0, 0, 255) if collecting else (0, 255, 0)
        draw_info(frame_copy, status, (10, 400), color, 1.5)

    draw_roi(frame_copy, (255, 0, 0), 3)
    num_frames += 1
    cv2.imshow('Data Collection', frame_copy)

    k = cv2.waitKey(1) & 0xFF
    if k == ord(' ') and num_frames >= 60 and not collecting:
        collecting = True
        print(f"Collecting gesture {current_gesture}...")
    elif k == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

