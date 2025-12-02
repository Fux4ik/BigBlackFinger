"""
Classical Computer Vision - Baseline
Only OpenCV without Deep Learning
"""

import cv2
from finger_utils import (
    calc_accum_avg,
    segment_hand,
    count_fingers_classical,
    draw_roi,
    draw_info,
    roi_top, roi_bottom, roi_right, roi_left
)


print("Press ESC to exit")


cap = cv2.VideoCapture(0)
num_frames = 0

while True:
    ret, frame = cap.read()
    frame_copy = frame.copy()
    roi = frame[roi_top:roi_bottom, roi_right:roi_left]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    if num_frames < 60:
        calc_accum_avg(gray)
        draw_info(frame_copy, f'CALIBRATING... {num_frames}/60', (200, 300), (0, 0, 255))
    else:
        hand = segment_hand(gray)

        if hand is not None:
            thresholded, hand_segment = hand
            cv2.drawContours(frame_copy, [hand_segment + (roi_right, roi_top)], -1, (255, 0, 0), 5)

            fingers = count_fingers_classical(thresholded, hand_segment)
            draw_info(frame_copy, f'Classical CV: {fingers} fingers', (70, 50), (0, 0, 255), 1)

            cv2.imshow('Hand Segmentation', thresholded)

    draw_roi(frame_copy, (0, 0, 255), 5)
    num_frames += 1
    cv2.imshow('Classical CV - Finger Count', frame_copy)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
