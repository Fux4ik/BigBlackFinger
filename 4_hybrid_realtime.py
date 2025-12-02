import cv2
import numpy as np
from tensorflow.keras.models import load_model
from finger_utils import (
    calc_accum_avg,
    segment_hand,
    count_fingers_classical,
    count_fingers_cnn,
    draw_roi,
    draw_info,
    roi_top, roi_bottom, roi_right, roi_left
)



# Загрузка CNN
print("Loading CNN model...")
try:
    cnn_model = load_model('finger_model.h5')
    print("CNN model loaded")
except:
    print("Model not found!")
    exit()

cap = cv2.VideoCapture(0)
num_frames = 0
classical_results = []
cnn_results = []

print("\nPress ESC to exit\n")

while True:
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

            # Both methods
            classical_count = count_fingers_classical(thresholded, hand_segment)
            cnn_count, cnn_conf = count_fingers_cnn(cnn_model, thresholded, hand_segment)

            cv2.drawContours(frame_copy, [hand_segment + (roi_right, roi_top)], -1, (0, 255, 0), 3)

            # Classical CV
            cv2.rectangle(frame_copy, (10, 50), (300, 120), (100, 100, 100), -1)
            draw_info(frame_copy, 'Classical CV', (20, 75), (255, 255, 255), 0.7)
            draw_info(frame_copy, f'Fingers: {classical_count}' if classical_count >= 0 else 'Error',
                      (20, 105), (0, 255, 255), 0.8)

            # CNN
            cv2.rectangle(frame_copy, (310, 50), (620, 120), (100, 100, 100), -1)
            draw_info(frame_copy, 'CNN Model', (320, 75), (255, 255, 255), 0.7)
            draw_info(frame_copy, f'Fingers: {cnn_count}' if cnn_count >= 0 else 'Error',
                      (320, 105), (0, 255, 0), 0.8)
            draw_info(frame_copy, f'Conf: {cnn_conf:.1f}%', (320, 145), (255, 255, 255), 0.6)

            # Comparasion
            if classical_count >= 0 and cnn_count >= 0:
                match = classical_count == cnn_count
                draw_info(frame_copy, 'AGREE ✓' if match else 'DISAGREE ✗',
                          (10, 180), (0, 255, 0) if match else (0, 165, 255), 1)

                classical_results.append(classical_count)
                cnn_results.append(cnn_count)

            cv2.imshow('Hand Segmentation', thresholded)
        else:
            draw_info(frame_copy, 'No hand detected', (10, 100), (0, 0, 255))

    draw_roi(frame_copy, (255, 0, 0), 3)
    num_frames += 1
    cv2.imshow('Hybrid System', frame_copy)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

# Statistics
if classical_results:
    print("\n" + "=" * 60)
    print("STATISTICS")
    print("=" * 60)
    matches = sum(c == n for c, n in zip(classical_results, cnn_results))
    print(f"Frames: {len(classical_results)}")
    print(f"Agreement: {matches / len(classical_results) * 100:.1f}%")
    print(f"Avg Classical: {np.mean(classical_results):.2f}")
    print(f"Avg CNN: {np.mean(cnn_results):.2f}")
    print("=" * 60)