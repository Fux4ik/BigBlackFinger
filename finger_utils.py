import cv2
import numpy as np
from sklearn.metrics import pairwise

# Global Variables
background = None
accumulated_weight = 0.5
roi_top = 20
roi_bottom = 300
roi_right = 300
roi_left = 600


# Segmentation functions:

def reset_background():
    #Reset Background (for re-usage)
    global background
    background = None


def calc_accum_avg(frame):
    #Adding Background
    global background
    if background is None:
        background = frame.copy().astype('float')
        return None
    cv2.accumulateWeighted(frame, background, accumulated_weight)


def segment_hand(frame, threshold_min=25):
    #Segmentation of hand by removing background
    global background
    if background is None:
        return None

    diff = cv2.absdiff(background.astype('uint8'), frame)
    ret, thresholded = cv2.threshold(diff, threshold_min, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresholded.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None

    hand_segment = max(contours, key=cv2.contourArea)
    return (thresholded, hand_segment)


# Classical CV Method

def count_fingers_classical(thresholded, hand_segment):
    """
    Classical Computer Vision finger counting
    Use of convex hull and geometrycal analysis
    """
    try:
        conv_hull = cv2.convexHull(hand_segment)

        # Крайние точки
        top = tuple(conv_hull[conv_hull[:, :, 1].argmin()][0])
        bottom = tuple(conv_hull[conv_hull[:, :, 1].argmax()][0])
        left = tuple(conv_hull[conv_hull[:, :, 0].argmin()][0])
        right = tuple(conv_hull[conv_hull[:, :, 0].argmax()][0])

        # Центр
        cX = (left[0] + right[0]) // 2
        cY = (top[1] + bottom[1]) // 2

        # Расстояние
        distance = pairwise.euclidean_distances([(cX, cY)], Y=[left, right, top, bottom])[0]
        max_distance = distance.max()

        # Круговая ROI
        radius = int(0.9 * max_distance)
        circumference = (2 * np.pi * radius)

        circular_roi = np.zeros(thresholded.shape[:2], dtype='uint8')
        cv2.circle(circular_roi, (cX, cY), radius, 255, 10)
        circular_roi = cv2.bitwise_and(thresholded, thresholded, mask=circular_roi)

        # Подсчет пальцев
        contours, _ = cv2.findContours(circular_roi.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        count = 0
        for cnt in contours:
            (x, y, w, h) = cv2.boundingRect(cnt)
            out_of_wrist = (cY + (cY * 0.25)) > (y + h)
            limit_points = ((circumference * 0.25) > cnt.shape[0])

            if out_of_wrist and limit_points:
                count += 1

        return count
    except:
        return -1


# CNN Method

def count_fingers_cnn(model, thresholded, hand_segment):
    """
    CNN finger counting
    model: prepared Keras model
    """
    try:
        x, y, w, h = cv2.boundingRect(hand_segment)
        hand_region = thresholded[y:y + h, x:x + w]
        hand_resized = cv2.resize(hand_region, (64, 64))
        hand_input = hand_resized.reshape(1, 64, 64, 1) / 255.0

        prediction = model.predict(hand_input, verbose=0)
        finger_count = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        return finger_count, confidence
    except:
        return -1, 0


# Utils for Data saving

def save_hand_sample(thresholded, hand_segment, folder, filename):
    #Saving frame of hand for dataset
    try:
        x, y, w, h = cv2.boundingRect(hand_segment)
        hand_region = thresholded[y:y + h, x:x + w]
        hand_resized = cv2.resize(hand_region, (64, 64))
        cv2.imwrite(f'{folder}/{filename}', hand_resized)
        return True
    except:
        return False


# ========== ВИЗУАЛИЗАЦИЯ ==========

def draw_roi(frame, color=(255, 0, 0), thickness=3):
    #Drawing ROI on a frame
    cv2.rectangle(frame, (roi_left, roi_top), (roi_right, roi_bottom), color, thickness)
    return frame


def draw_info(frame, text, position, color=(255, 255, 255), scale=1, thickness=2):
    # Adding text on the frame
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)
    return frame