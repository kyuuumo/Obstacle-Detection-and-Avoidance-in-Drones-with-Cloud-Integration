"""Rendered 2D diagnostic. No physical vehicle interface."""
import argparse
from math import hypot

import cv2
import numpy as np

from vision import DEFAULT_WEIGHTS, Detection, detect, draw, load_model


def evade(position, boxes, width, height, radius=100, step=5):
    """Move a screen marker away from the nearest detection, in pixels."""
    if not boxes:
        return position
    x, y = position
    dx, dy = min(((x - b.centre[0], y - b.centre[1]) for b in boxes),
                 key=lambda d: hypot(*d))
    distance = hypot(dx, dy)
    if distance >= radius:
        return position
    if distance == 0:
        dx, dy, distance = 1, 0, 1
    return (max(0, min(width - 1, round(x + step * dx / distance))),
            max(0, min(height - 1, round(y + step * dy / distance))))


def render(index):
    image = np.full((480, 640, 3), 245, dtype=np.uint8)
    x = 25 + (index * 5) % 590
    cv2.circle(image, (x, 240), 20, (30, 180, 30), -1)
    return image


def colour_detector(image):
    mask = cv2.inRange(image, (0, 120, 0), (80, 255, 80))
    x, y, w, h = cv2.boundingRect(mask)
    return [Detection("green", 1., (x, y, x + w, y + h))] if w else []


def tick(index, position, detector):
    image = render(index)
    boxes = detector(image)
    pos = evade(position, boxes, image.shape[1], image.shape[0])
    view = draw(image, boxes)
    cv2.circle(view, pos, 9, (20, 20, 220), -1)
    return pos, view, len(boxes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--detector", choices=["colour", "yolo"], default="colour")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    detector = colour_detector
    if args.detector == "yolo":
        model = load_model(args.weights)
        def detector(image):
            return detect(model, image, .7)
    pos = (320, 250)
    hits = 0
    for i in range(118):
        pos, image, count = tick(i, pos, detector)
        hits += int(count > 0)
        if args.preview:
            cv2.imshow("2D diagnostic", image)
            if cv2.waitKey(35) & 0xFF == ord("q"):
                break
    if args.preview:
        cv2.destroyAllWindows()
    print(f"{args.detector}: detections on {hits}/{i + 1} frames. Final marker {pos}")


if __name__ == "__main__":
    main()
