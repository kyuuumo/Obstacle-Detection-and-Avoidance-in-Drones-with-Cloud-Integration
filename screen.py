"""Desktop overlay in the source image's coordinate system (2D only)."""
import cv2

from game import evade
from vision import main


class Marker:
    def __init__(self):
        self.pos = None
        self.size = None

    def __call__(self, view, boxes):
        h, w = view.shape[:2]
        if self.size != (w, h):
            self.size = w, h
            self.pos = w // 2, h // 2
        self.pos = evade(self.pos, boxes, w, h)
        cv2.circle(view, self.pos, 9, (0, 0, 230), -1)


if __name__ == "__main__":
    main("screen", overlay=Marker())
