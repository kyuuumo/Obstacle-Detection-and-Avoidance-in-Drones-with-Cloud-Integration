import argparse
from pathlib import Path

from inference import DEFAULT_WEIGHTS, annotate, load_model


def main():
    parser = argparse.ArgumentParser(description="Run detection on a webcam")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--conf", type=float, default=0.7)
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    import cv2

    model = load_model(args.weights)
    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {args.camera}")
        print("Press q to stop")
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Could not read the next frame")
                break
            cv2.imshow("Webcam detection", annotate(model, frame, args.conf))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
