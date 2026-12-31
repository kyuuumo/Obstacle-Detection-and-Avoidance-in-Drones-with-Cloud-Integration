import argparse
from pathlib import Path

from inference import DEFAULT_WEIGHTS, annotate, load_model


def main(side_by_side=False):
    parser = argparse.ArgumentParser(description="Run detection on a screen capture")
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--conf", type=float, default=0.7)
    parser.add_argument("--video", type=Path, help="Optional AVI recording")
    parser.add_argument("--fps", type=float, default=20)
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or args.fps <= 0:
        parser.error("Confidence must be in [0, 1] and FPS must be positive")

    import cv2
    import mss
    import numpy as np

    model = load_model(args.weights)
    writer = None
    try:
        with mss.mss() as sct:
            if not 0 <= args.monitor < len(sct.monitors):
                parser.error(f"Monitor must be between 0 and {len(sct.monitors) - 1}")
            monitor = sct.monitors[args.monitor]
            if args.video:
                if args.video.suffix.lower() != ".avi":
                    parser.error("--video must end in .avi")
                args.video.parent.mkdir(parents=True, exist_ok=True)
            print("Press q to stop")
            while True:
                frame = cv2.cvtColor(np.array(sct.grab(monitor)), cv2.COLOR_BGRA2BGR)
                output = annotate(model, frame, args.conf)
                if side_by_side:
                    output = np.hstack((frame, output))

                # The comparison view is twice as wide as the capture.
                if args.video and writer is None:
                    height, width = output.shape[:2]
                    writer = cv2.VideoWriter(str(args.video),
                                             cv2.VideoWriter_fourcc(*"XVID"),
                                             args.fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not open video writer: {args.video}")
                if writer is not None:
                    writer.write(output)

                cv2.imshow("Screen detection", output)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
