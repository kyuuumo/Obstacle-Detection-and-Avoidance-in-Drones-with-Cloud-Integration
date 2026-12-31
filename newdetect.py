import argparse
from pathlib import Path

from inference import DEFAULT_WEIGHTS, annotate, load_model


def main():
    parser = argparse.ArgumentParser(description="Run detection on a folder of images")
    parser.add_argument("source", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=Path("runs/images"))
    parser.add_argument("--conf", type=float, default=0.7)
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    if not args.source.is_dir():
        parser.error(f"Image directory not found: {args.source}")
    if args.source.resolve() == args.output.resolve():
        parser.error("Use a separate output directory")
    images = sorted(p for p in args.source.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        parser.error("No JPG or PNG images found")

    import cv2

    model = load_model(args.weights)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in images:
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"Skipping unreadable image: {path.name}")
            continue
        target = args.output / path.name
        if not cv2.imwrite(str(target), annotate(model, frame, args.conf)):
            raise OSError(f"Could not write {target}")
        print(target)


if __name__ == "__main__":
    main()
