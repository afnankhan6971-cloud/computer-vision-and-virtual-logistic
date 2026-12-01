import sys
from vision_utils import run_opencv_window


def main():
    custom_source = sys.argv[1] if len(sys.argv) > 1 else None
    run_opencv_window(custom_source)


if __name__ == "__main__":
    main()
