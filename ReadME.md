# Face tracking with MediaPipe

A webcam experiment using MediaPipe and OpenCV to keep a face in frame.

## Local setup

Use Python 3.9 and a webcam. From the repository root, run the following in a virtual environment.

```sh
python -m pip install -r requirements.txt
python main.py
```

## Ideas to explore

- Compare upsampling methods before detection.
- Prototype a Raspberry Pi Zero 2 W camera.
- Try segmentation for virtual backgrounds.

## Credits and references

1. Motivation - [Apple CenterStage](https://support.apple.com/en-sg/HT212315)
2. Dolly Zoom Algorithm - referenced from [kailou02/Dolly-Zoom](https://github.com/kailau02/Dolly-Zoom)
