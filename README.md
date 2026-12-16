# Eye closure detection with OpenCV and Keras

This webcam experiment tracks the largest face in view. OpenCV Haar cascades locate the face and two eye crops. A convolutional network classifies each 24 × 24 grayscale crop as closed or open.

The score rises by one when both eyes look closed and falls by one toward zero otherwise. If either eye is missing, the demo shows **Unknown** and clears the score. It also resets when the largest face box changes position or size enough to lose overlap with the previous box. Crossing above 15 triggers a red border and plays [the alarm](alarm.wav) once. The threshold counts frames, so its duration depends on the camera and computer.

This is a classroom experiment. Lighting, glasses, head pose and missed detections can change the output. Do not rely on it for driving or other safety-critical decisions.

## Sample output

![Simulated eye closure demo. The score rises while both eyes are closed, the red border appears at 16, and the warning clears as the score falls.](demo/eye-closure.gif)

This recording runs the OpenCV display and alert logic with illustrated frames and simulated classifier predictions. The GIF shows the visual warning. The alarm was checked with a simulated audio player.

| Eye state | Score | Visual warning |
| --- | ---: | --- |
| Open | 0 | Off |
| Closed | 15 | Off |
| Closed | 16 | Red border |
| Open again | 15 | Off |

## Get started

Use Python 3.11 in a fresh environment. From the repository root on macOS or Linux, run the following commands.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use synthetic images and a simulated camera. The [cascades](haar%20cascade%20files/) and alarm are included. Training images and the trained classifier are separate inputs.

## Train on eye crops

Provide labeled images in these four folders. Keep validation subjects separate from training subjects when possible.

| Split | Closed eyes | Open eyes |
| --- | --- | --- |
| Training | `data/train/Closed/` | `data/train/Open/` |
| Validation | `data/valid/Closed/` | `data/valid/Open/` |

Run `python model.py` for 15 epochs or `python model.py --epochs 1` to check the pipeline. The [training script](model.py) creates `models/cnnCat2.keras`. Pass `--data` for another dataset location or `--output` for another model path.

## Run the demo

```bash
python drowsinessdetection.py
```

- Press **q** in the video window to quit. Use `--camera 1` to select another device or `--mute` to disable audio.
- To use an existing trusted model, pass `--model path/to/model.keras`. Compatible legacy `models/cnnCat2.h5` and `models/cnncat2.h5` files are detected automatically. Inputs must be grayscale, 24 × 24, scaled to 0–1. The output order is closed, open.
- By default, [the demo](drowsinessdetection.py) processes frames locally without saving them. To keep the most recent alert image with its border, eye state, and score, opt in with `--snapshot image.jpg`. Each new alert replaces that file.

[MIT license](LICENSE)
