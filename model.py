"""Train a binary classifier on cropped grayscale eye images."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "cnnCat2.keras"


def class_order(folder):
    """Keep class 0 closed and class 1 open, including legacy Close/Open folders."""
    if not folder.is_dir():
        raise ValueError(f"Missing training directory {folder}")
    names = [p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")]
    closed = [name for name in names if name.lower() in ("closed", "close")]
    opened = [name for name in names if name.lower() == "open"]
    if len(names) != 2 or len(closed) != 1 or len(opened) != 1:
        raise ValueError(f"Expected Closed and Open folders under {folder}")
    for name in names:
        if not any(f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
                   for f in (folder / name).rglob("*")):
            raise ValueError(f"No images in {folder / name}")
    return [closed[0], opened[0]]


def build_model():
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential([
        keras.Input(shape=(24, 24, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.Conv2D(32, 3, activation="relu"),
        layers.Conv2D(64, 3, activation="relu"),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(2, activation="softmax"),
    ])


def train(data, output, epochs):
    classes = {split: class_order(data / split) for split in ("train", "valid")}
    from tensorflow import keras

    def images(split):
        dataset = keras.utils.image_dataset_from_directory(
            str(data / split), class_names=classes[split], label_mode="categorical",
            color_mode="grayscale", image_size=(24, 24), batch_size=32,
            shuffle=split == "train", seed=42,
        )
        return dataset.map(lambda x, y: (x / 255.0, y))

    model = build_model()
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(images("train"), validation_data=images("valid"), epochs=epochs)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.suffix != ".keras":
        parser.error("Use positive --epochs and an output ending in .keras.")
    try:
        train(args.data, args.output, args.epochs)
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))
