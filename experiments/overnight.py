"""Overnight experiments: other learning rates, more layers and extra epochs.

Run from the repo root (the Hairy_feet folder that contains src/):

    caffeinate -i python -m src.overnight

Each experiment saves
- its model:            models/inceptionv3_<name>.keras
- its training curve:   outputs/experiments/<name>.csv (one row per epoch,
                        written after every epoch, so nothing is lost on a crash)
- one summary row:      outputs/experiments/summary.csv

Finished experiments are skipped, so the script can simply be restarted. If one
experiment fails, the error is printed and the next one starts.
"""
import time
import traceback
from pathlib import Path

import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers

from experiments.model import build_classifier, fine_tune
from src.radimagenet import get_radimagenet_weights

# True: 2 batches and 1 epoch per experiment, to check everything runs (~5 min)
QUICK = False

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OUT = ROOT / "outputs" / "experiments"
if QUICK:
    OUT = OUT / "quick_test"
OUT.mkdir(parents=True, exist_ok=True)

EPOCHS = 1 if QUICK else 10


# ---------- data: identical to the notebook (section 2.2) ----------

def load_MRI_scans(dir, subset_type=None):
    return keras.utils.image_dataset_from_directory(
        dir,
        class_names=["glioma", "meningioma", "notumor", "pituitary"],
        label_mode="categorical",
        batch_size=16,
        image_size=(299, 299),
        validation_split=0.3 if subset_type is not None else None,
        subset=subset_type,
        seed=23,
        shuffle=subset_type is not None
    )


x_train = load_MRI_scans(ROOT / "data" / "raw" / "Training", "training")
x_val = load_MRI_scans(ROOT / "data" / "raw" / "Training", "validation")
x_test = load_MRI_scans(ROOT / "data" / "raw" / "Testing")
if QUICK:
    x_train, x_val, x_test = x_train.take(2), x_val.take(2), x_test.take(2)

data_aug = keras.Sequential([
    layers.RandomRotation(10/360, fill_mode="nearest"),
    layers.RandomFlip("horizontal"),
    layers.RandomShear(x_factor=0.00175, y_factor=0.0, fill_mode="nearest"),
    layers.RandomZoom(height_factor=(-0.1, 0.1), fill_mode="nearest"),
    layers.RandomBrightness(factor=0.03, value_range=(0, 255))
], name="data_aug")


# ---------- helpers ----------

def callbacks(name, patience=3):
    """Early stopping on validation loss + a CSV row after every epoch."""
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                      restore_best_weights=True),
        keras.callbacks.CSVLogger(OUT / f"{name}.csv"),
    ]


def model_path(name):
    """Where a model is saved (quick-test models go to their own folder)."""
    quick_file = OUT / f"inceptionv3_{name}.keras"
    if QUICK and (quick_file.exists() or name in EXPERIMENT_NAMES):
        return quick_file
    return MODELS / f"inceptionv3_{name}.keras"


def load(name):
    """Rebuild the architecture and load the weights of a saved model."""
    model, base = build_classifier(None, data_aug, keras.optimizers.SGD())
    model.load_weights(model_path(name))
    return model, base


def adam(learning_rate):
    return keras.optimizers.Adam(learning_rate=learning_rate)


def sgd(learning_rate):
    return keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)


# ---------- experiments, most important first ----------

def rad_adam_frozen():
    """RadImageNet with Adam (lr 0.001), same as ImageNet in section 3.1.
    Tests whether RadImageNet only looked worse because SGD learns slowly."""
    model, base = build_classifier(get_radimagenet_weights(), data_aug, adam(1e-3))
    model.fit(x_train, validation_data=x_val, epochs=EPOCHS,
              callbacks=callbacks("rad_adam_frozen"))
    return model


def rad_adam_tuned():
    """Fine-tune the model above: top 30 layers, Adam with a low lr (1e-5)."""
    model, base = load("rad_adam_frozen")
    fine_tune(model, base, x_train, x_val, n_layers=30, epochs=EPOCHS,
              optimizer=adam(1e-5), callbacks=callbacks("rad_adam_tuned"))
    return model


def imagenet_adam_tuned():
    """Same fine-tuning for the ImageNet Adam model (3.1), for a fair comparison."""
    model, base = load("adam_frozen")
    fine_tune(model, base, x_train, x_val, n_layers=30, epochs=EPOCHS,
              optimizer=adam(1e-5), callbacks=callbacks("imagenet_adam_tuned"))
    return model


def rad_sgd_more():
    """10 extra fine-tuning epochs for the RadImageNet SGD model (4.2),
    whose loss was still going down when training stopped."""
    model, base = load("rad_tuned")
    fine_tune(model, base, x_train, x_val, n_layers=30, epochs=EPOCHS,
              optimizer=sgd(1e-4), callbacks=callbacks("rad_sgd_more"))
    return model


def rad_adam_tuned_100():
    """Fine-tune more of the network: the top 100 layers instead of 30.
    Tests whether RadImageNet needs more layers to adapt to this task."""
    model, base = load("rad_adam_frozen")
    fine_tune(model, base, x_train, x_val, n_layers=100, epochs=EPOCHS,
              optimizer=adam(1e-5), callbacks=callbacks("rad_adam_tuned_100"))
    return model


def imagenet_sgd_more():
    """10 extra fine-tuning epochs for the ImageNet SGD model (3.3)."""
    model, base = load("sgd_tuned")
    fine_tune(model, base, x_train, x_val, n_layers=30, epochs=EPOCHS,
              optimizer=sgd(1e-4), callbacks=callbacks("imagenet_sgd_more"))
    return model


def tuned(name, start, n_layers, make_opt, lr, doc):
    """Fine-tune the saved model `start` with the given optimizer, lr and depth."""
    def experiment():
        model, base = load(start)
        fine_tune(model, base, x_train, x_val, n_layers=n_layers, epochs=EPOCHS,
                  optimizer=make_opt(lr), callbacks=callbacks(name))
        return model
    experiment.__name__ = name
    experiment.__doc__ = doc
    return experiment


EXTRA = [
    # matching 100-layer run for ImageNet (RadImageNet already has one)
    tuned("imagenet_adam_tuned_100", "adam_frozen", 100, adam, 1e-5,
          "ImageNet Adam, top 100 layers, lr 1e-5."),
    # larger SGD learning rate (the earlier runs used 1e-4)
    tuned("rad_sgd_tuned_lr1e3", "rad_tuned", 30, sgd, 1e-3,
          "RadImageNet SGD, more fine-tuning at lr 1e-3."),
    tuned("imagenet_sgd_tuned_lr1e3", "sgd_tuned", 30, sgd, 1e-3,
          "ImageNet SGD, more fine-tuning at lr 1e-3."),
]

EXPERIMENTS = [rad_adam_frozen, rad_adam_tuned, imagenet_adam_tuned,
               rad_sgd_more, rad_adam_tuned_100, imagenet_sgd_more, *EXTRA]

EXPERIMENT_NAMES = [experiment.__name__ for experiment in EXPERIMENTS]


# ---------- run everything ----------

def run(experiment):
    name = experiment.__name__
    model_file = model_path(name)
    if model_file.exists():
        print(f"--- {name}: already done, skipped")
        return

    print(f"\n=== {name}: {experiment.__doc__.splitlines()[0]}")
    start = time.time()
    model = experiment()
    model.save(model_file)

    val_loss, val_accuracy = model.evaluate(x_val, verbose=0)
    test_loss, test_accuracy = model.evaluate(x_test, verbose=0)
    row = pd.DataFrame([{
        "experiment": name, "val_loss": val_loss, "val_accuracy": val_accuracy,
        "test_loss": test_loss, "test_accuracy": test_accuracy,
        "minutes": round((time.time() - start) / 60),
    }])
    summary_file = OUT / "summary.csv"
    row.to_csv(summary_file, mode="a", index=False,
               header=not summary_file.exists())
    print(f"=== {name} done: val accuracy {val_accuracy:.4f}")


if __name__ == "__main__":
    for experiment in EXPERIMENTS:
        try:
            run(experiment)
        except Exception:
            print(f"!!! {experiment.__name__} failed, continuing with the next one")
            traceback.print_exc()
    print("\nAll experiments finished. Results in", OUT)
