# =====================================================================
# Overnight grid: InceptionV3 with ImageNet vs RadImageNet weights
# =====================================================================
# Same pipeline as sections 2-4 of this notebook, run over a grid of
#   optimizer (SGD / Adam) x learning rate x number of unfrozen layers.
#
# For every (weights, optimizer, lr) combination:
#   Stage 1  head-only training (all InceptionV3 layers frozen), early stopping.
#            Trained ONCE and reused for every unfreeze depth -> saves a lot of time.
#   Stage 2  for each unfreeze depth N: reload the stage-1 head, unfreeze the last
#            N layers (BatchNorm stays frozen), train on with early stopping at
#            lr * FT_LR_FACTOR.
#
# Output (all in RUN_DIR):
#   run_<id>.csv           one row per finished run (settings + test metrics)
#   hist_<id>.csv          per-epoch curves of that run
#   grid_summary.csv       all runs merged, sorted by test accuracy
#   grid_histories.csv     all curves merged (for plotting later)
#   *_head.weights.h5      stage-1 head weights, needed to resume / reuse
#
# Safe to leave running overnight:
#   - a run only counts as finished once its run_<id>.csv exists; rerunning the
#     cell skips finished runs (just run it again if the kernel dies)
#   - TIME_BUDGET_H stops cleanly (checked before each run starts)
#   - teammate: SHARD = (1, 2) on their machine and (0, 2) on yours, then copy their
#     run_*.csv / hist_*.csv into your RUN_DIR; the summary merges everything.
# Needs the cells above it (imports + data download); it re-creates the data loaders itself.

import gc, itertools, time
from pathlib import Path
import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers
from src.radimagenet import get_radimagenet_weights

# ------------------------------ SETTINGS -------------------------------
GRID = dict(
    weights=["imagenet", "radimagenet"],
    optimizer=["sgd", "adam"],            # SGD uses momentum 0.9, as in the notebook
    lr=[1e-3, 1e-4],                      # stage-1 learning rates
    unfreeze=[30, 100],                   # last N layers to unfreeze (-1 = all). 0 (frozen) always runs.
)
MAX_EPOCHS_FROZEN = 15      # upper limit, early stopping usually stops earlier
MAX_EPOCHS_FT = 10
PATIENCE = 2                # as in the notebook's fine-tuning cell
FT_LR_FACTOR = 0.1          # fine-tuning lr = stage-1 lr * this
TIME_BUDGET_H = 9           # stop starting new runs after this many hours
SHARD = (0, 1)              # (this machine's index, number of machines)
QUICK_TEST = False          # True = 1 epoch per run, to check that everything works
SEED = 23
RUN_DIR = Path("../models/grid_runs")   # (add to .gitignore)
RUN_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------- DATA ---------------------------------
# Same loader as section 2.2.1 (batch 16, 70/30 split, seed 23, 299x299).
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

def load_MRI_scans(dir, subset_type=None):
    return keras.utils.image_dataset_from_directory(
        dir, class_names=CLASSES, label_mode="categorical", batch_size=16,
        image_size=(299, 299), validation_split=0.3 if subset_type is not None else None,
        subset=subset_type, seed=SEED, shuffle=subset_type is not None)

x_train = load_MRI_scans(Path("../data/raw/Training"), "training").prefetch(2)
x_val   = load_MRI_scans(Path("../data/raw/Training"), "validation").cache().prefetch(2)
x_test  = load_MRI_scans(Path("../data/raw/Testing")).cache().prefetch(2)
y_true  = np.concatenate([y.numpy().argmax(1) for _, y in x_test])
RAD_PATH = get_radimagenet_weights()     # path to the RadImageNet .h5 file

# ------------------------------- MODEL ---------------------------------
def make_data_aug():  # same augmentation as section 2.2.2
    return keras.Sequential([
        layers.RandomRotation(10/360, fill_mode="nearest"),
        layers.RandomFlip("horizontal"),
        layers.RandomShear(x_factor=0.00175, y_factor=0.0, fill_mode="nearest"),
        layers.RandomZoom(height_factor=(-0.1, 0.1), fill_mode="nearest"),
        layers.RandomBrightness(factor=0.03, value_range=(0, 255))], name="data_aug")

def build_model(weights):
    """Frozen InceptionV3 + GAP + dropout + softmax head (as in sections 3-4)."""
    base = keras.applications.InceptionV3(
        weights="imagenet" if weights == "imagenet" else RAD_PATH,
        include_top=False, input_shape=(299, 299, 3))
    base.trainable = False
    inputs = keras.Input(shape=(299, 299, 3))
    x = make_data_aug()(inputs)
    x = keras.applications.inception_v3.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(4, activation="softmax")(x)
    return keras.Model(inputs, outputs), base

def set_unfrozen(base, n):
    """n=0: all frozen, n>0: last n layers trainable, n=-1: everything. BatchNorm always frozen."""
    base.trainable = n != 0
    if n > 0:
        for layer in base.layers[:-n]:
            layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False

def make_optimizer(name, lr):
    return keras.optimizers.Adam(lr) if name == "adam" else keras.optimizers.SGD(lr, momentum=0.9)

# --------------------------- TRAIN / EVALUATE --------------------------
def fit_stage(model, opt, lr, max_epochs, label):
    model.compile(optimizer=make_optimizer(opt, lr), loss="categorical_crossentropy", metrics=["accuracy"])
    log = keras.callbacks.LambdaCallback(on_epoch_end=lambda e, l: print(
        f"    {label} epoch {e+1:>2}  loss {l['loss']:.3f}  val_loss {l['val_loss']:.3f}  "
        f"val_acc {l['val_accuracy']:.3f}", flush=True))
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
    h = model.fit(x_train, validation_data=x_val, epochs=1 if QUICK_TEST else max_epochs,
                  verbose=0, callbacks=[log, stop])
    return h.history

def evaluate_and_save(run_id, cfg, model, hist, frozen_epochs, minutes):
    test_loss, test_acc = model.evaluate(x_test, verbose=0)
    pred = model.predict(x_test, verbose=0).argmax(1)
    f1 = {}
    for c, name in enumerate(CLASSES):
        tp = np.sum((pred == c) & (y_true == c))
        p = tp / max(np.sum(pred == c), 1); r = tp / max(np.sum(y_true == c), 1)
        f1[f"f1_{name}"] = float(2 * p * r / max(p + r, 1e-9))
    res = dict(cfg, run_id=run_id, test_acc=float(test_acc), test_loss=float(test_loss),
               macro_f1=float(np.mean(list(f1.values()))), **f1,
               best_val_acc=float(max(hist["val_accuracy"])), best_val_loss=float(min(hist["val_loss"])),
               epochs_frozen=frozen_epochs,
               epochs_ft=len(hist["loss"]) if cfg["unfreeze"] != 0 else 0,
               minutes=round(minutes, 1))
    h = pd.DataFrame(hist); h.insert(0, "epoch", range(1, len(h) + 1)); h.insert(0, "run_id", run_id)
    h.to_csv(RUN_DIR / f"hist_{run_id}.csv", index=False)
    pd.DataFrame([res]).to_csv(RUN_DIR / f"run_{run_id}.csv", index=False)  # written last = run is done
    print(f"  -> {run_id}: test acc {test_acc:.4f} | macro F1 {res['macro_f1']:.4f} | {minutes:.0f} min", flush=True)

def fresh(weights):
    keras.backend.clear_session(); gc.collect(); keras.utils.set_random_seed(SEED)
    return build_model(weights)

# ------------------------------- THE GRID ------------------------------
T0 = time.time()
over_budget = lambda: (time.time() - T0) / 3600 > TIME_BUDGET_H
combos = list(itertools.product(GRID["weights"], GRID["optimizer"], GRID["lr"]))[SHARD[0]::SHARD[1]]
print(f"{len(combos)} (weights, optimizer, lr) combinations on this shard, "
      f"{len(GRID['unfreeze'])} fine-tuning depths each\n")

for w, opt, lr in combos:
    base_id = f"{w}_{opt}_lr{lr:g}"
    ckpt = RUN_DIR / f"{base_id}_head.weights.h5"
    frozen_csv = RUN_DIR / f"run_{base_id}_unf0.csv"
    todo = [n for n in GRID["unfreeze"] if not (RUN_DIR / f"run_{base_id}_unf{n}.csv").exists()]
    frozen_done = frozen_csv.exists() and ckpt.exists()
    if frozen_done and not todo:
        continue
    if over_budget():
        print("Time budget used up - stopping."); break
    print(f"=== {base_id} ===", flush=True)

    # Stage 1: head only (trained once, reused for every unfreeze depth)
    if not frozen_done:
        t = time.time(); model, base = fresh(w)
        hist = fit_stage(model, opt, lr, MAX_EPOCHS_FROZEN, "frozen")
        model.save_weights(ckpt)
        evaluate_and_save(f"{base_id}_unf0", dict(weights=w, optimizer=opt, lr=lr, unfreeze=0),
                          model, hist, len(hist["loss"]), (time.time() - t) / 60)
    frozen_epochs = int(pd.read_csv(frozen_csv)["epochs_frozen"].iloc[0])

    # Stage 2: fine-tune last N layers, starting from the stage-1 head
    for n in todo:
        if over_budget():
            print("Time budget used up - stopping."); break
        t = time.time(); model, base = fresh(w)
        model.load_weights(ckpt)
        set_unfrozen(base, n)
        hist = fit_stage(model, opt, lr * FT_LR_FACTOR, MAX_EPOCHS_FT, f"ft-{n}")
        evaluate_and_save(f"{base_id}_unf{n}", dict(weights=w, optimizer=opt, lr=lr, unfreeze=n),
                          model, hist, frozen_epochs, (time.time() - t) / 60)

# -------------------------------- RESULTS ------------------------------
# Merges every run_*.csv / hist_*.csv in RUN_DIR (yours + your teammate's).
run_files = sorted(RUN_DIR.glob("run_*.csv"))
if not run_files:
    print("No finished runs yet.")
else:
    df = pd.concat([pd.read_csv(p) for p in run_files], ignore_index=True)
    df = df.sort_values("test_acc", ascending=False).reset_index(drop=True)
    df.to_csv(RUN_DIR / "grid_summary.csv", index=False)
    pd.concat([pd.read_csv(p) for p in sorted(RUN_DIR.glob("hist_*.csv"))],
              ignore_index=True).to_csv(RUN_DIR / "grid_histories.csv", index=False)

    cols = ["weights", "optimizer", "lr", "unfreeze", "test_acc", "macro_f1", "test_loss",
            "best_val_acc", "epochs_frozen", "epochs_ft", "minutes"]
    print(f"\n{len(df)} finished runs, sorted by test accuracy (unfreeze 0 = frozen head only)")
    print(df[cols].round(4).to_string(index=False))

    # ImageNet vs RadImageNet, matched on optimizer / lr / unfreeze depth
    pair = df.pivot_table(index=["optimizer", "lr", "unfreeze"], columns="weights", values="test_acc")
    if {"imagenet", "radimagenet"} <= set(pair.columns):
        pair["rad - imagenet"] = pair["radimagenet"] - pair["imagenet"]
        print("\nTest accuracy, matched pairs:")
        print(pair.round(4).to_string())
        pair.to_csv(RUN_DIR / "grid_matched_pairs.csv")