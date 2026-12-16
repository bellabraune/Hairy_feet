"""Build and fine-tune the InceptionV3 classifier used in all experiments."""
from tensorflow import keras
from tensorflow.keras import layers


def build_classifier(weights, data_aug, optimizer, input_shape=(299, 299, 3)):
    """
    InceptionV3 base (frozen) with a new classification head for 4 classes.

    weights: "imagenet" or the path to a weights file (e.g. RadImageNet).
    Returns the full model and its base, so the base can be unfrozen later.
    """
    base = keras.applications.InceptionV3(
        weights=weights, include_top=False, input_shape=input_shape
    )
    # freeze weights and only train classification layer
    base.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = data_aug(inputs)
    # rescale inputs to [-1, 1], as expected by inceptionv3
    x = keras.applications.inception_v3.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(4, activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer=optimizer, loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model, base


def fine_tune(model, base, x_train, x_val, n_layers=30, epochs=10,
              optimizer=None, callbacks=None):
    """
    Unfreeze the last n_layers of the base (BatchNorm stays frozen) and
    train further. Defaults: SGD (lr 0.0001, momentum 0.9) and early
    stopping with patience 2. Returns the history.
    """
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False

    if optimizer is None:
        optimizer = keras.optimizers.SGD(learning_rate=0.0001, momentum=0.9)
    if callbacks is None:
        callbacks = [keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True)]

    model.compile(optimizer=optimizer, loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model.fit(x_train, validation_data=x_val, epochs=epochs,
                     callbacks=callbacks)
