"""Step-by-step TensorFlow check run inside the Linux container: install, import, fit, save, load."""
import importlib.metadata as md, platform, sys
print("python", sys.version.split()[0], platform.platform())
for name in ("tensorflow", "keras", "numpy", "pandas", "pytest"):
    print("installed", name, md.version(name))
import tensorflow as tf
print("import tensorflow OK", tf.__version__)
import keras, numpy as np, tempfile, os
keras.utils.set_random_seed(42)
X = np.random.default_rng(0).normal(size=(600, 5)).astype("float32")
y = (X[:, 0] > 0).astype(int)
seq = np.stack([X[i - 15:i + 1] for i in range(15, len(X))]); tgt = y[15:]
m = keras.Sequential([keras.layers.Input(shape=seq.shape[1:]), keras.layers.LSTM(8), keras.layers.Dropout(0.2), keras.layers.Dense(1, activation="sigmoid")])
m.compile(optimizer="adam", loss="binary_crossentropy")
m.fit(seq, tgt, epochs=1, batch_size=64, verbose=0); print("fit OK")
path = os.path.join(tempfile.mkdtemp(), "lstm.keras"); m.save(path); print("save OK", os.path.getsize(path), "bytes")
a = m.predict(seq[:5], verbose=0); b = keras.models.load_model(path).predict(seq[:5], verbose=0)
print("load OK; max |difference| after reload:", float(abs(a - b).max()))
