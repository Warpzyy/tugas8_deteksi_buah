import os
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
from tqdm import tqdm

# ── Konfigurasi ──────────────────────────────────────────
IMG_SIZE = (64, 64)
TRAIN_DIR = 'dataset/train'
TEST_DIR  = 'dataset/test'
MODEL_PATH = 'model.pkl'
ENCODER_PATH = 'label_encoder.pkl'

CLASSES = [
    'freshapples', 'freshbanana', 'freshoranges',
    'rottenapples', 'rottenbanana', 'rottenoranges',
    'unripe apple', 'unripe banana', 'unripe orange'
]

# ── Fungsi load gambar ────────────────────────────────────
def load_images(data_dir):
    X, y = [], []
    for label in CLASSES:
        folder = os.path.join(data_dir, label)
        if not os.path.exists(folder):
            print(f"[WARNING] Folder tidak ditemukan: {folder}")
            continue
        files = os.listdir(folder)
        print(f"Loading '{label}' — {len(files)} gambar")
        for fname in tqdm(files, desc=label, leave=False):
            fpath = os.path.join(folder, fname)
            try:
                img = Image.open(fpath).convert('RGB').resize(IMG_SIZE)
                X.append(np.array(img).flatten())
                y.append(label)
            except Exception as e:
                print(f"  [SKIP] {fname}: {e}")
    return np.array(X), np.array(y)

# ── Load dataset ──────────────────────────────────────────
print("\n📂 Loading data training...")
X_train, y_train = load_images(TRAIN_DIR)

print("\n📂 Loading data testing...")
X_test, y_test = load_images(TEST_DIR)

print(f"\n✅ Train: {X_train.shape[0]} gambar | Test: {X_test.shape[0]} gambar")

# ── Encode label ──────────────────────────────────────────
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc  = le.transform(y_test)

# ── Training Random Forest ────────────────────────────────
print("\n🌲 Training Random Forest...")
clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=1)
clf.fit(X_train, y_train_enc)

# ── Evaluasi ──────────────────────────────────────────────
print("\n📊 Evaluasi Model:")
y_pred = clf.predict(X_test)
print(f"Akurasi: {accuracy_score(y_test_enc, y_pred) * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test_enc, y_pred, target_names=le.classes_))

# ── Simpan model ──────────────────────────────────────────
joblib.dump(clf, MODEL_PATH)
joblib.dump(le, ENCODER_PATH)
print(f"\n✅ Model disimpan → {MODEL_PATH}")
print(f"✅ Label encoder disimpan → {ENCODER_PATH}")