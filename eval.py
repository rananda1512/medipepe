import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score
import cv2
from preprocess import detect_and_preprocess  # pakai file preprocess yang kamu punya
from model import L2Norm
# =========================
# PARAMETER
# =========================
IMAGE_SIZE = 112
MODEL_PATH = "models/mobilefacenet_triplet.keras"
TEST_DIR = "./Datasets/Evalu"
PROCESSED_DIR = "./Datasets/Testings_processed"

# =========================
# LOAD MODEL
# =========================
base_model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={"L2Norm": L2Norm},  # <=== tambahkan ini
    compile=False
)

# =========================
# PREPROCESS SEMUA GAMBAR TESTING
# =========================
os.makedirs(PROCESSED_DIR, exist_ok=True)

for person in os.listdir(TEST_DIR):
    person_dir = os.path.join(TEST_DIR, person)
    save_person_dir = os.path.join(PROCESSED_DIR, person)
    os.makedirs(save_person_dir, exist_ok=True)

    for img_name in os.listdir(person_dir):
        src_path = os.path.join(person_dir, img_name)
        save_path = os.path.join(save_person_dir, img_name)
        if not os.path.exists(save_path):  # skip kalau sudah diproses
            detect_and_preprocess(src_path, save_path, image_size=IMAGE_SIZE)

# =========================
# FUNGSI PENGAMBILAN EMBEDDING
# =========================
def preprocess(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

def get_embedding(img_path):
    img = preprocess(img_path)
    if img is None:
        return None
    return base_model.predict(img, verbose=0)[0]

# =========================
# BUAT PASANGAN DATA (POS & NEG)
# =========================
pairs = []
labels = []  # 1 = same person, 0 = different person

persons = os.listdir(PROCESSED_DIR)

for person in persons:
    imgs = [os.path.join(PROCESSED_DIR, person, f) for f in os.listdir(os.path.join(PROCESSED_DIR, person))]
    
    # pasangan positif
    if len(imgs) >= 2:
        for i in range(len(imgs) - 1):
            emb1 = get_embedding(imgs[i])
            emb2 = get_embedding(imgs[i+1])
            if emb1 is not None and emb2 is not None:
                pairs.append((emb1, emb2))
                labels.append(1)
    
    # pasangan negatif
    other_person = np.random.choice([p for p in persons if p != person])
    other_img = os.path.join(PROCESSED_DIR, other_person, os.listdir(os.path.join(PROCESSED_DIR, other_person))[0])
    emb1 = get_embedding(imgs[0])
    emb2 = get_embedding(other_img)
    if emb1 is not None and emb2 is not None:
        pairs.append((emb1, emb2))
        labels.append(0)

# =========================
# EVALUASI
# =========================
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

y_true, y_pred = [], []
threshold = 0.7  # bisa di-tune

for (emb1, emb2), label in zip(pairs, labels):
    sim = cosine_similarity(emb1, emb2)
    pred = 1 if sim >= threshold else 0
    y_true.append(label)
    y_pred.append(pred)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)

print(f"✅ Accuracy: {accuracy:.4f}")
print(f"✅ Precision: {precision:.4f}")
