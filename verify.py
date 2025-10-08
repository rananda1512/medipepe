import os
import cv2
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics.pairwise import cosine_similarity
from model import L2Norm
from preprocess import detect_and_preprocess  # ⬅️ import preprocessing

# =========================
# LOAD MODEL
# =========================
MODEL_PATH = "models/mobilefacenet_triplet.keras"
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False,
    custom_objects={"L2Norm": L2Norm}
)

DB_PATH = "face_db.json"

# =========================
# GET EMBEDDING
# =========================
def get_embedding(img_path, image_size=112):
    # 🔹 Preprocess dulu (crop 60% atas wajah)
    temp_path = "temp_preprocessed.jpg"
    processed_path = detect_and_preprocess(img_path, temp_path, image_size=image_size)

    if processed_path is None:
        raise ValueError(f"Gagal preprocess gambar {img_path}")

    # load gambar hasil preprocessing
    img = cv2.imread(processed_path)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    emb = model.predict(img, verbose=0)[0]
    return emb / np.linalg.norm(emb)  # normalisasi L2


# =========================
# SIMPAN / MUAT DATABASE
# =========================
def load_db():
    if not os.path.exists(DB_PATH):
        return {}
    with open(DB_PATH, "r") as f:
        return json.load(f)

def save_db(db):
    with open(DB_PATH, "w") as f:
        json.dump(db, f)


# =========================
# REGISTER USER
# =========================
def register_user(img_path, name):
    embedding = get_embedding(img_path).tolist()

    db = load_db()
    db[name] = embedding
    save_db(db)
    print(f"✅ {name} berhasil didaftarkan ke database JSON")


# =========================
# VERIFY USER
# =========================
def verify_user(img_path, threshold=0.6):
    db = load_db()
    if not db:
        print("⚠️ Database masih kosong")
        return None

    emb = get_embedding(img_path)
    best_match = None
    best_score = -1

    for name, ref_emb in db.items():
        ref_emb = np.array(ref_emb)
        sim = cosine_similarity([emb], [ref_emb])[0][0]
        if sim > best_score:
            best_score = sim
            best_match = name

    if best_score >= threshold:
        return f"✅ Wajah cocok dengan {best_match} (similarity={best_score:.2f})"
    else:
        return f"❌ Wajah tidak dikenali (similarity={best_score:.2f})"


# =========================
# CONTOH PAKAI
# =========================
if __name__ == "__main__":
    # Registrasi wajah (sekali saja per user)
    register_user("./Datasets/Testings/1 (159).jpg", "Rizki")

    # Verifikasi wajah
    result = verify_user("./Datasets/Testings/1 (160).jpg")
    print(result)
