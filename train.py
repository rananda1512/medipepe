import os
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import Sequence
from model import MobileFaceNet

# =========================
# PARAMETER
# =========================
IMAGE_SIZE = 112
EMBEDDING_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 10
DATASET_DIR = "./Datasets/ProcessedTrainings"  # ⬅️ gunakan dataset hasil preprocessing
MODEL_SAVE_PATH = "models/mobilefacenet_triplet.keras"

# =========================
# TRIPLET LOSS
# =========================
def triplet_loss(y_true, y_pred, alpha=0.2):
    total_len = y_pred.shape[1] // 3
    anchor = y_pred[:, 0:total_len]
    positive = y_pred[:, total_len:2 * total_len]
    negative = y_pred[:, 2 * total_len:3 * total_len]

    pos_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
    neg_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)

    basic_loss = pos_dist - neg_dist + alpha
    loss = tf.reduce_mean(tf.maximum(basic_loss, 0.0))
    return loss

# =========================
# TRIPLET DATA GENERATOR
# =========================
class TripletGenerator(Sequence):
    def __init__(self, dataset_dir, batch_size, image_size, **kwargs):
        super().__init__(**kwargs)
        self.dataset_dir = dataset_dir
        self.batch_size = batch_size
        self.image_size = image_size

        # daftar identitas (folder = nama orang)
        self.persons = os.listdir(dataset_dir)
        self.person_to_images = {
            person: [
                os.path.join(dataset_dir, person, img)
                for img in os.listdir(os.path.join(dataset_dir, person))
            ]
            for person in self.persons
        }

        # filter: hanya ambil user dengan ≥2 gambar
        self.persons = [p for p in self.persons if len(self.person_to_images[p]) >= 2]

        if len(self.persons) < 2:
            raise ValueError("❌ Dataset terlalu sedikit. Minimal 2 orang dengan ≥2 gambar per orang.")

        self.datagen = ImageDataGenerator(rescale=1./255)

    def __len__(self):
        return 100  # langkah per epoch (bisa disesuaikan)

    def __getitem__(self, idx):
        anchors, positives, negatives = [], [], []

        while len(anchors) < self.batch_size:
            # pilih anchor class
            anchor_person = random.choice(self.persons)
            if len(self.person_to_images[anchor_person]) < 2:
                continue

            positive_person = anchor_person
            negative_person = random.choice([p for p in self.persons if p != anchor_person])

            # pilih gambar
            anchor_img, positive_img = random.sample(self.person_to_images[anchor_person], 2)
            negative_img = random.choice(self.person_to_images[negative_person])

            # load dan preprocess
            def load_img(path):
                img = tf.keras.utils.load_img(path, target_size=(self.image_size, self.image_size))
                img = tf.keras.utils.img_to_array(img)
                return img / 255.0

            anchors.append(load_img(anchor_img))
            positives.append(load_img(positive_img))
            negatives.append(load_img(negative_img))

        return (
            {
                "anchor": np.array(anchors),
                "positive": np.array(positives),
                "negative": np.array(negatives),
            },
            np.zeros((len(anchors),))  # jumlah label sesuai batch aktual
        )

# =========================
# MODEL
# =========================
base_model = MobileFaceNet(
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    embedding_size=EMBEDDING_SIZE
)

# input dengan nama jelas
input_anchor = tf.keras.layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="anchor")
input_positive = tf.keras.layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="positive")
input_negative = tf.keras.layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="negative")

embedding_anchor = base_model(input_anchor)
embedding_positive = base_model(input_positive)
embedding_negative = base_model(input_negative)

# gabungkan embedding
merged_output = tf.keras.layers.Concatenate(axis=1)([
    embedding_anchor, embedding_positive, embedding_negative
])

triplet_model = tf.keras.Model(
    [input_anchor, input_positive, input_negative],
    merged_output
)

triplet_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss=triplet_loss
)

# =========================
# TRAINING
# =========================
train_gen = TripletGenerator(DATASET_DIR, BATCH_SIZE, IMAGE_SIZE)

history = triplet_model.fit(train_gen, epochs=EPOCHS)

# =========================
# SAVE BASE MODEL
# =========================
os.makedirs("models", exist_ok=True)
base_model.save(MODEL_SAVE_PATH)
print(f"✅ Model disimpan di {MODEL_SAVE_PATH}")
