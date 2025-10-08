import firebase_admin
from firebase_admin import credentials, db

# Ganti dengan path ke file serviceAccountKey.json milikmu
cred = credentials.Certificate("skripsi-e6c33-firebase-adminsdk-fbsvc-ad2e298c64.json")

# URL database realtime kamu
db_url = "https://skripsi-e6c33-default-rtdb.firebaseio.com/"

# Inisialisasi Firebase
if not firebase_admin._apps:
    firebase_admin.initialize_app(cred, {
        "databaseURL": db_url
    })

# Tes tulis data
ref = db.reference("/")
ref.child("test_connection").set({"status": "connected"})

# Tes baca data
result = ref.child("test_connection").get()
print("🔥 Firebase Connected:", result)
