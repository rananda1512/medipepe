import cv2
import mediapipe as mp
import os

mp_face_detection = mp.solutions.face_detection

def detect_and_preprocess(image_path, save_path, image_size=112):
    img = cv2.imread(image_path)
    if img is None:
        print(f"⚠️ Gagal membaca {image_path}")
        return None

    with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = detector.process(img_rgb)

        if not results.detections:
            print(f"❌ Tidak ada wajah di {image_path}")
            return None

        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            h, w, _ = img.shape

            # hitung koordinat crop
            x = max(0, int(bbox.xmin * w))
            y = max(0, int(bbox.ymin * h))
            w_box = int(bbox.width * w)
            h_box = int(bbox.height * h)

            # pastikan tidak keluar gambar
            x2 = min(w, x + w_box)
            y2 = min(h, y + h_box)

            if x2 <= x or y2 <= y:  
                print(f"⚠️ Bounding box tidak valid di {image_path}")
                return None

            # 🚀 ambil hanya 60% atas wajah (mata & jidat)
            y2 = y + int(h_box * 0.6)

            face = img[y:y2, x:x2]
            if face.size == 0:
                print(f"⚠️ Crop wajah kosong di {image_path}")
                return None

            face = cv2.resize(face, (image_size, image_size))

            # pastikan folder ada
            dir_path = os.path.dirname(save_path)
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)

            cv2.imwrite(save_path, face)
            return save_path
    return None
