
import os
import sys
import argparse
import numpy as np
import cv2
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from collections import deque
import time

# ─── CONFIG ─────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
LSTM_SEQ_LEN = 16

# History untuk smoothing prediksi
PRED_HISTORY_SIZE = 15  # frame history untuk majority voting

LEVEL_NAMES = {
    1: "SADAR PENUH",
    2: "SEDIKIT MENGANTUK",
    3: "CUKUP MENGANTUK",
    4: "SANGAT MENGANTUK",
    5: "MICROSLEEP !",
}

LEVEL_COLORS = {
    1: (0, 255, 0),     # Hijau
    2: (0, 255, 255),   # Kuning
    3: (0, 165, 255),   # Orange
    4: (0, 0, 255),     # Merah
    5: (0, 0, 200),     # Merah tua
}

# ─── Import model class ───
sys.path.insert(0, BASE_DIR)
from step3_train_lstm_fdnn import FDNN, LSTMDrowsiness


class FeatureExtractor:
    """MobileNetV2 feature extractor (sama dengan training)."""
    def __init__(self):
        weights = MobileNet_V2_Weights.IMAGENET1K_V1
        self.model = mobilenet_v2(weights=weights)
        self.model.classifier = nn.Identity()
        self.model.eval().to(DEVICE)

        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def extract(self, image_bgr):
        """Ekstrak fitur 1280-d dari gambar BGR (numpy array)."""
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        tensor = self.transform(img_pil).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            feat = self.model(tensor)
        return feat.cpu().numpy().flatten()


class FaceDetector:
    """Deteksi wajah + estimasi region mata & mulut dengan OpenCV Haar Cascade."""
    def __init__(self):
        # Path ke OpenCV Haar Cascades bawaan
        cv2_dir = os.path.dirname(cv2.__file__)
        cascade_path = os.path.join(cv2_dir, "data")

        self.face_cascade = cv2.CascadeClassifier(
            os.path.join(cascade_path, "haarcascade_frontalface_default.xml")
        )
        self.smile_cascade = cv2.CascadeClassifier(
            os.path.join(cascade_path, "haarcascade_smile.xml")
        )

        if self.face_cascade.empty():
            raise RuntimeError("Gagal load haarcascade_frontalface_default.xml")

    def detect(self, frame):
        """Deteksi wajah, return crop mata & mulut."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Equalize histogram untuk pencahayaan lebih baik
        gray = cv2.equalizeHist(gray)

        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
        )

        if len(faces) == 0:
            return None, None, None

        # Ambil wajah terbesar
        (fx, fy, fw, fh) = max(faces, key=lambda r: r[2] * r[3])

        # ─── Region mata: proporsional (konsisten utk mata terbuka & tertutup) ───
        # Eye cascade gagal saat mata tertutup → pakai proporsi wajah selalu
        ecx1 = max(0, fx + int(fw * 0.05))
        ecy1 = max(0, fy + int(fh * 0.12))
        ecx2 = min(w, fx + int(fw * 0.95))
        ecy2 = min(h, fy + int(fh * 0.48))
        eye_crop = frame[ecy1:ecy2, ecx1:ecx2]

        # ─── Region mulut: 1/2 bawah wajah ───
        mouth_region_y1 = fy + int(fh * 0.55)
        mouth_region_y2 = fy + int(fh * 0.95)
        mouth_region_x1 = fx + int(fw * 0.15)
        mouth_region_x2 = fx + int(fw * 0.85)
        mouth_roi_gray = gray[mouth_region_y1:mouth_region_y2,
                              mouth_region_x1:mouth_region_x2]

        # Deteksi senyum/mulut
        smiles = self.smile_cascade.detectMultiScale(
            mouth_roi_gray, scaleFactor=1.2, minNeighbors=15, minSize=(25, 15)
        )

        if len(smiles) >= 1:
            # Ambil smile terbesar
            (sx, sy, sw, sh) = max(smiles, key=lambda s: s[2] * s[3])
            margin_x = int(sw * 0.3)
            margin_y = int(sh * 0.5)
            mx1 = max(0, mouth_region_x1 + sx - margin_x)
            my1 = max(0, mouth_region_y1 + sy - margin_y)
            mx2 = min(w, mouth_region_x1 + sx + sw + margin_x)
            my2 = min(h, mouth_region_y1 + sy + sh + margin_y)
            mouth_crop = frame[my1:my2, mx1:mx2]
        else:
            # Fallback: proporsi wajah
            mx1 = fx + int(fw * 0.2)
            my1 = fy + int(fh * 0.6)
            mx2 = fx + int(fw * 0.8)
            my2 = fy + int(fh * 0.9)
            mouth_crop = frame[my1:my2, mx1:mx2]

        # Validasi crop
        if eye_crop is None or eye_crop.size == 0 or eye_crop.shape[0] < 10 or eye_crop.shape[1] < 10:
            eye_crop = None
        if mouth_crop is None or mouth_crop.size == 0 or mouth_crop.shape[0] < 10 or mouth_crop.shape[1] < 10:
            mouth_crop = None

        face_bbox = (fx, fy, fx + fw, fy + fh)
        return eye_crop, mouth_crop, face_bbox

    def close(self):
        pass  # Haar Cascade tidak perlu explicit close


def load_model(model_type="fdnn"):
    """Load model terlatih."""
    if model_type == "fdnn":
        model = FDNN(input_dim=2560, num_classes=5).to(DEVICE)
        path = os.path.join(MODEL_DIR, "best_fdnn.pth")
        model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    else:
        model = LSTMDrowsiness(input_dim=160, num_classes=5).to(DEVICE)
        path = os.path.join(MODEL_DIR, "best_lstm.pth")
        model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model


def predict_fdnn(model, eye_feat, mouth_feat):
    """Prediksi dengan FDNN."""
    combined = np.concatenate([eye_feat, mouth_feat])
    tensor = torch.tensor(combined, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]
        pred = output.argmax(dim=1).item() + 1  # 0-4 → 1-5
    return pred, probs


def predict_lstm(model, eye_feat, mouth_feat):
    """Prediksi dengan LSTM (reshape ke sequence)."""
    combined = np.concatenate([eye_feat, mouth_feat])
    # Reshape: 2560 → 16 × 160
    combined = combined[:LSTM_SEQ_LEN * 160].reshape(1, LSTM_SEQ_LEN, 160)
    tensor = torch.tensor(combined, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]
        pred = output.argmax(dim=1).item() + 1
    return pred, probs


def draw_ui(frame, level, probs, face_bbox, fps, model_name, history, cam_idx=0, cam_count=1):
    """Gambar tampilan UI di frame."""
    h, w = frame.shape[:2]

    # ─── Overlay semi-transparan ───
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 100), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # ─── Level saat ini (besar) ───
    color = LEVEL_COLORS.get(level, (255, 255, 255))
    label = LEVEL_NAMES.get(level, "UNKNOWN")
    cv2.putText(frame, f"LEVEL {level}: {label}", (20, 35),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, color, 2)
    cv2.putText(frame, f"Model: {model_name.upper()} | FPS: {fps:.1f} | Kamera [{cam_idx+1}/{cam_count}] (C=ganti)", (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, "Q=Keluar | R=Reset | C=Ganti Kamera", (20, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    # ─── Tombol kamera visual (kanan atas) ───
    if cam_count > 1:
        btn_x = w - 170
        btn_y = 20
        btn_w = 150
        btn_h = 50
        cv2.rectangle(frame, (btn_x, btn_y), (btn_x + btn_w, btn_y + btn_h), (50, 50, 50), -1)
        cv2.rectangle(frame, (btn_x, btn_y), (btn_x + btn_w, btn_y + btn_h), (0, 255, 255), 2)
        cv2.putText(frame, "📷 GANTI KAMERA", (btn_x + 5, btn_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(frame, f"[{cam_idx+1}/{cam_count}]  Tekan C", (btn_x + 5, btn_y + 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    # ─── Probability bars ───
    bar_x = 20
    bar_y = h - 150
    bar_w = 200
    bar_h = 18
    gap = 4

    cv2.putText(frame, "Probabilitas:", (bar_x, bar_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    for i in range(5):
        py = bar_y + i * (bar_h + gap)
        prob = probs[i]
        # Background
        cv2.rectangle(frame, (bar_x, py), (bar_x + bar_w, py + bar_h), (60, 60, 60), -1)
        # Fill
        fill_w = int(bar_w * prob)
        cv2.rectangle(frame, (bar_x, py), (bar_x + fill_w, py + bar_h),
                      LEVEL_COLORS.get(i + 1, (255, 255, 255)), -1)
        # Label
        cv2.putText(frame, f"L{i+1}: {prob:.0%}", (bar_x + 5, py + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # ─── History trend (mini bar chart) ───
    if len(history) > 1:
        trend_x = w - 220
        trend_y = h - 150
        cv2.putText(frame, "Trend Level:", (trend_x, trend_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        hist_list = list(history)
        max_show = min(50, len(hist_list))
        hist_show = hist_list[-max_show:]

        chart_h = 100
        chart_w = 200
        for j in range(1, len(hist_show)):
            x1 = trend_x + int((j - 1) * chart_w / max_show)
            x2 = trend_x + int(j * chart_w / max_show)
            y1_val = hist_show[j - 1]
            y2_val = hist_show[j]
            y1 = trend_y + chart_h - int((y1_val - 1) * chart_h / 4)
            y2 = trend_y + chart_h - int((y2_val - 1) * chart_h / 4)
            cv2.line(frame, (x1, y1), (x2, y2),
                     LEVEL_COLORS.get(int(y2_val), (255, 255, 255)), 2)

    # ─── Face bbox ───
    if face_bbox:
        fx1, fy1, fx2, fy2 = face_bbox
        cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), color, 2)

    return frame


def list_cameras():
    """Cari semua kamera yang tersedia (dengan DSHOW utk Windows)."""
    cameras = []
    for i in range(10):
        # CAP_DSHOW = backend DirectShow (lebih cepat & stabil di Windows)
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cameras.append((i, w, h))
            cap.release()
        else:
            cap.release()
    return cameras


def open_camera(idx):
    """Buka kamera dengan CAP_DSHOW (hindari hang)."""
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def main():
    parser = argparse.ArgumentParser(description="Real-time Drowsiness Detection")
    parser.add_argument("--model", type=str, default="both",
                        choices=["fdnn", "lstm", "both"],
                        help="Model untuk inferensi (default: fdnn)")
    parser.add_argument("--camera", type=int, default=-1,
                        help="Index kamera (-1 = pilih interaktif, 0/1/2...)")
    parser.add_argument("--list-cameras", action="store_true",
                        help="Tampilkan daftar kamera lalu keluar")
    parser.add_argument("--width", type=int, default=960,
                        help="Lebar window awal (default: 960)")
    parser.add_argument("--height", type=int, default=720,
                        help="Tinggi window awal (default: 720)")
    args = parser.parse_args()

    print("=" * 55)
    print("  REAL-TIME DETEKSI KANTUK 5-LEVEL")
    print(f"  Model: {args.model.upper()}  |  Device: {DEVICE}")
    print("=" * 55)

    # ─── Cari kamera ───
    cameras = list_cameras()
    if not cameras:
        print("\n  ❌ Tidak ada kamera terdeteksi!")
        return

    if args.list_cameras:
        print(f"\n  📷 {len(cameras)} kamera terdeteksi:")
        for idx, w, h in cameras:
            print(f"     Index {idx}: {w}×{h}")
        return

    # Auto-pilih kamera pertama (atau sesuai --camera)
    camera_idx = cameras[0][0] if args.camera < 0 else args.camera
    if camera_idx not in [c[0] for c in cameras]:
        camera_idx = cameras[0][0]

    _, cam_w, cam_h = next(c for c in cameras if c[0] == camera_idx)
    print(f"\n  📷 {len(cameras)} kamera tersedia | Auto-pilih index {camera_idx} ({cam_w}×{cam_h})")
    if len(cameras) > 1:
        print("  Tekan 'C' di window untuk ganti kamera")
    print("\n  Memuat model & detector...")

    # Load feature extractor (shared)
    extractor = FeatureExtractor()

    # Load model(s)
    if args.model == "both":
        model_fdnn = load_model("fdnn")
        model_lstm = load_model("lstm")
        print("  ✓ FDNN + LSTM loaded")
        model_name = "FDNN+LSTM"
    elif args.model == "lstm":
        model_lstm = load_model("lstm")
        model_fdnn = None
        model_name = "LSTM"
        print("  ✓ LSTM loaded")
    else:
        model_fdnn = load_model("fdnn")
        model_lstm = None
        model_name = "FDNN"
        print("  ✓ FDNN loaded")

    # Face detector
    detector = FaceDetector()
    print("  ✓ OpenCV Haar Cascade ready")

    # Webcam
    print(f"  Membuka kamera index {camera_idx}...")
    cap = open_camera(camera_idx)
    if cap is None:
        print(f"  ❌ Gagal membuka webcam index {camera_idx}!")
        return

    # ─── Buat window resizable ───
    window_name = "Drowsiness Detection - 5 Level"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window_name, args.width, args.height)
    print("  ✓ Webcam ready")
    print("\n  Kontrol: Q = Quit | R = Reset history")
    print("=" * 55 + "\n")

    # History untuk smoothing
    pred_history = deque(maxlen=PRED_HISTORY_SIZE)
    fps_history = deque(maxlen=30)
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # Mirror

        # ─── Deteksi wajah → crop mata & mulut ───
        eye_crop, mouth_crop, face_bbox = detector.detect(frame)

        if eye_crop is not None and mouth_crop is not None and \
           eye_crop.size > 0 and mouth_crop.size > 0:
            try:
                # Ekstrak fitur
                eye_feat = extractor.extract(eye_crop)
                mouth_feat = extractor.extract(mouth_crop)

                # Prediksi
                if args.model == "both":
                    p_fdnn, prob_fdnn = predict_fdnn(model_fdnn, eye_feat, mouth_feat)
                    p_lstm, prob_lstm = predict_lstm(model_lstm, eye_feat, mouth_feat)
                    # Ensemble: rata-rata probabilitas
                    probs = (prob_fdnn + prob_lstm) / 2
                    level = int(np.argmax(probs)) + 1
                elif args.model == "lstm":
                    level, probs = predict_lstm(model_lstm, eye_feat, mouth_feat)
                else:
                    level, probs = predict_fdnn(model_fdnn, eye_feat, mouth_feat)

                # Smoothing: majority vote dari history
                pred_history.append(level)
                if len(pred_history) >= 5:
                    # Ambil level yang paling sering muncul
                    from collections import Counter
                    level = Counter(pred_history).most_common(1)[0][0]

            except Exception as e:
                level = 1
                probs = np.ones(5) / 5
        else:
            level = 1
            probs = np.ones(5) / 5

        # ─── FPS ───
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 0.001)
        fps_history.append(fps)
        avg_fps = np.mean(fps_history)
        prev_time = curr_time

    # ─── Draw UI ───
        display_frame = frame.copy()

        # Dapatkan ukuran window saat ini (untuk UI adaptif)
        win_rect = cv2.getWindowImageRect(window_name)
        scaled_bbox = face_bbox  # default: original
        if win_rect:
            win_w, win_h = win_rect[2], win_rect[3]
            # Scale frame ke ukuran window
            scale = min(win_w / frame.shape[1], win_h / frame.shape[0])
            new_w = int(frame.shape[1] * scale)
            new_h = int(frame.shape[0] * scale)
            display_frame = cv2.resize(frame, (new_w, new_h))
            # Padding jika aspect ratio berbeda
            if new_w != win_w or new_h != win_h:
                padded = np.zeros((win_h, win_w, 3), dtype=np.uint8)
                pad_x = (win_w - new_w) // 2
                pad_y = (win_h - new_h) // 2
                padded[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = display_frame
                display_frame = padded
            # Scale face_bbox agar sesuai dengan display_frame
            if face_bbox:
                scaled_bbox = (
                    int(face_bbox[0] * scale) + (win_w - new_w) // 2,
                    int(face_bbox[1] * scale) + (win_h - new_h) // 2,
                    int(face_bbox[2] * scale) + (win_w - new_w) // 2,
                    int(face_bbox[3] * scale) + (win_h - new_h) // 2,
                )

        display_frame = draw_ui(display_frame, level, probs, scaled_bbox, avg_fps,
                                model_name, pred_history, camera_idx, len(cameras))

        # ─── Alarm suara (level 4 & 5) ───
        if level >= 4:
            cv2.putText(display_frame, "PERINGATAN! MENGANTUK BERAT!",
                        (display_frame.shape[1] // 2 - 250, display_frame.shape[0] - 30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 0, 255), 2)
            # Beep sound (Windows)
            try:
                import winsound
                if level >= 5:
                    winsound.Beep(1000, 300)  # Freq 1000Hz, 300ms
                else:
                    winsound.Beep(800, 200)
            except ImportError:
                pass  # Non-Windows OS

        # Tampilkan
        cv2.imshow(window_name, display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            pred_history.clear()
            print("  🔄 History di-reset")
        elif key == ord("c") and len(cameras) > 1:
            # Ganti kamera dengan visual feedback
            cap.release()
            current_pos = [c[0] for c in cameras].index(camera_idx)
            next_pos = (current_pos + 1) % len(cameras)
            camera_idx = cameras[next_pos][0]
            _, cam_w, cam_h = cameras[next_pos]

            # Tampilkan "switching..." di layar selama transisi
            switch_frame = display_frame.copy()
            cv2.putText(switch_frame, f"Switching ke kamera [{camera_idx}]...",
                        (switch_frame.shape[1]//2 - 200, switch_frame.shape[0]//2),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(window_name, switch_frame)
            cv2.waitKey(1)

            new_cap = open_camera(camera_idx)
            if new_cap is not None:
                cap = new_cap
                print(f"  📷 Ganti ke kamera [{camera_idx}] {cam_w}x{cam_h}")
                pred_history.clear()
            else:
                print(f"  ⚠ Gagal buka kamera [{camera_idx}], kembali ke sebelumnya")
                camera_idx = cameras[current_pos][0]
                cap = open_camera(camera_idx)
                if cap is None:
                    print("  ❌ Semua kamera gagal dibuka!")
                    break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("\n  ✅ Program selesai.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  ⏹ Program dihentikan (Ctrl+C)")
    except Exception as e:
        print(f"\n  ❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        print("\n  💡 Pastikan:")
        print("    1. Virtual environment aktif: .\\.venv\\Scripts\\Activate.ps1")
        print("    2. Model sudah dilatih: python main.py")
        print("    3. Webcam tersedia dan tidak digunakan aplikasi lain")
