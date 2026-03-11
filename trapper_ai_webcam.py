"""
TrapperAI Webcam – Echtzeit-Erkennung europäischer Säugetiere
Nutzt die Laptop-Kamera + OSCF/TrapperAI-v02.2024 (YOLOv8-m)

Setup:
    pip install ultralytics opencv-python huggingface_hub

Nutzung:
    python trapper_ai_webcam.py
    
    Tasten:
        Q / ESC  → Beenden
        S        → Screenshot speichern
        C        → Confidence-Schwelle umschalten (0.3 / 0.5 / 0.7)
"""

import cv2
import time
import sys
from pathlib import Path
from datetime import datetime

from ultralytics import YOLO
from huggingface_hub import hf_hub_download

# ──────────────────────────────────────────────
# Konfiguration
# ──────────────────────────────────────────────
REPO_ID = "OSCF/TrapperAI-v02.2024"
MODEL_FILE = "TrapperAI-v02.2024-YOLOv8-m.pt"
CONF_LEVELS = [0.3, 0.5, 0.7]
INITIAL_CONF = 0.5
IMG_SIZE = 640
CAMERA_INDEX = 0  # 0 = Standard-Webcam

# TrapperAI Klassen (18 europäische Säugetiere)
SPECIES = {
    0: "Badger",
    1: "Brown Bear",
    2: "Brown Hare",
    3: "Cat",
    4: "Chamois",
    5: "Dog",
    6: "Edible Dormouse",
    7: "European Bison",
    8: "Eurasian Lynx",
    9: "European Otter",
    10: "European Pine Marten",
    11: "Human",
    12: "Moose",
    13: "Red Deer",
    14: "Red Fox",
    15: "Roe Deer",       # ← Reh!
    16: "Wild Boar",
    17: "Wolf",
}

# Farben pro Klasse (BGR)
COLORS = {
    15: (0, 255, 0),     # Roe Deer → Grün
    13: (0, 200, 0),     # Red Deer → Dunkelgrün
    16: (0, 140, 255),   # Wild Boar → Orange
    17: (0, 0, 255),     # Wolf → Rot
    1:  (0, 0, 200),     # Brown Bear → Dunkelrot
}
DEFAULT_COLOR = (255, 180, 0)  # Blau für Rest


def download_model() -> str:
    """Lädt das TrapperAI-Modell von HuggingFace (einmalig)."""
    print(f"[*] Lade Modell von {REPO_ID} ...")
    path = hf_hub_download(repo_id=REPO_ID, filename=MODEL_FILE)
    print(f"[✓] Modell geladen: {path}")
    return path


def get_color(cls_id: int) -> tuple:
    return COLORS.get(cls_id, DEFAULT_COLOR)


def draw_detections(frame, results, conf_threshold):
    """Zeichnet Bounding-Boxes + Labels auf das Frame."""
    detections = []

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue

            cls_id = int(box.cls[0])
            species = SPECIES.get(cls_id, f"ID {cls_id}")
            color = get_color(cls_id)

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append((species, conf))

            # Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label-Hintergrund
            label = f"{species} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    return detections


def draw_hud(frame, fps, conf_threshold, detections):
    """Zeichnet das Head-Up-Display (FPS, Conf, Erkennungen)."""
    h, w = frame.shape[:2]

    # Hintergrund oben
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2, cv2.LINE_AA)

    cv2.putText(frame, f"Conf: {conf_threshold:.0%}  [C] wechseln", (180, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.putText(frame, "[S] Screenshot  [Q] Quit", (w - 280, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

    # Erkennungen unten
    if detections:
        y_off = h - 15
        for species, conf in reversed(detections[-5:]):
            text = f">> {species} ({conf:.0%})"
            cv2.putText(frame, text, (10, y_off),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 1, cv2.LINE_AA)
            y_off -= 22


def main():
    # Modell laden
    model_path = download_model()
    model = YOLO(model_path)
    print(f"[✓] Modell geladen – {len(SPECIES)} Klassen")

    # Kamera starten
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[✗] Kamera konnte nicht geöffnet werden!")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("[✓] Kamera gestartet – Drücke Q zum Beenden\n")

    conf_idx = CONF_LEVELS.index(INITIAL_CONF)
    conf_threshold = INITIAL_CONF
    prev_time = time.time()
    screenshot_dir = Path("screenshots")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[!] Kein Frame empfangen")
                break

            # Inference
            results = model.predict(frame, imgsz=IMG_SIZE, verbose=False)

            # FPS berechnen
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            # Zeichnen
            detections = draw_detections(frame, results, conf_threshold)
            draw_hud(frame, fps, conf_threshold, detections)

            cv2.imshow("TrapperAI – Wildlife Detection", frame)

            # Tastatur
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q oder ESC
                break
            elif key in (ord("s"), ord("S")):
                screenshot_dir.mkdir(exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = screenshot_dir / f"detection_{ts}.jpg"
                cv2.imwrite(str(path), frame)
                print(f"[📸] Screenshot: {path}")
            elif key in (ord("c"), ord("C")):
                conf_idx = (conf_idx + 1) % len(CONF_LEVELS)
                conf_threshold = CONF_LEVELS[conf_idx]
                print(f"[⚙] Confidence: {conf_threshold:.0%}")

    except KeyboardInterrupt:
        print("\n[*] Abgebrochen")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[✓] Kamera freigegeben")


if __name__ == "__main__":
    main()
