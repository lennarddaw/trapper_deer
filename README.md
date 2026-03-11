# TrapperAI Webcam – Echtzeit-Wildtiererkennung

![TrapperAI in Aktion](screenshots/detection_20260311_103533.jpg)

Erkennt **18 europäische Säugetiere** live per Laptop-Kamera mithilfe des
[OSCF/TrapperAI-v02.2024](https://huggingface.co/OSCF/TrapperAI-v02.2024)-Modells (YOLOv8-m).

> Gebaut fuer Thilo.

## Erkannte Arten

Badger, Brown Bear, Brown Hare, Cat, Chamois, Dog, Edible Dormouse,
European Bison, Eurasian Lynx, European Otter, European Pine Marten,
Human, Moose, Red Deer, Red Fox, **Roe Deer**, Wild Boar, Wolf

## Installation

```bash
pip install ultralytics opencv-python huggingface_hub
```

Das Modell (~50 MB) wird beim ersten Start automatisch von HuggingFace heruntergeladen.

## Verwendung

```bash
python trapper_ai_webcam.py
```

| Taste | Funktion |
|-------|----------|
| `Q` / `ESC` | Beenden |
| `S` | Screenshot speichern (`screenshots/`) |
| `C` | Confidence-Schwelle wechseln (30 % / 50 % / 70 %) |

## Anforderungen

- Python 3.8+
- Webcam
- NVIDIA-GPU empfohlen (CPU funktioniert, aber langsamer)
