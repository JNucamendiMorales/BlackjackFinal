
import argparse
import csv
import json
import cv2
import numpy as np

from pathlib import Path
from datetime import datetime
from hashlib import sha256
from time import monotonic
from collections import Counter

from src.vision.vision_adapter import VisionAdapter
from src.vision.vision_config import load_vision_config

parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    required=True,
    choices=["train", "val"]
)

args = parser.parse_args()

ROOT = Path.cwd()

BACKUP = (
    Path.home()
    / ".blackjack_backups/CNN-08.1"
    / "20261208_142452_610923"
)

DATASET = ROOT / "dataset/training_v8_targeted"

MODEL = ROOT / (
    "models/v7_1_definitive_01/inference_model.pth"
)

MODEL_HASH = (
    "fba20e543c012d270f1a4e6de83dd2c76"
    "c3b878a99d08c8f948c7761626026c5"
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_original():

    count = 0

    with (BACKUP / "sha256_inventory.txt").open() as f:

        for line in f:

            expected, relative = line.rstrip().split("  ", 1)

            assert digest(ROOT / relative) == expected, relative

            count += 1

    assert count == 1745

    assert digest(MODEL) == MODEL_HASH

    assert len(list((ROOT / "src").rglob("*.py"))) == 185

    for name in ("manifest_v7_1.csv", "split_v7_1.csv"):

        assert digest(
            ROOT / "dataset/training_v7_hd" / name
        ) == digest(
            BACKUP / "dataset" / name
        )

    print("[OK] Modelo y dataset originales protegidos.")


verify_original()

config = load_vision_config("school_alt")

adapter = VisionAdapter(config, cpu_threads=4)

zone = config.zone("PLAYER_1")

assert zone.bounds == (951, 8, 1268, 427)

recognizer = adapter.recognizer

assert recognizer.model_sha256 == MODEL_HASH

PAIRS = [
    ("3_D", "8_D"),
    ("K_D", "6_D"),
    ("10_C", "8_C"),
    ("Q_C", "5_C"),
    ("8_P", "Q_T"),
]

layouts = []

for a, b in PAIRS:

    layouts.append(("2_D", "7_T", a, b))

    layouts.append(("2_D", "7_T", b, a))


cycles = 5 if args.split == "train" else 2

samples_per_layout = 3 if args.split == "train" else 1

plan = [
    (cycle, labels)
    for cycle in range(1, cycles + 1)
    for labels in layouts
]

session_id = (
    args.split + "_"
    + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

directory = DATASET / args.split / session_id

directory.mkdir(parents=True, exist_ok=False)

images_dir = directory / "images"

images_dir.mkdir()

manifest = directory / "manifest.csv"

with (directory / "session.json").open("x") as f:

    json.dump({
        "session_id": session_id,
        "split": args.split,
        "profile": "school_alt",
        "zone": "PLAYER_1",
        "height_cm": 50,
        "lighting": "window_open_and_artificial",
        "model_sha256": MODEL_HASH,
        "cycles": cycles,
        "samples_per_layout": samples_per_layout
    }, f, indent=2)


def text(image, value, x, y,
         color=(235,235,235), scale=0.5):

    cv2.putText(
        image,
        str(value),
        (x,y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA
    )


def analyze(frame):

    assert frame.shape == (720,1280,3)

    roi = frame[
        zone.y1:zone.y2,
        zone.x1:zone.x2
    ].copy()

    result = adapter.player_detector.extraer_indices(roi)

    indices = list(result["indices"])

    preview = adapter.player_detector.dibujar_resultados(
        roi.copy(), result
    )

    valid = (
        len(indices) == 4
        and [i["numero"] for i in indices] == [1,2,3,4]
        and all(
            isinstance(i["imagen"], np.ndarray)
            and i["imagen"].ndim == 3
            and i["imagen"].shape[2] == 3
            and i["imagen"].size > 0
            and i["imagen"].dtype == np.uint8
            for i in indices
        )
    )

    if valid:

        for item in indices:

            try:

                zone.local_to_global(
                    tuple(float(x) for x in item["esquina"])
                )

            except ValueError:

                valid = False

                break

    if not valid:

        return preview, [], []

    crops = [i["imagen"].copy() for i in indices]

    predictions = recognizer.predict_batch(
        crops,
        top_k=3
    )

    return preview, crops, predictions


def draw_crop(panel, image, x, y):

    h, w = image.shape[:2]

    scale = min(155/w, 150/h)

    resized = cv2.resize(
        image,
        (
            max(1, round(w*scale)),
            max(1, round(h*scale))
        ),
        interpolation=cv2.INTER_NEAREST
    )

    rh, rw = resized.shape[:2]

    panel[y:y+rh, x:x+rw] = resized


def show_live(preview, crops, predictions, labels, message):

    panel = np.full((250,760,3), 25, dtype=np.uint8)

    for i in range(4):

        x = 10 + i*190

        text(panel, f"POS {i+1}: {labels[i]}", x, 20)

        if len(crops) != 4:

            continue

        draw_crop(panel, crops[i], x, 32)

        p = predictions[i]

        correct = p["label"] == labels[i]

        qualified = (
            correct
            and p["confidence"] >= .85
            and p["margin"] >= .15
        )

        color = (
            (80,220,80) if qualified
            else (0,220,255) if correct
            else (60,60,255)
        )

        text(panel, p["label"], x, 205, color)

        text(
            panel,
            f"Conf: {p['confidence']:.2%}",
            x, 225, color
        )

    text(preview, message, 5, 18, (0,255,255))

    cv2.imshow("CNN-08.3 - PLAYER_1", preview)

    cv2.imshow("CNN-08.3 - INDICES", panel)


def review_samples(samples, labels):

    panel = np.full(
        (220*len(samples),760,3),
        25,
        dtype=np.uint8
    )

    for row, sample in enumerate(samples):

        crops, predictions = sample

        y = row*220

        for i in range(4):

            x = 10+i*190

            text(
                panel,
                f"M{row+1} P{i+1}: {labels[i]}",
                x, y+18
            )

            draw_crop(panel, crops[i], x, y+28)

            p = predictions[i]

            text(
                panel,
                f"{p['label']} {p['confidence']:.1%}",
                x, y+202
            )

    cv2.imshow("CNN-08.3 - REVISION", panel)

    print("Y: aceptar todos los recortes.")
    print("N: repetir captura.")
    print("Q: salir.")

    while True:

        key = cv2.waitKey(50) & 0xFF

        if key == ord("y"):

            cv2.destroyWindow("CNN-08.3 - REVISION")

            return True

        if key == ord("n"):

            cv2.destroyWindow("CNN-08.3 - REVISION")

            return False

        if key in (ord("q"),27):

            raise KeyboardInterrupt


camera = cv2.VideoCapture(
    config.camera.index,
    cv2.CAP_V4L2
)

camera.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

camera.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
camera.set(cv2.CAP_PROP_FPS,30)

if not camera.isOpened():

    camera.release()

    raise RuntimeError("No se pudo abrir la camara.")


counts = Counter()

completed = 0

FIELDS = [
    "session_id",
    "capture_id",
    "split",
    "cycle",
    "layout",
    "sample",
    "zone",
    "position",
    "hand_size",
    "label",
    "prediction",
    "confidence",
    "margin",
    "image_path",
    "sha256"
]

print("="*65)
print("CNN-08.3 - CAPTURA DE APRENDIZAJE")
print("="*65)
print("Conjunto:", args.split)
print("Configuraciones:", len(plan))
print("Muestras por configuracion:", samples_per_layout)
print("Imagenes previstas:", len(plan)*samples_per_layout*2)
print("S: capturar | Y: aceptar | N: repetir | Q: salir")


try:

    with manifest.open(
        "x", newline="", encoding="utf-8"
    ) as output:

        writer = csv.DictWriter(output, fieldnames=FIELDS)

        writer.writeheader()

        for trial, (cycle,labels) in enumerate(plan,1):

            print()
            print("="*65)
            print(f"CICLO {cycle}/{cycles}")
            print(f"CONFIGURACION {trial}/{len(plan)}")
            print("Coloca:", " -> ".join(labels))
            print("Retira las manos y pulsa S.")

            while True:

                ok, frame = camera.read()

                if not ok:

                    raise RuntimeError("Error de camara.")

                preview, crops, predictions = analyze(frame)

                show_live(
                    preview,
                    crops,
                    predictions,
                    labels,
                    f"{trial}/{len(plan)} | S: captura"
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"),27):

                    raise KeyboardInterrupt

                if key != ord("s"):

                    continue

                if len(crops) != 4:

                    print("[AVISO] Se requieren cuatro indices.")

                    continue

                samples = []

                next_capture = monotonic()

                deadline = next_capture+6.0

                while len(samples) < samples_per_layout:

                    ok, frame = camera.read()

                    if not ok:

                        raise RuntimeError("Error de camara.")

                    preview, crops, predictions = analyze(frame)

                    now = monotonic()

                    show_live(
                        preview,
                        crops,
                        predictions,
                        labels,
                        f"Captura {len(samples)}/{samples_per_layout}"
                    )

                    if cv2.waitKey(1) & 0xFF in (ord("q"),27):

                        raise KeyboardInterrupt

                    if now > deadline:

                        break

                    if now >= next_capture and len(crops) == 4:

                        samples.append((crops,predictions))

                        next_capture = now+0.65

                if len(samples) != samples_per_layout:

                    print("[AVISO] Captura incompleta. Repite.")

                    continue

                if not review_samples(samples, labels):

                    print("[INFO] Muestras descartadas.")

                    continue

                capture_id = (
                    f"{session_id}_{trial:04d}"
                )

                for sample_id,(crops,predictions) in enumerate(
                    samples,1
                ):

                    for position in (3,4):

                        label = labels[position-1]

                        prediction = predictions[position-1]

                        image = crops[position-1]

                        path = images_dir / (
                            f"{capture_id}_"
                            f"S{sample_id}_"
                            f"P{position}_{label}.png"
                        )

                        assert not path.exists()

                        if not cv2.imwrite(str(path),image):

                            raise RuntimeError(
                                f"No se pudo guardar {path}"
                            )

                        writer.writerow({
                            "session_id": session_id,
                            "capture_id": capture_id,
                            "split": args.split,
                            "cycle": cycle,
                            "layout": ",".join(labels),
                            "sample": sample_id,
                            "zone": "PLAYER_1",
                            "position": position,
                            "hand_size": 4,
                            "label": label,
                            "prediction": prediction["label"],
                            "confidence": prediction["confidence"],
                            "margin": prediction["margin"],
                            "image_path": path.relative_to(
                                ROOT
                            ).as_posix(),
                            "sha256": digest(path)
                        })

                        counts[(label,position)] += 1

                output.flush()

                completed += 1

                print(
                    "[OK] Imagenes acumuladas:",
                    sum(counts.values())
                )

                break

except KeyboardInterrupt:

    print("[INFO] Captura detenida.")

finally:

    camera.release()

    cv2.destroyAllWindows()


verify_original()

print()
print("="*65)
print("RESULTADOS CNN-08.3")
print("="*65)

for (label,position),count in sorted(counts.items()):

    print(label, f"POS{position}", count)

print("Conjunto:", args.split)
print("Configuraciones completadas:", completed)
print("Configuraciones previstas:", len(plan))
print("Imagenes guardadas:", sum(counts.values()))
print("Clases objetivo:", len({k[0] for k in counts}))
print("Manifest:", manifest)
print("CNN original: INTACTA")
print("Dataset original: INTACTO")
print("Archivos fuente modificados: 0")
print("Entrenamientos realizados: 0")

if completed == len(plan):

    print("[PASS] CAPTURA COMPLETADA.")

else:

    print("[AVISO] CAPTURA PARCIAL.")

