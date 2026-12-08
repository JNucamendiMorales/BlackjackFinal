
import argparse
import csv
import json
import zipfile

from pathlib import Path
from hashlib import sha256
from datetime import datetime
from time import monotonic

import cv2
import numpy as np

from src.vision.vision_adapter import VisionAdapter
from src.vision.vision_config import load_vision_config


# ==========================================================
# CONFIGURACION
# ==========================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--cycles",
    type=int,
    default=1,
    choices=range(1, 6)
)

args = parser.parse_args()

ROOT = Path.cwd()

CONFIDENCE = 0.85
MARGIN = 0.15
REQUIRED_SECONDS = 3.0
MAX_GAP = 0.25
TRIAL_SECONDS = 6.0

MODEL = (
    ROOT / "models/v7_1_definitive_01/inference_model.pth"
)

BACKUP = (
    Path.home()
    / ".blackjack_backups/CNN-08.1"
    / "20261208_142452_610923"
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


protected = {}

with (BACKUP / "sha256_inventory.txt").open() as f:

    for line in f:

        expected, relative = line.rstrip().split("  ", 1)

        path = ROOT / relative

        assert digest(path) == expected, path

        protected[path] = expected


assert len(protected) == 1745

assert digest(MODEL) == (
    "fba20e543c012d270f1a4e6de83dd2c76"
    "c3b878a99d08c8f948c7761626026c5"
)

protected[MODEL] = digest(MODEL)

for name in (
    "manifest_v7_1.csv",
    "split_v7_1.csv"
):

    path = ROOT / "dataset/training_v7_hd" / name

    original = BACKUP / "dataset" / name

    assert digest(path) == digest(original)

    protected[path] = digest(path)


# ==========================================================
# CONFIGURACIONES FISICAS
# ==========================================================

PAIRS = [
    ("3_D", "8_D"),
    ("K_D", "6_D"),
    ("10_C", "8_C"),
    ("Q_C", "5_C"),
    ("8_P", "Q_T"),
]

layouts = []

for a, b in PAIRS:

    layouts.append(
        ("2_D", "7_T", a, b)
    )

    layouts.append(
        ("2_D", "7_T", b, a)
    )

plan = [
    (cycle, labels)
    for cycle in range(1, args.cycles + 1)
    for labels in layouts
]

directory = (
    Path.home()
    / "BlackjackAutomaticCaptures"
    / (
        "CNN-08.2_BASELINE_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
)

directory.mkdir(parents=True, exist_ok=False)

config = load_vision_config("school_alt")

adapter = VisionAdapter(
    config,
    cpu_threads=4
)

zone = config.zone("PLAYER_1")

assert zone.bounds == (951, 8, 1268, 427)

recognizer = adapter.recognizer

assert recognizer.num_classes == 52

assert recognizer.model_sha256 == digest(MODEL)

with (directory / "experiment.json").open("x") as f:

    json.dump({
        "model_sha256": digest(MODEL),
        "profile": config.profile,
        "zone": "PLAYER_1",
        "bounds": zone.bounds,
        "height_cm": 50,
        "lighting": "window_open_and_artificial",
        "purpose": "held_out_baseline",
        "cycles": args.cycles,
        "layouts": layouts,
        "confidence_threshold": CONFIDENCE,
        "margin_threshold": MARGIN,
        "trial_seconds": TRIAL_SECONDS
    }, f, indent=2)


# ==========================================================
# FUNCIONES AUXILIARES
# ==========================================================

def text(image, value, x, y, color=(235,235,235), scale=0.5):

    cv2.putText(
        image,
        str(value),
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA
    )


def encode(image):

    success, encoded = cv2.imencode(".png", image)

    if not success:
        raise RuntimeError("Error al codificar imagen.")

    return encoded.tobytes()


def analyze(frame):

    roi = frame[
        zone.y1:zone.y2,
        zone.x1:zone.x2
    ].copy()

    result = adapter.player_detector.extraer_indices(roi)

    indices = list(result["indices"])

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

    predictions = (
        recognizer.predict_batch(
            [i["imagen"] for i in indices],
            top_k=3
        )
        if valid else []
    )

    preview = adapter.player_detector.dibujar_resultados(
        roi.copy(),
        result
    )

    return roi, preview, indices, predictions, valid


def panel_for(indices, predictions, labels, valid):

    panel = np.full((290, 760, 3), 25, dtype=np.uint8)

    for i in range(4):

        x = 10 + 190 * i

        text(
            panel,
            f"POS {i+1}: {labels[i]}",
            x,
            22
        )

        if not valid:
            continue

        image = indices[i]["imagen"]

        h, w = image.shape[:2]

        scale = min(150 / w, 185 / h)

        enlarged = cv2.resize(
            image,
            (
                max(1, round(w * scale)),
                max(1, round(h * scale))
            ),
            interpolation=cv2.INTER_NEAREST
        )

        eh, ew = enlarged.shape[:2]

        panel[35:35+eh, x:x+ew] = enlarged

        prediction = predictions[i]

        correct = prediction["label"] == labels[i]

        qualified = (
            correct
            and prediction["confidence"] >= CONFIDENCE
            and prediction["margin"] >= MARGIN
        )

        color = (
            (80,220,80) if qualified
            else (0,220,255) if correct
            else (60,60,255)
        )

        text(
            panel,
            prediction["label"],
            x,
            240,
            color,
            0.65
        )

        text(
            panel,
            f"Conf: {prediction['confidence']:.2%}",
            x,
            260,
            color
        )

        text(
            panel,
            f"Margen: {prediction['margin']:.2%}",
            x,
            280,
            color
        )

    return panel


def new_stats():

    return {
        "frames": 0,
        "detected": 0,
        "correct": 0,
        "qualified": 0,
        "confidence_sum": 0.0,
        "confidence_min": None,
        "correct_confidence_count": 0,
        "started": None,
        "last": None,
        "max_continuous": 0.0,
        "passed_3s": False,
    }


# ==========================================================
# CAMARA
# ==========================================================

camera = cv2.VideoCapture(
    config.camera.index,
    cv2.CAP_V4L2
)

camera.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
camera.set(cv2.CAP_PROP_FPS, 30)

if not camera.isOpened():

    camera.release()

    raise RuntimeError("No se pudo abrir la camara.")


print("=" * 65)
print("CNN-08.2 - MEDICION DE REFERENCIA")
print("=" * 65)
print("CNN original protegida.")
print("Perfil:", config.profile)
print("ROI:", zone.bounds)
print("Configuraciones:", len(plan))
print("S: iniciar medicion de 6 segundos.")
print("Q: salir.")
print("Tras medir: Y aceptar recortes, N marcar revision.")
print("Directorio:", directory)


FIELDS = [
    "trial",
    "cycle",
    "frame",
    "time",
    "position",
    "expected",
    "detected_count",
    "prediction",
    "confidence",
    "margin",
    "correct",
    "qualified",
    "continuous_seconds",
    "crop_file"
]

summary = []

completed = 0

try:

    for trial, (cycle, labels) in enumerate(plan, 1):

        print()
        print("=" * 65)
        print(f"PRUEBA {trial}/{len(plan)} | CICLO {cycle}")
        print("Coloca:", " -> ".join(labels))
        print("Retira las manos y pulsa S.")

        # Esperar la colocacion fisica del operador.

        while True:

            ok, frame = camera.read()

            if not ok:
                raise RuntimeError("Error de camara.")

            assert frame.shape == (720,1280,3)

            roi, preview, indices, predictions, valid = analyze(frame)

            panel = panel_for(
                indices,
                predictions,
                labels,
                valid
            )

            text(
                preview,
                f"Prueba {trial}/{len(plan)} | S: iniciar",
                5,
                18
            )

            cv2.imshow("CNN-08.2 - PLAYER_1", preview)
            cv2.imshow("CNN-08.2 - INDICES", panel)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"),27):
                raise KeyboardInterrupt

            if key == ord("s"):
                break

        # Medicion: todos los fotogramas cuentan.
        # No se descartan predicciones por baja confianza.

        folder = directory / f"trial_{trial:03d}"

        folder.mkdir(exist_ok=False)

        stats = {3: new_stats(), 4: new_stats()}

        frame_id = 0

        sample_taken = False

        sample = None

        crops = {}

        start = monotonic()

        with (
            (folder / "frames.csv").open(
                "x", newline="", encoding="utf-8"
            ) as output,
            zipfile.ZipFile(
                folder / "crops.zip",
                "x"
            ) as archive
        ):

            writer = csv.DictWriter(
                output,
                fieldnames=FIELDS
            )

            writer.writeheader()

            while True:

                ok, frame = camera.read()

                if not ok:
                    raise RuntimeError("Error de camara.")

                now = monotonic()

                elapsed = now - start

                assert frame.shape == (720,1280,3)

                frame_id += 1

                roi, preview, indices, predictions, valid = analyze(frame)

                for position in (3,4):

                    s = stats[position]

                    s["frames"] += 1

                    expected = labels[position-1]

                    prediction = (
                        predictions[position-1]
                        if valid else None
                    )

                    correct = bool(
                        prediction
                        and prediction["label"] == expected
                    )

                    qualified = bool(
                        correct
                        and prediction["confidence"] >= CONFIDENCE
                        and prediction["margin"] >= MARGIN
                    )

                    crop_file = ""

                    if valid:

                        s["detected"] += 1

                        crop_file = (
                            f"{frame_id:05d}_{position}.png"
                        )

                        archive.writestr(
                            crop_file,
                            encode(
                                indices[position-1]["imagen"]
                            )
                        )

                    if correct:

                        confidence = prediction["confidence"]

                        s["correct"] += 1

                        s["confidence_sum"] += confidence

                        s["correct_confidence_count"] += 1

                        previous = s["confidence_min"]

                        s["confidence_min"] = (
                            confidence
                            if previous is None
                            else min(previous, confidence)
                        )

                    if qualified:

                        s["qualified"] += 1

                        if (
                            s["started"] is None
                            or s["last"] is None
                            or now-s["last"] > MAX_GAP
                        ):

                            s["started"] = now

                        s["last"] = now

                        continuous = now-s["started"]

                    else:

                        s["started"] = None

                        s["last"] = None

                        continuous = 0.0

                    s["max_continuous"] = max(
                        s["max_continuous"],
                        continuous
                    )

                    if continuous >= REQUIRED_SECONDS:

                        s["passed_3s"] = True

                    writer.writerow({
                        "trial": trial,
                        "cycle": cycle,
                        "frame": frame_id,
                        "time": elapsed,
                        "position": position,
                        "expected": expected,
                        "detected_count": len(indices),
                        "prediction": (
                            prediction["label"] if prediction else ""
                        ),
                        "confidence": (
                            prediction["confidence"] if prediction else ""
                        ),
                        "margin": (
                            prediction["margin"] if prediction else ""
                        ),
                        "correct": int(correct),
                        "qualified": int(qualified),
                        "continuous_seconds": continuous,
                        "crop_file": crop_file
                    })

                # Muestra fija alrededor de los 2 segundos.
                # Nunca elegida por confianza de la CNN.

                if elapsed >= 2.0 and not sample_taken:

                    sample_taken = True

                    sample = panel_for(
                        indices,
                        predictions,
                        labels,
                        valid
                    )

                    (folder / "roi_sample.png").write_bytes(
                        encode(roi)
                    )

                    if valid:

                        crops = {
                            position: encode(
                                indices[position-1]["imagen"]
                            )
                            for position in (3,4)
                        }

                panel = panel_for(
                    indices,
                    predictions,
                    labels,
                    valid
                )

                text(
                    preview,
                    f"MEDICION {elapsed:.1f}/{TRIAL_SECONDS:.0f}s",
                    5,
                    18,
                    (0,255,255)
                )

                cv2.imshow("CNN-08.2 - PLAYER_1",preview)
                cv2.imshow("CNN-08.2 - INDICES",panel)

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"),27):
                    raise KeyboardInterrupt

                if elapsed >= TRIAL_SECONDS:
                    break

        # Revision visual independiente de las predicciones.

        review = False

        if sample is not None and crops:

            cv2.imshow("CNN-08.2 - INDICES", sample)

            print()
            print("REVISION DE LA MUESTRA FIJA")
            print("Comprueba que cada recorte corresponde")
            print("a la carta fisica esperada.")
            print("Ignora el porcentaje de confianza.")
            print("Y: recortes correctos | N: incorrectos")

            while True:

                key = cv2.waitKey(50) & 0xFF

                if key == ord("y"):

                    review = True

                    break

                if key == ord("n"):
                    break

                if key in (ord("q"),27):
                    raise KeyboardInterrupt

        if review:

            for position, encoded in crops.items():

                label = labels[position-1]

                path = folder / f"POS{position}_{label}.png"

                with path.open("xb") as f:

                    f.write(encoded)

        for position in (3,4):

            s = stats[position]

            total = max(s["frames"],1)

            result = {
                "trial": trial,
                "cycle": cycle,
                "position": position,
                "label": labels[position-1],
                "frames": s["frames"],
                "valid_four_indices": s["detected"],
                "detection_rate": s["detected"]/total,
                "correct_rate": s["correct"]/total,
                "qualified_rate": s["qualified"]/total,
                "mean_correct_confidence": (
                    s["confidence_sum"]
                    / s["correct_confidence_count"]
                    if s["correct_confidence_count"] else None
                ),
                "min_correct_confidence": s["confidence_min"],
                "max_continuous_seconds": s["max_continuous"],
                "passed_raw_3s": s["passed_3s"],
                "sample_reviewed": review
            }

            summary.append(result)

            print()
            print(
                f"POS {position} | {result['label']}"
            )

            print(
                "Deteccion:",
                f"{result['detection_rate']:.2%}"
            )

            print(
                "Identidad correcta:",
                f"{result['correct_rate']:.2%}"
            )

            print(
                "Confianza y margen validos:",
                f"{result['qualified_rate']:.2%}"
            )

            print(
                "Confianza media correcta:",
                result["mean_correct_confidence"]
            )

            print(
                "Confianza minima correcta:",
                result["min_correct_confidence"]
            )

            print(
                "Continuidad:",
                f"{result['max_continuous_seconds']:.2f}s"
            )

            print(
                "Supera 3 segundos:",
                result["passed_raw_3s"]
            )

            print(
                "Muestra revisada:",
                review
            )

        completed += 1

        with (directory / "summary.json").open(
            "w", encoding="utf-8"
        ) as f:

            json.dump(summary,f,indent=2)

        print("[OK] Prueba completada.")

except KeyboardInterrupt:

    print("[INFO] Sesion detenida por operador.")

finally:

    camera.release()

    cv2.destroyAllWindows()


# ==========================================================
# VERIFICACION FINAL
# ==========================================================

for path, expected in protected.items():

    assert digest(path) == expected, path

assert len(list((ROOT / "src").rglob("*.py"))) == 185

print()
print("=" * 65)
print("RESULTADOS CNN-08.2")
print("=" * 65)
print("Pruebas completadas:", completed)
print("Pruebas previstas:", len(plan))
print("Evaluaciones de posiciones:", len(summary))
print(
    "Continuidad de 3s superada:",
    sum(r["passed_raw_3s"] for r in summary)
)
print(
    "Muestras revisadas:",
    sum(r["sample_reviewed"] for r in summary)
)
print("Archivos fuente modificados: 0")
print("CNN original: INTACTA")
print("Dataset original: INTACTO")
print("Entrenamientos realizados: 0")
print("Directorio:", directory)
print("[FIN] CNN-08.2")

