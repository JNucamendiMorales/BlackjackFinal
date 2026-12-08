
import csv
import json
import zipfile
import cv2
import numpy as np
import torch

from pathlib import Path
from hashlib import sha256
from collections import defaultdict
from statistics import mean

from src.vision.vision_adapter import load_visual_components

ROOT = Path.cwd()

_, _, Recognizer = load_visual_components()

BACKUP = (
    Path.home()
    / ".blackjack_backups/CNN-08.1"
    / "20261208_142452_610923"
)

EXPERIMENT = (
    ROOT / "models/v8_targeted_20261208_153542"
)

BASELINE = (
    Path.home()
    / "BlackjackAutomaticCaptures"
    / "CNN-08.2_BASELINE_20261208_143534_532349"
)

ORIGINAL = (
    ROOT / "models/v7_1_definitive_01/inference_model.pth"
)

CANDIDATE = EXPERIMENT / "inference_model.pth"

ORIGINAL_HASH = (
    "fba20e543c012d270f1a4e6de83dd2c76"
    "c3b878a99d08c8f948c7761626026c5"
)

CANDIDATE_HASH = (
    "803f4aaee51faaed6e53e3030a8cb45f06"
    "c673560c5d832a76810845b2344dfe"
)

CONFIDENCE = .85
MARGIN = .15
REQUIRED_SECONDS = 3.0
MAX_GAP = .25


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_csv(path):

    with path.open(newline="", encoding="utf-8") as f:

        return list(csv.DictReader(f))


def verify_original():

    count = 0

    with (BACKUP / "sha256_inventory.txt").open() as f:

        for line in f:

            expected, relative = line.rstrip().split("  ", 1)

            assert digest(ROOT / relative) == expected, relative

            count += 1

    assert count == 1745

    assert digest(ORIGINAL) == ORIGINAL_HASH

    assert digest(CANDIDATE) == CANDIDATE_HASH

    assert len(list((ROOT / "src").rglob("*.py"))) == 185

    for name in ("manifest_v7_1.csv", "split_v7_1.csv"):

        assert digest(
            ROOT / "dataset/training_v7_hd" / name
        ) == digest(
            BACKUP / "dataset" / name
        )

    print("[OK] Integridad verificada.")


print("="*70)
print("CNN-08.6 - COMPARATIVA INDEPENDIENTE V7.1 VS V8")
print("="*70)

verify_original()

# ==========================================================
# CARGAR AMBOS MODELOS DE FORMA INDEPENDIENTE
# ==========================================================

original = Recognizer(cpu_threads=4)

experimental = Recognizer(cpu_threads=4)

checkpoint = torch.load(
    CANDIDATE,
    map_location="cpu",
    weights_only=True
)

assert checkpoint["architecture"] == "CardCNNv7"

assert checkpoint["parent_model_sha256"] == ORIGINAL_HASH

assert checkpoint["source_epoch"] == 29

assert checkpoint["classes"] == original.classes

assert checkpoint["num_classes"] == 52

assert checkpoint["parameters"] == 235588

assert checkpoint["pretrained"] is False

assert checkpoint["class_to_idx"] == {
    label:i for i,label in enumerate(original.classes)
}

experimental.model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

experimental.model.eval()

assert experimental.model is not original.model

models = {
    "V7.1": original,
    "V8": experimental
}

print("[OK] CNN V7.1 cargada.")
print("[OK] CNN V8 cargada independientemente.")
print("[OK] Misma arquitectura y preprocesamiento.")

# ==========================================================
# CONJUNTOS DE PRUEBA
# ==========================================================

records = read_csv(
    EXPERIMENT / "dataset_manifest.csv"
)

test_old = [
    row for row in records
    if row["split"] == "test"
    and row["origin"] == "original"
]

test_new = [
    row for row in records
    if row["split"] == "test"
    and row["origin"] == "targeted"
]

assert len(test_old) == 291
assert len(test_new) == 20

assert len({
    row["label"] for row in test_old
}) == 52

for row in test_old + test_new:

    path = Path(row["path"])

    assert digest(path) == row["sha256"]


destination = EXPERIMENT / "independent_evaluation"

destination.mkdir(exist_ok=False)

# ==========================================================
# FUNCIONES DE EVALUACION
# ==========================================================

def qualified(prediction, expected):

    return (
        prediction["label"] == expected
        and prediction["confidence"] >= CONFIDENCE
        and prediction["margin"] >= MARGIN
    )


def summarize(rows):

    correct = [
        row for row in rows if row["correct"]
    ]

    return {
        "samples": len(rows),
        "correct": len(correct),
        "accuracy": len(correct)/len(rows),
        "qualified": sum(
            row["qualified"] for row in rows
        )/len(rows),
        "mean_correct_confidence": (
            mean(row["confidence"] for row in correct)
            if correct else None
        ),
        "min_correct_confidence": (
            min(row["confidence"] for row in correct)
            if correct else None
        ),
        "wrong_high_confidence": sum(
            not row["correct"]
            and row["confidence"] >= CONFIDENCE
            and row["margin"] >= MARGIN
            for row in rows
        )
    }


def print_metrics(name, result):

    print(
        name,
        f"| Exactitud={result['accuracy']:.2%}",
        f"| Aptas={result['qualified']:.2%}",
        f"| Errores confiados={result['wrong_high_confidence']}"
    )


def save_csv(path, rows):

    if not rows:
        return

    with path.open("x", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


# ==========================================================
# PRUEBAS ESTATICAS
# ==========================================================

static_summary = {}
static_predictions = []

for group, samples in (
    ("TEST_ORIGINAL",test_old),
    ("TEST_PROBLEMATICO",test_new)
):

    print()
    print("="*70)
    print(group)
    print("="*70)

    images = [
        cv2.imread(row["path"])
        for row in samples
    ]

    assert all(image is not None for image in images)

    static_summary[group] = {}

    for name,recognizer in models.items():

        predictions = []

        for start in range(0,len(images),16):

            predictions.extend(
                recognizer.predict_batch(
                    images[start:start+16],
                    top_k=3
                )
            )

        assert len(predictions) == len(samples)

        rows = []

        for sample,prediction in zip(samples,predictions):

            expected = sample["label"]

            row = {
                "group":group,
                "model":name,
                "expected":expected,
                "prediction":prediction["label"],
                "confidence":prediction["confidence"],
                "margin":prediction["margin"],
                "correct":int(
                    prediction["label"] == expected
                ),
                "qualified":int(
                    qualified(prediction,expected)
                ),
                "path":sample["path"]
            }

            rows.append(row)

            static_predictions.append(row)

        result = summarize(rows)

        static_summary[group][name] = result

        print_metrics(name,result)

        for row in rows:

            if not row["correct"]:

                print(
                    "[ERROR DE IDENTIDAD]",
                    row["expected"],
                    "->",
                    row["prediction"],
                    f"{row['confidence']:.2%}"
                )

save_csv(
    destination / "static_predictions.csv",
    static_predictions
)

# ==========================================================
# REGRESION INDIVIDUAL DE 52 CLASES
# ==========================================================

print()
print("="*70)
print("REGRESION DE 52 IDENTIDADES")
print("="*70)

class_rows = []

for label in original.classes:

    result = {"label":label}

    for name in models:

        rows = [
            row for row in static_predictions
            if row["group"] == "TEST_ORIGINAL"
            and row["model"] == name
            and row["expected"] == label
        ]

        assert rows

        metrics = summarize(rows)

        result[f"{name}_samples"] = len(rows)

        result[f"{name}_accuracy"] = metrics["accuracy"]

        result[f"{name}_qualified"] = metrics["qualified"]

    result["regression"] = int(
        result["V8_accuracy"] < result["V7.1_accuracy"]
        or result["V8_qualified"] < result["V7.1_qualified"]
    )

    class_rows.append(result)

    print(
        label,
        f"| V7.1={result['V7.1_accuracy']:.2%}",
        f"| V8={result['V8_accuracy']:.2%}",
        "| REGRESION" if result["regression"] else "| OK"
    )

save_csv(
    destination / "class_regression.csv",
    class_rows
)

# ==========================================================
# COMPARATIVA TEMPORAL
# ==========================================================

print()
print("="*70)
print("COMPARATIVA DE SECUENCIAS TEMPORALES")
print("="*70)

temporal_summary = []

temporal_frames = []

for folder in sorted(BASELINE.glob("trial_*")):

    rows = read_csv(folder / "frames.csv")

    decoded = []

    valid_rows = []

    with zipfile.ZipFile(folder / "crops.zip") as archive:

        for index,row in enumerate(rows):

            if not row["crop_file"]:
                continue

            content = archive.read(row["crop_file"])

            image = cv2.imdecode(
                np.frombuffer(content,dtype=np.uint8),
                cv2.IMREAD_COLOR
            )

            assert image is not None

            decoded.append(image)

            valid_rows.append(index)

    for name,recognizer in models.items():

        predictions = []

        for start in range(0,len(decoded),16):

            predictions.extend(
                recognizer.predict_batch(
                    decoded[start:start+16],
                    top_k=3
                )
            )

        assert len(predictions) == len(valid_rows)

        mapping = dict(
            zip(valid_rows,predictions)
        )

        sequences = defaultdict(list)

        for i,row in enumerate(rows):

            sequences[int(row["position"])].append(
                (row,mapping.get(i))
            )

        for position,sequence in sorted(sequences.items()):

            started = None
            last = None
            max_duration = 0.0

            frame_results = []

            for row,prediction in sequence:

                now = float(row["time"])

                expected = row["expected"]

                correct = bool(
                    prediction
                    and prediction["label"] == expected
                )

                ready = bool(
                    prediction
                    and qualified(prediction,expected)
                )

                if ready:

                    if (
                        started is None
                        or last is None
                        or now-last > MAX_GAP
                    ):

                        started = now

                    last = now

                    duration = now-started

                else:

                    started = None
                    last = None
                    duration = 0.0

                max_duration = max(
                    max_duration,duration
                )

                item = {
                    "trial":folder.name,
                    "model":name,
                    "position":position,
                    "expected":expected,
                    "frame":row["frame"],
                    "time":now,
                    "prediction":(
                        prediction["label"]
                        if prediction else ""
                    ),
                    "confidence":(
                        prediction["confidence"]
                        if prediction else 0.0
                    ),
                    "margin":(
                        prediction["margin"]
                        if prediction else 0.0
                    ),
                    "correct":int(correct),
                    "qualified":int(ready),
                    "continuous_seconds":duration
                }

                frame_results.append(item)

                temporal_frames.append(item)

            metrics = summarize(frame_results)

            result = {
                "trial":folder.name,
                "model":name,
                "position":position,
                "label":sequence[0][0]["expected"],
                **metrics,
                "max_continuous_seconds":max_duration,
                "passed_3s":max_duration >= REQUIRED_SECONDS
            }

            temporal_summary.append(result)

            print(
                folder.name,
                name,
                f"POS{position}",
                result["label"],
                f"| Exactitud={result['accuracy']:.2%}",
                f"| Aptas={result['qualified']:.2%}",
                f"| Continuidad={max_duration:.2f}s",
                "| PASS" if result["passed_3s"] else "| FAIL"
            )

save_csv(
    destination / "temporal_summary.csv",
    temporal_summary
)

save_csv(
    destination / "temporal_frames.csv",
    temporal_frames
)

# ==========================================================
# RESUMEN FINAL
# ==========================================================

totals = {}

print()
print("="*70)
print("RESULTADOS FINALES CNN-08.6")
print("="*70)

for name in models:

    selected = [
        row for row in temporal_summary
        if row["model"] == name
    ]

    assert len(selected) == 20

    passed = sum(
        row["passed_3s"] for row in selected
    )

    totals[name] = {
        "passed":passed,
        "total":len(selected),
        "position_3":sum(
            row["passed_3s"]
            for row in selected
            if row["position"] == 3
        ),
        "position_4":sum(
            row["passed_3s"]
            for row in selected
            if row["position"] == 4
        )
    }

    print()
    print("MODELO:",name)

    for group in static_summary:

        print_metrics(
            group,
            static_summary[group][name]
        )

    print("Continuidad 3 segundos:",f"{passed}/20")

    print(
        "Posicion 3:",
        f"{totals[name]['position_3']}/10"
    )

    print(
        "Posicion 4:",
        f"{totals[name]['position_4']}/10"
    )

regressions = [
    row["label"]
    for row in class_rows
    if row["regression"]
]

print()
print("Clases con regresion:",regressions)
print("Referencia historica V7.1: 5/20")
print("Referencia reproducida:",totals["V7.1"]["passed"])

with (destination / "summary.json").open(
    "x",encoding="utf-8"
) as f:

    json.dump({
        "static":static_summary,
        "temporal":totals,
        "regressions":regressions,
        "original_sha256":ORIGINAL_HASH,
        "candidate_sha256":CANDIDATE_HASH
    },f,indent=2)

verify_original()

print()
print("CNN original: INTACTA")
print("CNN experimental: INTACTA")
print("Dataset original: INTACTO")
print("Archivos fuente modificados: 0")
print("Entrenamientos adicionales: 0")
print("Camara utilizada: NO")
print("Directorio:",destination)
print("[FIN] COMPARATIVA INDEPENDIENTE COMPLETADA.")

