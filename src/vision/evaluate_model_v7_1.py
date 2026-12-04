
"""
Evaluacion definitiva de BlackjackPrototype V7.1 HD.

Evalua el mejor checkpoint sobre TRAIN limpio,
VALIDATION y TEST.

No entrena ni modifica los pesos.
No aplica data augmentation.
No modifica el dataset original.
"""

import csv
import json
import time
import hashlib

from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader

from cnn_architecture_v7 import (
    CardCNNv7,
    count_parameters
)

from card_dataset_v7_1 import (
    ROOT,
    MANIFEST,
    SPLIT_MANIFEST,
    CardDatasetV71
)


# ==========================================
# CONFIGURACION
# ==========================================

EXPERIMENT = "v7_1_definitive_01"

BASE = ROOT / "models" / EXPERIMENT

CHECKPOINT = BASE / "best_model.pth"

OUTPUT = BASE / "evaluation"

DEVICE = torch.device("cpu")

BATCH_SIZE = 16

CPU_THREADS = 6

SPLITS = ["train", "val", "test"]

EXPECTED_COUNTS = {
    "train": 1035,
    "val": 234,
    "test": 291
}

NEW_CLASSES = {
    "4_C", "5_D", "9_P", "J_C",
    "J_T", "K_T", "K_P"
}

SIMILAR_VAL_IMAGE = (
    "20261203_014647_271577_"
    "6c97f2e3d6f0_PLAYER_2_1_J_C.png"
)


# ==========================================
# FUNCIONES AUXILIARES
# ==========================================

def sha256_file(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def save_json(path, data):

    with Path(path).open(
        "x",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )


def save_csv(path, fields, rows):

    with Path(path).open(
        "x",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(rows)


def split_label(label):

    rank, suit = label.split("_")

    return rank, suit


def blackjack_value(rank):

    if rank == "A":
        return 1

    if rank in ["J", "Q", "K"]:
        return 10

    return int(rank)


def safe_divide(a, b):

    return float(a / b) if b else 0.0


# ==========================================
# CARGAR MODELO ENTRENADO
# ==========================================

def load_model():

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    config = checkpoint["config"]

    assert checkpoint["experiment"] == EXPERIMENT
    assert checkpoint["architecture"] == "CardCNNv7"
    assert checkpoint["num_classes"] == 52

    assert config["train_images"] == 1035
    assert config["val_images"] == 234
    assert config["test_images"] == 291

    assert config["pretrained"] is False
    assert config["test_used_during_training"] is False

    assert tuple(checkpoint["normalization_mean"]) == (
        0.5, 0.5, 0.5
    )

    assert tuple(checkpoint["normalization_std"]) == (
        0.5, 0.5, 0.5
    )

    # Verificar el codigo utilizado durante el entrenamiento.

    for nombre, esperado in config["source_code_sha256"].items():

        ruta = Path(__file__).resolve().parent / nombre

        assert sha256_file(ruta) == esperado, (
            f"Codigo de entrenamiento modificado: {nombre}"
        )

    assert config["manifest_sha256"] == (
        sha256_file(MANIFEST)
    )

    assert config["split_sha256"] == (
        sha256_file(SPLIT_MANIFEST)
    )

    assert checkpoint["epoch"] == 94

    classes = list(
        checkpoint["classes"]
    )

    assert len(classes) == 52

    assert checkpoint["class_to_idx"] == {
        carta: i
        for i, carta in enumerate(classes)
    }

    assert checkpoint["image_width"] == 64
    assert checkpoint["image_height"] == 128
    assert checkpoint["image_channels"] == 3

    model = CardCNNv7(
        num_classes=len(classes)
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    assert count_parameters(model) == 235588

    return model, classes, checkpoint


# ==========================================
# METRICAS POR GRUPO
# ==========================================

def grouped_metrics(predictions, fields):

    groups = defaultdict(list)

    for row in predictions:

        key = tuple(
            str(row[field])
            for field in fields
        )

        groups[key].append(row)

    result = {}

    for key, rows in sorted(groups.items()):

        total = len(rows)

        correct = sum(
            r["correct"] for r in rows
        )

        result[" | ".join(key)] = {

            "total": total,

            "correct": correct,

            "errors": total - correct,

            "accuracy":
                safe_divide(correct, total)
        }

    return result


# ==========================================
# METRICAS POR CLASE
# ==========================================

def calculate_class_metrics(matrix, classes):

    rows = []

    for i, label in enumerate(classes):

        tp = int(matrix[i, i])

        support = int(matrix[i, :].sum())

        predicted = int(matrix[:, i].sum())

        fp = predicted - tp

        fn = support - tp

        precision = safe_divide(
            tp,
            tp + fp
        )

        recall = safe_divide(
            tp,
            tp + fn
        )

        f1 = safe_divide(
            2 * precision * recall,
            precision + recall
        )

        rows.append({

            "class": label,

            "support": support,

            "predicted": predicted,

            "correct": tp,

            "false_positive": fp,

            "false_negative": fn,

            "precision": precision,

            "recall": recall,

            "f1": f1
        })

    return rows


# ==========================================
# EVALUACION DE UN CONJUNTO
# ==========================================

def evaluate_split(model, classes, split):

    dataset = CardDatasetV71(
        split=split,
        augmentation=False
    )

    assert dataset.classes == classes

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )

    criterion = nn.CrossEntropyLoss(
        reduction="sum"
    )

    matrix = np.zeros(
        (len(classes), len(classes)),
        dtype=np.int64
    )

    predictions = []

    total_loss = 0.0

    offset = 0

    start = time.perf_counter()

    model.eval()

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            logits = model(images)

            assert torch.isfinite(logits).all()

            loss = criterion(
                logits,
                labels
            )

            total_loss += loss.item()

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            top_probs, top_indices = (
                probabilities.topk(
                    k=3,
                    dim=1
                )
            )

            for i in range(labels.size(0)):

                record = dataset.records[
                    offset + i
                ]

                true_idx = labels[i].item()

                pred_idx = top_indices[i, 0].item()

                true_label = classes[true_idx]

                pred_label = classes[pred_idx]

                assert record["label"] == true_label

                true_rank, true_suit = (
                    split_label(true_label)
                )

                pred_rank, pred_suit = (
                    split_label(pred_label)
                )

                matrix[
                    true_idx,
                    pred_idx
                ] += 1

                row = {

                    "split": split,

                    "image_path":
                        record["image_path"],

                    "session_id":
                        record["session_id"],

                    "capture_id":
                        record["capture_id"],

                    "capture_block":
                        record["capture_block"],

                    "zone":
                        record["zone"],

                    "lighting":
                        record["lighting"],

                    "hand_size":
                        record["hand_size"],

                    "true_label": true_label,

                    "predicted_label": pred_label,

                    "confidence":
                        top_probs[i, 0].item(),

                    "true_class_probability":
                        probabilities[
                            i,
                            true_idx
                        ].item(),

                    "top2_label":
                        classes[
                            top_indices[i, 1].item()
                        ],

                    "top2_confidence":
                        top_probs[i, 1].item(),

                    "top3_label":
                        classes[
                            top_indices[i, 2].item()
                        ],

                    "top3_confidence":
                        top_probs[i, 2].item(),

                    "correct":
                        int(true_idx == pred_idx),

                    "top3_correct":
                        int(
                            true_idx in
                            top_indices[i].tolist()
                        ),

                    "rank_correct":
                        int(true_rank == pred_rank),

                    "suit_correct":
                        int(true_suit == pred_suit),

                    "blackjack_value_correct":
                        int(
                            blackjack_value(true_rank)
                            ==
                            blackjack_value(pred_rank)
                        )
                }

                row.update({

                    "detector_version":
                        record["detector_version"],

                    "dealing_direction":
                        record["dealing_direction"],

                    "calibration_file":
                        record["calibration_file"],

                    "normalized_position":
                        record["normalized_position"],

                    "lighting_detail":
                        record["lighting_detail"] or "Historico",

                    "spatial_position":
                        record["spatial_position"],

                    "index_number":
                        record["index_number"],

                    "detection_method":
                        record["detection_method"],

                    "width":
                        record["width"],

                    "height":
                        record["height"],

                    "class_group":
                        "NEW_7"
                        if true_label in NEW_CLASSES
                        else "PREVIOUS_45",

                    "confidence_margin":
                        (
                            top_probs[i, 0]
                            - top_probs[i, 1]
                        ).item(),

                    "known_similar_val_sample":
                        int(
                            split == "val"
                            and Path(
                                record["image_path"]
                            ).name == SIMILAR_VAL_IMAGE
                        ),

                    "sample_loss":
                        torch.nn.functional.cross_entropy(
                            logits[i:i+1],
                            labels[i:i+1],
                            reduction="sum"
                        ).item()
                })

                predictions.append(row)

            offset += labels.size(0)

    elapsed = time.perf_counter() - start

    total = len(predictions)

    assert total == len(dataset)
    assert total == EXPECTED_COUNTS[split]

    assert int(matrix.sum()) == total

    correct = int(np.trace(matrix))

    assert correct == sum(
        r["correct"]
        for r in predictions
    )

    errors = [
        r for r in predictions
        if not r["correct"]
    ]

    hits = [
        r for r in predictions
        if r["correct"]
    ]

    class_metrics = calculate_class_metrics(
        matrix,
        classes
    )

    summary = {

        "images": total,

        "correct": correct,

        "errors": total - correct,

        "accuracy":
            safe_divide(correct, total),

        "loss":
            safe_divide(total_loss, total),

        "top3_accuracy":
            safe_divide(
                sum(
                    r["top3_correct"]
                    for r in predictions
                ),
                total
            ),

        "rank_accuracy":
            safe_divide(
                sum(
                    r["rank_correct"]
                    for r in predictions
                ),
                total
            ),

        "suit_accuracy":
            safe_divide(
                sum(
                    r["suit_correct"]
                    for r in predictions
                ),
                total
            ),

        "blackjack_value_accuracy":
            safe_divide(
                sum(
                    r["blackjack_value_correct"]
                    for r in predictions
                ),
                total
            ),

        "macro_precision":
            float(np.mean([
                r["precision"]
                for r in class_metrics
            ])),

        "macro_recall":
            float(np.mean([
                r["recall"]
                for r in class_metrics
            ])),

        "macro_f1":
            float(np.mean([
                r["f1"]
                for r in class_metrics
            ])),

        "mean_confidence_correct":
            float(np.mean([
                r["confidence"]
                for r in hits
            ])) if hits else None,

        "mean_confidence_errors":
            float(np.mean([
                r["confidence"]
                for r in errors
            ])) if errors else None,

        "by_zone":
            grouped_metrics(
                predictions,
                ["zone"]
            ),

        "by_lighting":
            grouped_metrics(
                predictions,
                ["lighting"]
            ),

        "by_zone_and_hand_size":
            grouped_metrics(
                predictions,
                ["zone", "hand_size"]
            ),

        "by_capture_block":
            grouped_metrics(
                predictions,
                ["capture_block"]
            ),

        "by_detector":
            grouped_metrics(
                predictions,
                ["detector_version"]
            ),

        "by_dealing_direction":
            grouped_metrics(
                predictions,
                ["dealing_direction"]
            ),

        "by_calibration":
            grouped_metrics(
                predictions,
                ["calibration_file"]
            ),

        "by_lighting_detail":
            grouped_metrics(
                predictions,
                ["lighting_detail"]
            ),

        "by_normalized_position":
            grouped_metrics(
                predictions,
                ["zone", "normalized_position"]
            ),

        "by_class_group":
            grouped_metrics(
                predictions,
                ["class_group"]
            ),

        "by_zone_and_lighting":
            grouped_metrics(
                predictions,
                ["zone", "lighting"]
            ),

        "min_confidence_correct":
            min(
                r["confidence"] for r in hits
            ) if hits else None,

        "max_confidence_errors":
            max(
                r["confidence"] for r in errors
            ) if errors else None,

        "mean_confidence_margin":
            float(np.mean([
                r["confidence_margin"]
                for r in predictions
            ])),

        "elapsed_seconds": elapsed
    }

    if split == "val":

        similares = [
            r for r in predictions
            if r["known_similar_val_sample"]
        ]

        assert len(similares) == 1

        independientes = [
            r for r in predictions
            if not r["known_similar_val_sample"]
        ]

        assert len(independientes) == 233

        correctos = sum(
            r["correct"] for r in independientes
        )

        summary["validation_without_known_similar"] = {
            "images": len(independientes),
            "correct": correctos,
            "errors": len(independientes) - correctos,
            "accuracy": safe_divide(
                correctos,
                len(independientes)
            ),
            "loss": safe_divide(
                sum(
                    r["sample_loss"]
                    for r in independientes
                ),
                len(independientes)
            ),
            "excluded_sample": similares[0]
        }

    # ======================================
    # GUARDADO DE RESULTADOS
    # ======================================

    fields = list(predictions[0].keys())

    save_csv(
        OUTPUT / f"{split}_predictions.csv",
        fields,
        predictions
    )

    save_csv(
        OUTPUT / f"{split}_errors.csv",
        fields,
        errors
    )

    save_csv(
        OUTPUT / f"{split}_class_metrics.csv",
        list(class_metrics[0].keys()),
        class_metrics
    )

    confusion_rows = []

    for i, label in enumerate(classes):

        row = {"true_class": label}

        for j, predicted_class in enumerate(classes):

            row[predicted_class] = int(
                matrix[i, j]
            )

        confusion_rows.append(row)

    save_csv(
        OUTPUT / f"{split}_confusion_matrix.csv",
        ["true_class"] + classes,
        confusion_rows
    )

    return summary, errors, class_metrics


# ==========================================
# RESULTADOS EN TERMINAL
# ==========================================

def print_group(title, data):

    print(f"\n--- {title} ---")

    for name, row in data.items():

        print(
            f"{name:25} | "
            f"{row['correct']:3}/{row['total']:3} | "
            f"{row['accuracy']:7.2%}"
        )


def print_results(
    split,
    summary,
    errors,
    class_metrics
):

    print("\n" + "=" * 65)

    print(split.upper())

    print("=" * 65)

    print("Imagenes:", summary["images"])

    print("Aciertos:", summary["correct"])

    print("Errores:", summary["errors"])

    metrics = [

        ("Accuracy", "accuracy"),

        ("Top-3 Accuracy", "top3_accuracy"),

        ("Rank Accuracy", "rank_accuracy"),

        ("Suit Accuracy", "suit_accuracy"),

        (
            "Blackjack Value Accuracy",
            "blackjack_value_accuracy"
        ),

        ("Macro Precision", "macro_precision"),

        ("Macro Recall", "macro_recall"),

        ("Macro F1", "macro_f1")
    ]

    for title, field in metrics:

        print(
            f"{title:26}: "
            f"{summary[field]:.2%}"
        )

    print(
        f"Loss: {summary['loss']:.6f}"
    )

    for title, field in [

        (
            "Confianza media aciertos",
            "mean_confidence_correct"
        ),

        (
            "Confianza media errores",
            "mean_confidence_errors"
        )
    ]:

        value = summary[field]

        if value is None:

            print(f"{title}: N/A")

        else:

            print(f"{title}: {value:.2%}")

    print_group(
        "PRECISION POR ZONA",
        summary["by_zone"]
    )

    print_group(
        "PRECISION POR ILUMINACION",
        summary["by_lighting"]
    )

    print_group(
        "PRECISION POR ZONA Y TAMANO DE MANO",
        summary["by_zone_and_hand_size"]
    )

    print_group(
        "PRECISION POR BLOQUE TEMPORAL",
        summary["by_capture_block"]
    )

    grupos_adicionales = [
        ("ACCURACY POR DETECTOR", "by_detector"),
        ("ACCURACY POR DIRECCION", "by_dealing_direction"),
        ("ACCURACY POR CALIBRACION", "by_calibration"),
        ("ACCURACY POR ILUMINACION DETALLADA", "by_lighting_detail"),
        ("ACCURACY POR POSICION NORMALIZADA", "by_normalized_position"),
        ("ACCURACY POR GRUPO DE CLASES", "by_class_group"),
        ("ACCURACY POR ZONA E ILUMINACION", "by_zone_and_lighting")
    ]

    for titulo, campo in grupos_adicionales:

        print_group(titulo, summary[campo])

    print("\\n--- ANALISIS DE CONFIANZA ---")

    minimo = summary["min_confidence_correct"]
    maximo = summary["max_confidence_errors"]

    if minimo is not None:
        print(f"Confianza minima en aciertos: {minimo:.2%}")

    if maximo is not None:
        print(f"Confianza maxima en errores: {maximo:.2%}")

    print(
        f"Margen medio Top-1 / Top-2: "
        f"{summary['mean_confidence_margin']:.2%}"
    )

    if split == "val":

        sensibilidad = summary[
            "validation_without_known_similar"
        ]

        print("\\n--- VAL SIN LA MUESTRA SIMILAR J_C ---")

        print("Imagenes:", sensibilidad["images"])
        print("Aciertos:", sensibilidad["correct"])
        print("Errores:", sensibilidad["errors"])

        print(
            f"Accuracy: "
            f"{sensibilidad['accuracy']:.2%}"
        )

        print(
            f"Loss: "
            f"{sensibilidad['loss']:.6f}"
        )

    imperfect_classes = [

        r for r in class_metrics

        if r["recall"] < 1.0

        or r["precision"] < 1.0
    ]

    print("\n--- CLASES CON ERRORES ---")

    if not imperfect_classes:

        print("Ninguna.")

    for row in imperfect_classes:

        print(
            f"{row['class']:5} | "
            f"Aciertos: "
            f"{row['correct']}/{row['support']} | "
            f"Precision: {row['precision']:.2%} | "
            f"Recall: {row['recall']:.2%}"
        )

    print("\n--- ERRORES INDIVIDUALES ---")

    if not errors:

        print("Ninguno.")

    for row in errors:

        print(
            f"Real: {row['true_label']:5} | "
            f"Pred: {row['predicted_label']:5} | "
            f"Conf: {row['confidence']:.2%} | "
            f"{row['zone']:10} | "
            f"Luz: {row['lighting']} | "
            f"Mano: {row['hand_size']}"
        )

    print(
        f"\nTiempo: "
        f"{summary['elapsed_seconds']:.3f}s"
    )


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

def main():

    torch.set_num_threads(CPU_THREADS)

    torch.set_num_interop_threads(1)

    if OUTPUT.exists():

        raise FileExistsError(
            f"Ya existe la evaluacion: {OUTPUT}"
        )

    print("===== EVALUACION CNN V7.1 HD - 52 CLASES =====")

    print("Experimento:", EXPERIMENT)

    print("Dispositivo:", DEVICE)

    print("Hilos CPU:", CPU_THREADS)

    initial_hashes = {

        "checkpoint": sha256_file(CHECKPOINT),

        "manifest": sha256_file(MANIFEST),

        "split": sha256_file(SPLIT_MANIFEST)
    }

    model, classes, checkpoint = load_model()

    print("Checkpoint:", CHECKPOINT.name)

    print("Epoca:", checkpoint["epoch"])

    print("Clases:", len(classes))

    print("Parametros:", count_parameters(model))

    print("Data augmentation: DESACTIVADA")

    print("Modo evaluacion: ACTIVO")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    results = {}

    for split in SPLITS:

        summary, errors, class_metrics = (
            evaluate_split(
                model,
                classes,
                split
            )
        )

        results[split] = summary

        print_results(
            split,
            summary,
            errors,
            class_metrics
        )

        if split == "val":

            expected_accuracy = checkpoint[
                "metrics"
            ]["val_accuracy"]

            expected_loss = checkpoint[
                "metrics"
            ]["val_loss"]

            assert abs(
                summary["accuracy"] -
                expected_accuracy
            ) < 1e-8

            assert abs(
                summary["loss"] -
                expected_loss
            ) < 1e-5

            print(
                "[OK] Resultado de validacion "
                "reproducido."
            )

    final_hashes = {

        "checkpoint": sha256_file(CHECKPOINT),

        "manifest": sha256_file(MANIFEST),

        "split": sha256_file(SPLIT_MANIFEST)
    }

    assert initial_hashes == final_hashes

    report = {

        "experiment": EXPERIMENT,

        "architecture": "CardCNNv7",

        "checkpoint_epoch": checkpoint["epoch"],

        "classes": classes,

        "parameters": count_parameters(model),

        "hashes": initial_hashes,

        "augmentation": False,

        "test_evaluated": True,

        "results": results
    }

    save_json(
        OUTPUT / "evaluation_summary.json",
        report
    )

    print("\n===== COMPARACION FINAL =====")

    print(
        f"{'SPLIT':12} "
        f"{'ACIERTO':12} "
        f"{'ACCURACY':12} "
        f"{'LOSS':12}"
    )

    for split, row in results.items():

        hits = (
            f"{row['correct']}/{row['images']}"
        )

        print(
            f"{split.upper():12} "
            f"{hits:12} "
            f"{row['accuracy']:12.2%} "
            f"{row['loss']:12.6f}"
        )

    print("\n[OK] Evaluacion completa.")

    print("[OK] TEST evaluado por primera vez.")

    print("[OK] Pesos entrenados intactos.")

    print("[OK] Manifiesto original intacto.")

    print("[OK] Separacion definitiva intacta.")

    print("Resultados:", OUTPUT)


if __name__ == "__main__":

    main()
