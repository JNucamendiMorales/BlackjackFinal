
"""
Primer entrenamiento definitivo de BlackjackPrototype V7.1 HD.

CNN propia entrenada desde cero.
52 clases.
Separacion definitiva fija y auditada.
Data augmentation exclusiva de TRAIN.
TEST reservado para evaluacion independiente.
"""

import csv
import json
import time
import random
import hashlib

from pathlib import Path
from datetime import datetime

import numpy as np
import torch

from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from cnn_architecture_v7 import (
    CardCNNv7,
    count_parameters
)

from card_dataset_v7_1 import (
    ROOT,
    MANIFEST,
    SPLIT_MANIFEST,
    create_dataloaders
)

from preprocess_dataset_v7 import (
    IMAGE_WIDTH,
    IMAGE_HEIGHT,
    IMAGE_CHANNELS
)

from transforms_dataset_v7 import (
    NORMALIZATION_MEAN,
    NORMALIZATION_STD
)


# ==========================================
# CONFIGURACION V7.1 DEFINITIVA
# ==========================================

EXPERIMENT = "v7_1_definitive_01"

OUTPUT = ROOT / "models" / EXPERIMENT

SEED = 42

EPOCHS = 100

BATCH_SIZE = 16

LEARNING_RATE = 0.001

MIN_LR = 0.00001

WEIGHT_DECAY = 0.0001

EARLY_STOPPING_PATIENCE = 15

SCHEDULER_PATIENCE = 5

SCHEDULER_FACTOR = 0.5

CPU_THREADS = 6

DEVICE = torch.device("cpu")


# ==========================================
# REPRODUCIBILIDAD
# ==========================================

def configure_environment():

    random.seed(SEED)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    torch.set_num_threads(CPU_THREADS)

    torch.set_num_interop_threads(1)


def sha256_file(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def save_json(path, data):

    with Path(path).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )


def save_checkpoint(path, checkpoint):

    path = Path(path)

    temporal = path.with_suffix(".tmp")

    torch.save(
        checkpoint,
        temporal
    )

    temporal.replace(path)


# ==========================================
# ENTRENAMIENTO DE UNA EPOCA
# ==========================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0

    correct = 0

    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(images)

        loss = criterion(
            logits,
            labels
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Loss no finita durante entrenamiento."
            )

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        correct += (
            logits.argmax(dim=1) == labels
        ).sum().item()

        total += batch_size

    return (
        total_loss / total,
        correct / total
    )


# ==========================================
# VALIDACION
# ==========================================

def evaluate(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0

    correct = 0

    total = 0

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            logits = model(images)

            loss = criterion(
                logits,
                labels
            )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Loss no finita durante validacion."
                )

            batch_size = labels.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()

            total += batch_size

    return (
        total_loss / total,
        correct / total
    )


# ==========================================
# CHECKPOINT
# ==========================================

def build_checkpoint(
    model,
    optimizer,
    scheduler,
    classes,
    epoch,
    metrics,
    config
):

    return {

        "experiment": EXPERIMENT,

        "architecture": "CardCNNv7",

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "classes": classes,

        "num_classes": len(classes),

        "class_to_idx": {
            carta: indice
            for indice, carta in enumerate(classes)
        },

        "image_width": IMAGE_WIDTH,

        "image_height": IMAGE_HEIGHT,

        "image_channels": IMAGE_CHANNELS,

        "normalization_mean":
            list(NORMALIZATION_MEAN),

        "normalization_std":
            list(NORMALIZATION_STD),

        "epoch": epoch,

        "metrics": metrics,

        "config": config
    }


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

def main():

    configure_environment()

    if OUTPUT.exists():

        raise FileExistsError(
            f"El experimento ya existe: {OUTPUT}"
        )

    print("===== BLACKJACK CNN V7.1 HD - 52 CLASES =====")

    print("Experimento:", EXPERIMENT)

    print("Dispositivo:", DEVICE)

    print("Hilos CPU:", CPU_THREADS)

    print("Semilla:", SEED)

    datasets, loaders = create_dataloaders(
        batch_size=BATCH_SIZE,
        seed=SEED
    )

    assert len(datasets["train"]) == 1035
    assert len(datasets["val"]) == 234
    assert len(datasets["test"]) == 291

    assert (
        datasets["train"].class_to_idx
        == datasets["val"].class_to_idx
        == datasets["test"].class_to_idx
    )

    assert datasets["train"].augmentation
    assert not datasets["val"].augmentation
    assert not datasets["test"].augmentation

    classes = list(
        datasets["train"].classes
    )

    model = CardCNNv7(
        num_classes=len(classes)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=MIN_LR
    )

    parametros = count_parameters(model)

    assert len(classes) == 52

    assert parametros == 235588

    config = {

        "experiment": EXPERIMENT,

        "created_at":
            datetime.now().isoformat(),

        "architecture": "CardCNNv7",

        "parameters": parametros,

        "classes": classes,

        "num_classes": len(classes),

        "seed": SEED,

        "device": str(DEVICE),

        "cpu_threads": CPU_THREADS,

        "epochs": EPOCHS,

        "batch_size": BATCH_SIZE,

        "learning_rate": LEARNING_RATE,

        "min_lr": MIN_LR,

        "optimizer": "AdamW",

        "weight_decay": WEIGHT_DECAY,

        "criterion": "CrossEntropyLoss",

        "scheduler": "ReduceLROnPlateau",

        "scheduler_patience":
            SCHEDULER_PATIENCE,

        "scheduler_factor":
            SCHEDULER_FACTOR,

        "early_stopping_patience":
            EARLY_STOPPING_PATIENCE,

        "dropout": 0.35,

        "image_width": IMAGE_WIDTH,

        "image_height": IMAGE_HEIGHT,

        "image_channels": IMAGE_CHANNELS,

        "normalization_mean":
            list(NORMALIZATION_MEAN),

        "normalization_std":
            list(NORMALIZATION_STD),

        "train_images":
            len(datasets["train"]),

        "val_images":
            len(datasets["val"]),

        "test_images":
            len(datasets["test"]),

        "manifest_sha256":
            sha256_file(MANIFEST),

        "split_sha256":
            sha256_file(SPLIT_MANIFEST),

        "torch_version":
            str(torch.__version__),

        "numpy_version":
            str(np.__version__),

        "source_code_sha256": {
            nombre: sha256_file(
                Path(__file__).resolve().parent / nombre
            )
            for nombre in [
                "train_model_v7_1.py",
                "card_dataset_v7_1.py",
                "cnn_architecture_v7.py",
                "preprocess_dataset_v7.py",
                "transforms_dataset_v7.py"
            ]
        },

        "dataset_version": "V7.1",

        "dataset_total_images": 1560,

        "dataset_temporal_blocks": 13,

        "dataset_sessions": 43,

        "dataset_captures": 144,

        "known_cross_split_similarity": {
            "label": "J_C",
            "train_image": (
                "20261202_132034_246711_"
                "c6705dbab3e0_PLAYER_2_1_J_C.png"
            ),
            "val_image": (
                "20261203_014647_271577_"
                "6c97f2e3d6f0_PLAYER_2_1_J_C.png"
            ),
            "exact_duplicate": False,
            "affects_test": False
        },

        "pretrained": False,

        "test_used_during_training": False
    }

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    save_json(
        OUTPUT / "config.json",
        config
    )

    history_path = (
        OUTPUT / "training_history.csv"
    )

    fields = [

        "epoch",

        "train_loss",

        "train_accuracy",

        "val_loss",

        "val_accuracy",

        "accuracy_gap",

        "learning_rate",

        "next_learning_rate",

        "epoch_seconds",

        "elapsed_seconds",

        "best_model"
    ]

    with history_path.open(
        "x",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

    best_accuracy = -1.0

    best_loss = float("inf")

    best_epoch = 0

    stale_epochs = 0

    last_epoch = 0

    stopped_early = False

    interrupted = False

    start = time.perf_counter()

    print("\n===== CONFIGURACION =====")

    print("Clases:", len(classes))

    print("Parametros:", parametros)

    print("TRAIN:", len(datasets["train"]))

    print("VAL:", len(datasets["val"]))

    print("TEST reservado:", len(datasets["test"]))

    print("Epocas maximas:", EPOCHS)

    print("Batch size:", BATCH_SIZE)

    print("Learning rate:", LEARNING_RATE)

    print("\n===== ENTRENAMIENTO =====")

    try:

        for epoch in range(1, EPOCHS + 1):

            epoch_start = time.perf_counter()

            lr = optimizer.param_groups[0]["lr"]

            train_loss, train_accuracy = (
                train_one_epoch(
                    model,
                    loaders["train"],
                    criterion,
                    optimizer
                )
            )

            val_loss, val_accuracy = evaluate(
                model,
                loaders["val"],
                criterion
            )

            scheduler.step(val_loss)

            next_lr = (
                optimizer.param_groups[0]["lr"]
            )

            improved = (

                val_accuracy > best_accuracy

                or (

                    val_accuracy == best_accuracy

                    and val_loss < best_loss - 1e-5
                )
            )

            if improved:

                best_accuracy = val_accuracy

                best_loss = val_loss

                best_epoch = epoch

                stale_epochs = 0

            else:

                stale_epochs += 1

            metrics = {

                "epoch": epoch,

                "train_loss": train_loss,

                "train_accuracy": train_accuracy,

                "val_loss": val_loss,

                "val_accuracy": val_accuracy,

                "accuracy_gap":
                    train_accuracy - val_accuracy,

                "learning_rate": lr,

                "next_learning_rate": next_lr,

                "epoch_seconds":
                    time.perf_counter() - epoch_start,

                "elapsed_seconds":
                    time.perf_counter() - start,

                "best_model": int(improved)
            }

            checkpoint = build_checkpoint(
                model,
                optimizer,
                scheduler,
                classes,
                epoch,
                metrics,
                config
            )

            save_checkpoint(
                OUTPUT / "last_model.pth",
                checkpoint
            )

            if improved:

                save_checkpoint(
                    OUTPUT / "best_model.pth",
                    checkpoint
                )

            with history_path.open(
                "a",
                encoding="utf-8",
                newline=""
            ) as f:

                writer = csv.DictWriter(
                    f,
                    fieldnames=fields
                )

                writer.writerow(metrics)

            last_epoch = epoch

            indicador = (
                " | BEST"
                if improved
                else ""
            )

            print(

                f"Epoch {epoch:03d}/{EPOCHS} | "

                f"Train Loss: {train_loss:.4f} | "

                f"Train Acc: {train_accuracy:.2%} | "

                f"Val Loss: {val_loss:.4f} | "

                f"Val Acc: {val_accuracy:.2%} | "

                f"LR: {lr:.6f} | "

                f"Time: {metrics['epoch_seconds']:.2f}s"

                f"{indicador}",

                flush=True
            )

            if next_lr < lr:

                print(
                    f"  [LR] {lr:.6f} -> {next_lr:.6f}",
                    flush=True
                )

            if stale_epochs >= EARLY_STOPPING_PATIENCE:

                stopped_early = True

                print(
                    "\n[EARLY STOPPING] "
                    f"{stale_epochs} epocas sin mejora."
                )

                break

    except KeyboardInterrupt:

        interrupted = True

        print(
            "\n[AVISO] Entrenamiento interrumpido."
        )

        print(
            "Se conservan los checkpoints "
            "de las epocas completadas."
        )

    elapsed = time.perf_counter() - start

    summary = {

        "experiment": EXPERIMENT,

        "epochs_completed": last_epoch,

        "best_epoch": best_epoch,

        "best_validation_accuracy":
            best_accuracy if best_epoch else None,

        "best_validation_loss":
            best_loss if best_epoch else None,

        "elapsed_seconds": elapsed,

        "stopped_early": stopped_early,

        "interrupted": interrupted,

        "best_model":
            "best_model.pth" if best_epoch else None,

        "test_evaluated": False,

        "finished_at":
            datetime.now().isoformat()
    }

    save_json(
        OUTPUT / "training_summary.json",
        summary
    )

    print("\n===== RESUMEN FINAL =====")

    print("Epocas completadas:", last_epoch)

    print("Mejor epoca:", best_epoch)

    if best_epoch:

        print(
            f"Mejor Validation Accuracy: "
            f"{best_accuracy:.2%}"
        )

        print(
            f"Mejor modelo - Validation Loss: "
            f"{best_loss:.4f}"
        )

    print(f"Tiempo total: {elapsed:.2f}s")

    print("Resultados:", OUTPUT)

    print("[OK] TEST no evaluado.")

    print("[OK] Dataset original intacto.")

    print("[OK] Modelos anteriores intactos.")


if __name__ == "__main__":

    main()
