"""
Exportacion del modelo ligero BlackjackPrototype V7.1.

Conserva los pesos y buffers originales.
No aplica cuantizacion ni poda.
No utiliza TEST.
No modifica los checkpoints existentes.
"""

import hashlib
import os
import tempfile

from pathlib import Path

import torch

from cnn_architecture_v7 import (
    CardCNNv7,
    count_parameters
)

from card_dataset_v7_1 import (
    ROOT,
    MANIFEST,
    SPLIT_MANIFEST,
    EXPECTED_LABELS,
    CardDatasetV71,
    load_split_manifest
)


# ==========================================
# CONFIGURACION
# ==========================================

EXPERIMENT = "v7_1_definitive_01"

BASE = ROOT / "models" / EXPERIMENT

SOURCE = BASE / "best_model.pth"

OUTPUT = BASE / "inference_model.pth"

EXPECTED_EPOCH = 94

EXPECTED_CLASSES = 52

EXPECTED_PARAMETERS = 235588

EXPECTED_CHECKPOINT_SHA256 = (
    "4cb83e449ffd3a3ff042ab7083698e456"
    "bdd3dd0f3f67a28849d06949f919587"
)

CPU_THREADS = 4

DEVICE = torch.device("cpu")


# ==========================================
# FUNCIONES AUXILIARES
# ==========================================

def sha256_file(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def build_model(checkpoint):

    model = CardCNNv7(
        num_classes=checkpoint["num_classes"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    assert count_parameters(model) == (
        EXPECTED_PARAMETERS
    )

    return model


# ==========================================
# VALIDAR CHECKPOINT ORIGINAL
# ==========================================

def validate_checkpoint(checkpoint):

    config = checkpoint["config"]

    assert checkpoint["experiment"] == EXPERIMENT

    assert checkpoint["architecture"] == "CardCNNv7"

    assert checkpoint["epoch"] == EXPECTED_EPOCH

    assert checkpoint["num_classes"] == EXPECTED_CLASSES

    assert config["pretrained"] is False

    assert config["test_used_during_training"] is False

    classes = list(checkpoint["classes"])

    assert len(classes) == EXPECTED_CLASSES

    assert set(classes) == EXPECTED_LABELS

    assert checkpoint["class_to_idx"] == {
        carta: indice
        for indice, carta in enumerate(classes)
    }

    _, dataset_classes = load_split_manifest()

    assert classes == dataset_classes

    assert checkpoint["image_width"] == 64

    assert checkpoint["image_height"] == 128

    assert checkpoint["image_channels"] == 3

    assert tuple(checkpoint["normalization_mean"]) == (
        0.5, 0.5, 0.5
    )

    assert tuple(checkpoint["normalization_std"]) == (
        0.5, 0.5, 0.5
    )

    assert config["manifest_sha256"] == (
        sha256_file(MANIFEST)
    )

    assert config["split_sha256"] == (
        sha256_file(SPLIT_MANIFEST)
    )

    for nombre, esperado in (
        config["source_code_sha256"].items()
    ):

        ruta = Path(__file__).resolve().parent / nombre

        assert sha256_file(ruta) == esperado, (
            f"Codigo modificado: {nombre}"
        )

    for nombre, tensor in (
        checkpoint["model_state_dict"].items()
    ):

        assert isinstance(tensor, torch.Tensor), nombre

        assert torch.isfinite(tensor).all(), nombre

    return classes


# ==========================================
# CONSTRUIR MODELO LIGERO
# ==========================================

def build_inference_checkpoint(checkpoint, source_hash):

    config = checkpoint["config"]

    return {

        "format_version": 1,

        "experiment": EXPERIMENT,

        "architecture": "CardCNNv7",

        "source_epoch": checkpoint["epoch"],

        "source_checkpoint_sha256": source_hash,

        "classes": list(checkpoint["classes"]),

        "num_classes": checkpoint["num_classes"],

        "class_to_idx": dict(
            checkpoint["class_to_idx"]
        ),

        "image_width": checkpoint["image_width"],

        "image_height": checkpoint["image_height"],

        "image_channels": checkpoint["image_channels"],

        "normalization_mean": tuple(
            checkpoint["normalization_mean"]
        ),

        "normalization_std": tuple(
            checkpoint["normalization_std"]
        ),

        "preprocessing": "preprocess_dataset_v7",

        "parameters": EXPECTED_PARAMETERS,

        "manifest_sha256": config["manifest_sha256"],

        "split_sha256": config["split_sha256"],

        "source_code_sha256": dict(
            config["source_code_sha256"]
        ),

        "pretrained": False,

        "model_state_dict": {
            nombre: tensor.detach().cpu().clone()
            for nombre, tensor in
            checkpoint["model_state_dict"].items()
        }
    }


# ==========================================
# VERIFICAR EQUIVALENCIA DE PESOS
# ==========================================

def verify_state_dict(original, exported):

    state_original = original["model_state_dict"]

    state_exported = exported["model_state_dict"]

    assert set(state_original) == set(state_exported)

    total = 0

    for nombre, tensor in state_original.items():

        otro = state_exported[nombre]

        assert tensor.shape == otro.shape, nombre

        assert tensor.dtype == otro.dtype, nombre

        assert torch.equal(tensor, otro), nombre

        total += 1

    return total


# ==========================================
# VERIFICAR EQUIVALENCIA DE PREDICCIONES
# ==========================================

def verify_predictions(original, exported):

    model_original = build_model(original)

    model_exported = build_model(exported)

    generator = torch.Generator()

    generator.manual_seed(42)

    print("\n===== EQUIVALENCIA CON DATOS SINTETICOS =====")

    with torch.inference_mode():

        for batch_size in [1, 4, 12, 16, 17]:

            entrada = (
                torch.rand(
                    batch_size,
                    3,
                    128,
                    64,
                    generator=generator
                ) * 2 - 1
            )

            logits_original = model_original(entrada)

            logits_exported = model_exported(entrada)

            assert torch.isfinite(logits_exported).all()

            assert torch.equal(
                logits_original,
                logits_exported
            )

            diferencia = (
                logits_original - logits_exported
            ).abs().max().item()

            print(
                f"Batch {batch_size:2d} | "
                f"Salida: {tuple(logits_exported.shape)} | "
                f"Diferencia maxima: {diferencia:.10f} | OK"
            )

    print("\n===== EQUIVALENCIA CON IMAGENES REALES =====")

    dataset = CardDatasetV71(
        split="val",
        augmentation=False
    )

    assert dataset.classes == original["classes"]

    assert len(dataset) == 234

    # Una imagen de VALIDATION por cada clase.

    indices = {}

    for i, record in enumerate(dataset.records):

        indices.setdefault(
            record["label"],
            i
        )

    assert len(indices) == EXPECTED_CLASSES

    seleccion = [
        indices[carta]
        for carta in dataset.classes
    ]

    total = 0

    max_difference = 0.0

    with torch.inference_mode():

        for start in range(0, len(seleccion), 16):

            lote = seleccion[start:start + 16]

            images = torch.stack([
                dataset[i][0]
                for i in lote
            ])

            logits_original = model_original(images)

            logits_exported = model_exported(images)

            assert torch.equal(
                logits_original,
                logits_exported
            )

            diferencia = (
                logits_original - logits_exported
            ).abs().max().item()

            max_difference = max(
                max_difference,
                diferencia
            )

            total += len(lote)

            print(
                f"Imagenes verificadas: {total:2d}/52 | "
                f"Diferencia maxima: {diferencia:.10f} | OK"
            )

    assert total == 52

    print("\nClases verificadas:", total)

    print(
        "Diferencia maxima global:",
        max_difference
    )

    return total


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

def main():

    torch.set_num_threads(CPU_THREADS)

    torch.set_num_interop_threads(1)

    assert SOURCE.is_file()

    assert not OUTPUT.exists(), (
        "El modelo ligero ya existe."
    )

    protected_files = {
        "best_model": SOURCE,
        "last_model": BASE / "last_model.pth",
        "manifest": MANIFEST,
        "split": SPLIT_MANIFEST
    }

    initial_hashes = {
        nombre: sha256_file(ruta)
        for nombre, ruta in protected_files.items()
    }

    assert initial_hashes["best_model"] == (
        EXPECTED_CHECKPOINT_SHA256
    )

    print("===== EXPORTACION CNN V7.1 =====")

    print("Experimento:", EXPERIMENT)

    print("Checkpoint:", SOURCE)

    print("SHA256:", initial_hashes["best_model"])

    checkpoint = torch.load(
        SOURCE,
        map_location=DEVICE,
        weights_only=True
    )

    classes = validate_checkpoint(checkpoint)

    print("\n===== CHECKPOINT VALIDADO =====")

    print("Epoca:", checkpoint["epoch"])

    print("Clases:", len(classes))

    print("Parametros:", EXPECTED_PARAMETERS)

    print("Dispositivo:", DEVICE)

    exported = build_inference_checkpoint(
        checkpoint,
        initial_hashes["best_model"]
    )

    # Guardado temporal para validar el archivo real
    # antes de publicarlo como modelo definitivo.

    fd, temp_name = tempfile.mkstemp(
        prefix=".inference_v7_1_",
        suffix=".tmp",
        dir=BASE
    )

    os.close(fd)

    temporal = Path(temp_name)

    try:

        torch.save(exported, temporal)

        reloaded = torch.load(
            temporal,
            map_location=DEVICE,
            weights_only=True
        )

        total_tensors = verify_state_dict(
            checkpoint,
            reloaded
        )

        print("\n===== EQUIVALENCIA DE PESOS =====")

        print("Tensores y buffers identicos:", total_tensors)

        assert reloaded["classes"] == classes

        assert reloaded["class_to_idx"] == (
            checkpoint["class_to_idx"]
        )

        assert "optimizer_state_dict" not in reloaded

        assert "scheduler_state_dict" not in reloaded

        verify_predictions(
            checkpoint,
            reloaded
        )

        final_hashes = {
            nombre: sha256_file(ruta)
            for nombre, ruta in protected_files.items()
        }

        assert final_hashes == initial_hashes

        # Publicar sin sobrescribir un modelo existente.

        os.link(temporal, OUTPUT)

    finally:

        temporal.unlink(missing_ok=True)

    original_size = SOURCE.stat().st_size

    exported_size = OUTPUT.stat().st_size

    reduction = (
        1 - exported_size / original_size
    ) * 100

    print("\n===== MODELO EXPORTADO =====")

    print("Archivo:", OUTPUT)

    print(
        f"Checkpoint original: "
        f"{original_size / 1024:.2f} KiB"
    )

    print(
        f"Modelo de inferencia: "
        f"{exported_size / 1024:.2f} KiB"
    )

    print(f"Reduccion de tamano: {reduction:.2f}%")

    print("SHA256 inferencia:", sha256_file(OUTPUT))

    print("\n===== RESULTADO FINAL =====")

    print("[OK] Modelo de 52 clases exportado.")
    print("[OK] Pesos y buffers identicos.")
    print("[OK] Logits identicos.")
    print("[OK] 52 clases verificadas con imagenes VAL.")
    print("[OK] Sin cuantizacion.")
    print("[OK] Sin poda de parametros.")
    print("[OK] Sin estado del optimizador ni scheduler.")
    print("[OK] Checkpoints originales intactos.")
    print("[OK] Manifiesto y split intactos.")
    print("[OK] TEST no utilizado en la exportacion.")
    print("[OK] Modelo listo para inferencia.")

    print("\nEXPORTACION COMPLETADA.")


if __name__ == "__main__":

    main()
