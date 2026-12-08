
"""Reconocedor CNN52 V8 con pesos propios y verificacion SHA256."""

from pathlib import Path
from hashlib import sha256

import torch

from src.vision.vision_adapter import load_visual_components

_, _, CardRecognizerV71 = load_visual_components()

ROOT = Path(__file__).resolve().parents[2]

ORIGINAL_MODEL = (
    ROOT / "models/v7_1_definitive_01/inference_model.pth"
)

V8_MODEL = (
    ROOT
    / "models/v8_targeted_20261208_153542"
    / "inference_model.pth"
)

ORIGINAL_SHA256 = (
    "fba20e543c012d270f1a4e6de83dd2c76"
    "c3b878a99d08c8f948c7761626026c5"
)

V8_SHA256 = (
    "803f4aaee51faaed6e53e3030a8cb45f06"
    "c673560c5d832a76810845b2344dfe"
)


class CardRecognizerV8(CardRecognizerV71):
    """Misma inferencia V7.1, con pesos V8 validados."""

    def __init__(self, cpu_threads=4):

        super().__init__(
            model_path=ORIGINAL_MODEL,
            cpu_threads=cpu_threads
        )

        actual_hash = sha256(
            V8_MODEL.read_bytes()
        ).hexdigest()

        if actual_hash != V8_SHA256:
            raise ValueError("SHA256 de CNN V8 incorrecto.")

        checkpoint = torch.load(
            V8_MODEL,
            map_location=self.device,
            weights_only=True
        )

        original = torch.load(
            ORIGINAL_MODEL,
            map_location=self.device,
            weights_only=True
        )

        # Conservar el contrato original de inferencia.
        shared_fields = (
            "format_version",
            "architecture",
            "classes",
            "class_to_idx",
            "num_classes",
            "parameters",
            "image_width",
            "image_height",
            "image_channels",
            "normalization_mean",
            "normalization_std",
            "preprocessing",
            "pretrained",
        )

        for field in shared_fields:
            if checkpoint[field] != original[field]:
                raise ValueError(
                    f"Metadato incompatible: {field}"
                )

        if checkpoint["parent_model_sha256"] != ORIGINAL_SHA256:
            raise ValueError("Modelo de origen incorrecto.")

        if checkpoint["source_epoch"] != 29:
            raise ValueError("Epoca V8 incorrecta.")

        if checkpoint["experiment"] != "v8_targeted_20261208_153542":
            raise ValueError("Experimento V8 incorrecto.")

        if checkpoint["pretrained"] is not False:
            raise ValueError("Pesos externos no autorizados.")

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        self.model.eval()

        self.model_path = V8_MODEL
        self.model_sha256 = actual_hash
        self.source_epoch = 29

        print("[CNN] Modelo V8 activado.")
        print("[CNN] SHA256:", self.model_sha256)
        print("[CNN] Clases:", self.num_classes)
        print("[CNN] Parametros:", self.parameters)
