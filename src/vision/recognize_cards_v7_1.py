
"""
Motor de reconocimiento neuronal BlackjackPrototype V7.1 HD.

Clasificacion por lotes.
Entrada: imagenes BGR de OpenCV.
Salida: cartas, puntuaciones Softmax y Top-3.

Sin entrenamiento.
Sin dependencia directa de la camara.
"""

import time
import hashlib

from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image

from cnn_architecture_v7 import (
    CardCNNv7,
    count_parameters
)

from transforms_dataset_v7 import (
    get_eval_transform,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD
)

from preprocess_dataset_v7 import (
    IMAGE_WIDTH,
    IMAGE_HEIGHT,
    IMAGE_CHANNELS
)


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL = (
    ROOT
    / "models"
    / "v7_1_definitive_01"
    / "inference_model.pth"
)


EXPECTED_CLASSES = 52

EXPECTED_PARAMETERS = 235588

EXPECTED_EPOCH = 94

EXPECTED_EXPERIMENT = "v7_1_definitive_01"

EXPECTED_MODEL_SHA256 = (
    "fba20e543c012d270f1a4e6de83dd2c76"
    "c3b878a99d08c8f948c7761626026c5"
)

EXPECTED_SOURCE_SHA256 = (
    "4cb83e449ffd3a3ff042ab7083698e456"
    "bdd3dd0f3f67a28849d06949f919587"
)

EXPECTED_LABELS = {
    f"{rank}_{suit}"
    for rank in [
        "A", "2", "3", "4", "5", "6",
        "7", "8", "9", "10", "J", "Q", "K"
    ]
    for suit in ["C", "D", "T", "P"]
}


class CardRecognizerV71:

    def __init__(
        self,
        model_path=DEFAULT_MODEL,
        cpu_threads=4
    ):

        self.device = torch.device("cpu")

        self.model_path = Path(model_path)

        if not self.model_path.is_file():

            raise FileNotFoundError(
                f"Modelo no encontrado: {self.model_path}"
            )

        self.model_sha256 = hashlib.sha256(
            self.model_path.read_bytes()
        ).hexdigest()

        if self.model_sha256 != EXPECTED_MODEL_SHA256:

            raise ValueError(
                "El SHA256 del modelo V7.1 no coincide."
            )

        if cpu_threads < 1:
            raise ValueError(
                "Cantidad de hilos invalida."
            )

        torch.set_num_threads(cpu_threads)

        self.cpu_threads = cpu_threads

        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True
        )

        if checkpoint["format_version"] != 1:
            raise ValueError(
                "Formato de modelo incompatible."
            )

        if checkpoint["architecture"] != "CardCNNv7":
            raise ValueError(
                "Arquitectura incompatible."
            )

        assert checkpoint["experiment"] == (
            EXPECTED_EXPERIMENT
        )

        assert checkpoint["source_epoch"] == (
            EXPECTED_EPOCH
        )

        assert checkpoint["source_checkpoint_sha256"] == (
            EXPECTED_SOURCE_SHA256
        )

        assert checkpoint["num_classes"] == (
            EXPECTED_CLASSES
        )

        assert checkpoint["parameters"] == (
            EXPECTED_PARAMETERS
        )

        assert checkpoint["pretrained"] is False

        self.classes = list(
            checkpoint["classes"]
        )

        assert set(self.classes) == EXPECTED_LABELS

        self.num_classes = len(
            self.classes
        )

        self.source_epoch = checkpoint[
            "source_epoch"
        ]

        assert checkpoint["num_classes"] == (
            self.num_classes
        )

        assert len(set(self.classes)) == (
            self.num_classes
        )

        assert checkpoint["class_to_idx"] == {
            carta: i
            for i, carta in enumerate(self.classes)
        }

        assert checkpoint["image_width"] == IMAGE_WIDTH

        assert checkpoint["image_height"] == IMAGE_HEIGHT

        assert checkpoint["image_channels"] == IMAGE_CHANNELS

        assert tuple(
            checkpoint["normalization_mean"]
        ) == NORMALIZATION_MEAN

        assert tuple(
            checkpoint["normalization_std"]
        ) == NORMALIZATION_STD

        assert checkpoint["preprocessing"] == (
            "preprocess_dataset_v7"
        )

        self.model = CardCNNv7(
            num_classes=self.num_classes
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        self.model.eval()

        self.transform = get_eval_transform()

        self.parameters = count_parameters(
            self.model
        )

        assert self.parameters == EXPECTED_PARAMETERS

        assert self.num_classes == EXPECTED_CLASSES

        self.last_timings = {

            "batch_size": 0,

            "preprocessing_ms": 0.0,

            "inference_ms": 0.0,

            "postprocessing_ms": 0.0,

            "total_ms": 0.0
        }


    def preprocess_bgr(self, image):

        if not isinstance(image, np.ndarray):

            raise TypeError(
                "Se esperaba una imagen NumPy."
            )

        if image.size == 0:

            raise ValueError(
                "Imagen vacia."
            )

        if (
            image.ndim != 3
            or image.shape[2] != 3
        ):

            raise ValueError(
                "Se esperaba una imagen BGR de 3 canales."
            )

        if image.dtype != np.uint8:

            raise ValueError(
                "Se esperaba una imagen uint8."
            )

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(rgb)

        tensor = self.transform(
            pil_image
        )

        return tensor


    def predict_batch(self, images, top_k=3):

        images = list(images)

        if not 1 <= top_k <= self.num_classes:

            raise ValueError(
                "Valor top_k invalido."
            )

        if not images:

            self.last_timings = {

                "batch_size": 0,

                "preprocessing_ms": 0.0,

                "inference_ms": 0.0,

                "postprocessing_ms": 0.0,

                "total_ms": 0.0
            }

            return []

        start = time.perf_counter()

        tensors = [

            self.preprocess_bgr(image)

            for image in images
        ]

        batch = torch.stack(
            tensors,
            dim=0
        ).to(self.device)

        preprocessing_end = time.perf_counter()

        with torch.inference_mode():

            logits = self.model(batch)

        inference_end = time.perf_counter()

        with torch.inference_mode():

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            top_probs, top_indices = (
                probabilities.topk(
                    k=top_k,
                    dim=1
                )
            )

        scores = top_probs.tolist()

        indices = top_indices.tolist()

        predictions = []

        for i in range(len(images)):

            candidates = [

                {

                    "label":
                        self.classes[class_idx],

                    "confidence":
                        float(confidence)
                }

                for class_idx, confidence in zip(
                    indices[i],
                    scores[i]
                )
            ]

            label = candidates[0]["label"]

            rank, suit = label.split("_")

            margin = (

                candidates[0]["confidence"]

                - candidates[1]["confidence"]

                if top_k >= 2

                else None
            )

            predictions.append({

                "label": label,

                "rank": rank,

                "suit": suit,

                "confidence":
                    candidates[0]["confidence"],

                "margin": margin,

                "top_k": candidates
            })

        end = time.perf_counter()

        self.last_timings = {

            "batch_size":
                len(images),

            "preprocessing_ms":
                (preprocessing_end - start) * 1000,

            "inference_ms":
                (inference_end - preprocessing_end) * 1000,

            "postprocessing_ms":
                (end - inference_end) * 1000,

            "total_ms":
                (end - start) * 1000
        }

        return predictions


    def predict_one(self, image, top_k=3):

        return self.predict_batch(
            [image],
            top_k=top_k
        )[0]


if __name__ == "__main__":

    print("===== MOTOR DE RECONOCIMIENTO V7.1 - 52 CLASES =====")

    recognizer = CardRecognizerV71(
        cpu_threads=4
    )

    print("Modelo:", recognizer.model_path)

    print("SHA256:", recognizer.model_sha256)

    assert recognizer.num_classes == 52

    assert recognizer.parameters == 235588

    assert recognizer.source_epoch == 94

    print("Clases:", recognizer.num_classes)

    print("Epoca:", recognizer.source_epoch)

    print("Parametros:", recognizer.parameters)

    print("Dispositivo:", recognizer.device)

    print("Hilos CPU:", recognizer.cpu_threads)

    print("\n===== PRUEBA TECNICA =====")

    rng = np.random.default_rng(42)

    for batch_size in [1, 4, 12, 16, 17]:

        images = [

            rng.integers(
                0,
                256,
                size=(56, 32, 3),
                dtype=np.uint8
            )

            for _ in range(batch_size)
        ]

        predictions = recognizer.predict_batch(
            images
        )

        assert len(predictions) == batch_size

        for prediction in predictions:

            assert (
                prediction["label"]
                in recognizer.classes
            )

            assert (
                0 <= prediction["confidence"] <= 1
            )

            assert len(
                prediction["top_k"]
            ) == 3

            assert prediction["margin"] >= 0

        print(
            f"Batch {batch_size:2} | "
            f"Predicciones: {len(predictions):2} | "
            f"Total: "
            f"{recognizer.last_timings['total_ms']:.3f} ms"
            " | OK"
        )

    assert recognizer.predict_batch([]) == []

    print("\n[OK] Carga del modelo funcional.")

    print("[OK] Conversion BGR a RGB funcional.")

    print("[OK] Preprocesamiento funcional.")

    print("[OK] Clasificacion por lotes funcional.")

    print("[OK] Top-3 funcional.")

    print("[OK] Lotes vacios soportados.")

    print("[OK] Motor de reconocimiento validado.")

    print("[AVISO] Prueba con imagenes sinteticas.")

    print("[AVISO] Esta prueba no mide precision en tiempo real.")
