
"""Seleccion explicita del reconocedor neuronal local."""

from src.vision.vision_adapter import load_visual_components


def create_recognizer(version="v8", *, cpu_threads=4):

    if version == "v7_1":

        _, _, CardRecognizerV71 = load_visual_components()

        recognizer = CardRecognizerV71(
            cpu_threads=cpu_threads
        )

        print("[CNN] Modelo V7.1 activado.")

        return recognizer

    if version == "v8":

        from src.vision.recognize_cards_v8 import CardRecognizerV8

        return CardRecognizerV8(
            cpu_threads=cpu_threads
        )

    raise ValueError(
        f"Version neuronal no soportada: {version}"
    )
