"""Adaptador de detectores V7.1 y CNN52 para GAME-09."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, monotonic

import sys

import numpy as np

from src.vision.vision_config import VisionConfig, ZoneConfig

from src.vision.vision_observation import (
    CardAlternative,
    CardObservation,
)


@dataclass(frozen=True, slots=True)
class VisionFrame:
    """Resultado estructurado de un fotograma."""

    frame_id: int
    timestamp: float

    processed_zones: tuple[str, ...]

    observations: tuple[CardObservation, ...]

    detection_ms: float
    recognition_ms: float
    total_ms: float

    @property
    def count(self):

        return len(self.observations)

    @property
    def confident_observations(self):

        return tuple(
            item
            for item in self.observations
            if item.passes_confidence
        )

    def observations_for(self, zone):

        return tuple(
            item
            for item in self.observations
            if item.zone == zone
        )


def load_visual_components():
    """Carga los modulos originales sin iniciar sus interfaces."""

    directory = str(
        Path(__file__).resolve().parent
    )

    # Los modulos originales utilizan importaciones locales.
    if directory not in sys.path:

        sys.path.insert(0, directory)

    import detect_player_indices_v7_1 as player

    import detect_dealer_cards_estable as dealer

    from recognize_cards_v7_1 import CardRecognizerV71

    return player, dealer, CardRecognizerV71


class VisionAdapter:

    def __init__(
        self,
        config,
        *,
        recognizer=None,
        player_detector=None,
        dealer_detector=None,
        cpu_threads=4,
    ):

        if not isinstance(config, VisionConfig):

            raise ValueError(
                "Configuracion visual invalida."
            )

        if (
            type(cpu_threads) is not int
            or cpu_threads < 1
        ):

            raise ValueError(
                "Cantidad de hilos invalida."
            )

        if (
            recognizer is None
            or player_detector is None
            or dealer_detector is None
        ):

            player, dealer, recognizer_class = (
                load_visual_components()
            )

            if player_detector is None:

                player_detector = player

            if dealer_detector is None:

                dealer_detector = dealer

            if recognizer is None:

                recognizer = recognizer_class(
                    cpu_threads=cpu_threads
                )

        self.config = config

        self.recognizer = recognizer

        self.player_detector = player_detector

        self.dealer_detector = dealer_detector

        # Configuracion exclusiva en memoria.
        self.dealer_detector.MAX = 5

        self._next_frame_id = 0

    def _validate_frame(self, frame):

        expected = (
            self.config.camera.height,
            self.config.camera.width,
            3,
        )

        if (
            not isinstance(frame, np.ndarray)
            or frame.shape != expected
            or frame.dtype != np.uint8
        ):

            raise ValueError(
                f"Se requiere un fotograma BGR uint8 "
                f"con dimensiones {expected}."
            )

    def _detect_players(self, roi):

        result = (
            self.player_detector.extraer_indices(roi)
        )

        return result["indices"]

    def _detect_dealer(self, roi):

        detector = self.dealer_detector

        cards, _, _ = detector.detectar(roi)

        indices = []

        for points, method in cards:

            corners = detector.ordenar(points)

            corrected = detector.enderezar(
                roi, points
            )

            crop = corrected[
                :int(detector.H * 0.49),
                :int(detector.W * 0.27),
            ].copy()

            indices.append({
                "imagen": crop,
                "esquina": (
                    float(corners[0][0]),
                    float(corners[0][1]),
                ),
            })

        return indices

    def process(
        self,
        frame,
        player_count,
        *,
        include_dealer=False,
        dealer_bounds=None,
    ):

        self._validate_frame(frame)

        if type(include_dealer) is not bool:

            raise ValueError(
                "include_dealer debe ser booleano."
            )

        zones = self.config.active_zones(
            player_count
        )

        if not include_dealer:

            zones = tuple(
                zone
                for zone in zones
                if zone.name != "DEALER"
            )

        # ROI opcional del dealer. No modifica la calibracion.
        if dealer_bounds is not None:

            if not include_dealer:

                raise ValueError(
                    "No se permite un ROI del dealer excluido."
                )

            if (
                not isinstance(dealer_bounds, tuple)
                or len(dealer_bounds) != 4
            ):

                raise ValueError(
                    "Limites del ROI del dealer invalidos."
                )

            full_dealer = self.config.zone("DEALER")

            restricted_dealer = ZoneConfig(
                "DEALER",
                *dealer_bounds,
            )

            if not (
                full_dealer.x1 <= restricted_dealer.x1
                and full_dealer.y1 <= restricted_dealer.y1
                and restricted_dealer.x2 <= full_dealer.x2
                and restricted_dealer.y2 <= full_dealer.y2
            ):

                raise ValueError(
                    "ROI fuera de la calibracion del dealer."
                )

            zones = tuple(
                restricted_dealer
                if zone.name == "DEALER"
                else zone
                for zone in zones
            )

        timestamp = monotonic()

        start = perf_counter()

        frame_id = self._next_frame_id

        self._next_frame_id += 1

        images = []

        references = []

        for zone in zones:

            roi = frame[
                zone.y1:zone.y2,
                zone.x1:zone.x2,
            ].copy()

            if zone.name == "DEALER":

                indices = self._detect_dealer(
                    roi
                )

            else:

                indices = self._detect_players(
                    roi
                )

            for item in indices:

                image = item["imagen"]

                if (
                    not isinstance(image, np.ndarray)
                    or image.ndim != 3
                    or image.shape[2] != 3
                    or image.size == 0
                    or image.dtype != np.uint8
                ):

                    continue

                try:

                    corner = zone.local_to_global(
                        tuple(
                            float(value)
                            for value in item["esquina"]
                        )
                    )

                except ValueError:

                    continue

                images.append(image)

                references.append(
                    (zone.name, corner)
                )

        detection_end = perf_counter()

        predictions = (
            self.recognizer.predict_batch(
                images,
                top_k=3,
            )
            if images
            else []
        )

        recognition_end = perf_counter()

        if len(predictions) != len(references):

            raise RuntimeError(
                "Cantidad de predicciones inconsistente."
            )

        observations = []

        for reference, prediction in zip(
            references,
            predictions,
        ):

            zone, corner = reference

            alternatives = tuple(
                CardAlternative(
                    label=item["label"],
                    confidence=item["confidence"],
                )
                for item in prediction["top_k"]
            )

            observations.append(
                CardObservation(
                    frame_id=frame_id,
                    timestamp=timestamp,
                    zone=zone,
                    label=prediction["label"],
                    confidence=prediction["confidence"],
                    margin=prediction["margin"],
                    corner=corner,
                    top_k=alternatives,
                )
            )

        end = perf_counter()

        return VisionFrame(
            frame_id=frame_id,
            timestamp=timestamp,
            processed_zones=tuple(
                zone.name for zone in zones
            ),
            observations=tuple(observations),
            detection_ms=(
                detection_end - start
            ) * 1000,
            recognition_ms=(
                recognition_end - detection_end
            ) * 1000,
            total_ms=(
                end - start
            ) * 1000,
        )
