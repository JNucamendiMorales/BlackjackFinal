"""Proteccion visual del dealer para GAME-09."""

from dataclasses import dataclass
from enum import Enum
from math import isfinite

import numpy as np

from src.vision.vision_config import VisionConfig


class DealerVisibilityMode(str, Enum):

    VISIBLE_ONLY = "VISIBLE_ONLY"
    EXCLUDED = "EXCLUDED"
    FULL = "FULL"


@dataclass(frozen=True, slots=True)
class DealerVisibilityConfig:

    visible_fraction: float = 0.25

    def __post_init__(self):

        value = self.visible_fraction

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or not 0.0 < value < 1.0
        ):

            raise ValueError(
                "Fraccion visible invalida."
            )

        object.__setattr__(
            self,
            "visible_fraction",
            float(value),
        )


class DealerVisibility:
    """Prepara una imagen sin exponer regiones restringidas."""

    def __init__(
        self,
        vision_config,
        config=None,
    ):

        if not isinstance(vision_config, VisionConfig):

            raise ValueError(
                "Se requiere VisionConfig."
            )

        if config is None:

            config = DealerVisibilityConfig()

        if not isinstance(
            config,
            DealerVisibilityConfig,
        ):

            raise ValueError(
                "Configuracion de visibilidad invalida."
            )

        self.vision_config = vision_config
        self.config = config

        dealer = vision_config.zone("DEALER")

        visible_width = int(
            dealer.width
            * config.visible_fraction
        )

        if not 1 <= visible_width < dealer.width:

            raise ValueError(
                "Region visible insuficiente."
            )

        self._split_x = dealer.x1 + visible_width

    @property
    def visible_bounds(self):

        zone = self.vision_config.zone("DEALER")

        return (
            zone.x1,
            zone.y1,
            self._split_x,
            zone.y2,
        )

    @property
    def restricted_bounds(self):

        zone = self.vision_config.zone("DEALER")

        return (
            self._split_x,
            zone.y1,
            zone.x2,
            zone.y2,
        )

    def includes_dealer(self, mode):

        if not isinstance(
            mode,
            DealerVisibilityMode,
        ):

            raise ValueError(
                "Modo de visibilidad invalido."
            )

        return mode != DealerVisibilityMode.EXCLUDED

    def prepare(self, frame, mode):
        """Devuelve una copia protegida del fotograma."""

        if not isinstance(
            mode,
            DealerVisibilityMode,
        ):

            raise ValueError(
                "Modo de visibilidad invalido."
            )

        camera = self.vision_config.camera

        expected_shape = (
            camera.height,
            camera.width,
            3,
        )

        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.shape != expected_shape
        ):

            raise ValueError(
                "Fotograma visual invalido."
            )

        protected = frame.copy()

        if mode == DealerVisibilityMode.FULL:

            return protected

        if mode == DealerVisibilityMode.EXCLUDED:

            bounds = (
                self.vision_config
                .zone("DEALER")
                .bounds
            )

        else:

            bounds = self.restricted_bounds

        x1, y1, x2, y2 = bounds

        protected[y1:y2, x1:x2] = 0

        return protected
