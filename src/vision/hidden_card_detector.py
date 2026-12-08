"""Deteccion geometrica y textural de carta oculta.

No reconoce valores, palos ni identidades.
No utiliza CNN, GameEngine ni modelos preentrenados.
"""

from dataclasses import dataclass
from enum import Enum
from math import isfinite

import cv2
import numpy as np


class HiddenCardStatus(str, Enum):

    EMPTY = "EMPTY"
    PRESENT = "PRESENT"
    AMBIGUOUS = "AMBIGUOUS"
    INVALID_GEOMETRY = "INVALID_GEOMETRY"
    INVALID_TEXTURE = "INVALID_TEXTURE"


@dataclass(frozen=True, slots=True)
class HiddenCardConfig:

    min_texture: float = 0.25

    min_width: float = 100.0
    max_width: float = 210.0

    min_height: float = 150.0
    max_height: float = 280.0

    min_ratio: float = 1.10
    max_ratio: float = 2.10

    min_area: float = 12000.0
    max_area: float = 55000.0

    min_fill: float = 0.80

    min_object_area: float = 700.0

    def __post_init__(self):

        for name in (
            "min_texture",
            "min_width",
            "max_width",
            "min_height",
            "max_height",
            "min_ratio",
            "max_ratio",
            "min_area",
            "max_area",
            "min_fill",
            "min_object_area",
        ):

            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0
            ):

                raise ValueError(
                    f"Parametro invalido: {name}"
                )

        if not 0.25 <= self.min_texture <= 1.0:

            raise ValueError(
                "Densidad minima invalida."
            )

        if not 0.80 <= self.min_fill <= 1.0:

            raise ValueError(
                "Relleno minimo invalido."
            )

        for low, high in (
            (self.min_width, self.max_width),
            (self.min_height, self.max_height),
            (self.min_ratio, self.max_ratio),
            (self.min_area, self.max_area),
        ):

            if low >= high:

                raise ValueError(
                    "Intervalo geometrico invalido."
                )

        if self.min_object_area > self.min_area:

            raise ValueError(
                "Area minima de objeto incompatible."
            )


@dataclass(frozen=True, slots=True)
class HiddenCardGeometry:

    corners: tuple
    center: tuple

    width: float
    height: float

    ratio: float
    area: float
    fill: float


@dataclass(frozen=True, slots=True)
class HiddenCardResult:

    status: HiddenCardStatus

    object_count: int
    candidate_count: int

    threshold: int

    texture: float

    geometry: HiddenCardGeometry | None

    reason: str

    @property
    def present(self):

        return (
            self.status == HiddenCardStatus.PRESENT
        )


class HiddenCardDetector:

    WARP_WIDTH = 120
    WARP_HEIGHT = 180

    def __init__(self, config=None):

        if config is None:

            config = HiddenCardConfig()

        if not isinstance(config, HiddenCardConfig):

            raise ValueError(
                "HiddenCardConfig requerida."
            )

        self.config = config

        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (5, 5)
        )

    @staticmethod
    def normalize(gray, points):

        points = np.asarray(
            points,
            dtype=np.float32
        ).reshape(4, 2)

        ordered = np.empty(
            (4, 2),
            dtype=np.float32
        )

        sums = points.sum(axis=1)

        differences = np.diff(
            points,
            axis=1
        ).ravel()

        ordered[0] = points[np.argmin(sums)]

        ordered[2] = points[np.argmax(sums)]

        ordered[1] = points[np.argmin(differences)]

        ordered[3] = points[np.argmax(differences)]

        if len(np.unique(ordered, axis=0)) != 4:

            return None

        horizontal = np.linalg.norm(
            ordered[1] - ordered[0]
        )

        vertical = np.linalg.norm(
            ordered[3] - ordered[0]
        )

        if horizontal > vertical:

            ordered = np.roll(
                ordered,
                -1,
                axis=0
            )

        target = np.array(
            [
                [0, 0],
                [119, 0],
                [119, 179],
                [0, 179],
            ],
            dtype=np.float32
        )

        matrix = cv2.getPerspectiveTransform(
            ordered,
            target
        )

        return cv2.warpPerspective(
            gray,
            matrix,
            (120, 180)
        )

    @staticmethod
    def texture_density(warped):

        crop = warped[
            12:-12,
            10:-10
        ]

        edges = cv2.Canny(
            crop,
            40,
            100
        )

        return float(
            np.count_nonzero(edges)
            / edges.size
        )

    def detect(self, image):

        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or image.shape[0] < 150
            or image.shape[1] < 100
        ):

            raise ValueError(
                "ROI BGR uint8 invalida."
            )

        config = self.config

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        # Segmentacion automatica mediante Otsu.
        # LIGHT-01.5: validacion fisica comparativa.
        # Conserva todas las restricciones geometricas
        # y texturales del detector original.

        threshold, mask = cv2.threshold(
            blurred,
            0,
            255,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )

        threshold = int(threshold)

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            self.kernel,
            iterations=2
        )

        contours, _ = cv2.findContours(
            mask.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        objects = []

        candidates = []

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < config.min_object_area:

                continue

            objects.append(contour)

            perimeter = cv2.arcLength(
                contour,
                True
            )

            if perimeter <= 0:

                continue

            approx = cv2.approxPolyDP(
                contour,
                0.025 * perimeter,
                True
            )

            if len(approx) != 4:

                continue

            if not cv2.isContourConvex(approx):

                continue

            rect = cv2.minAreaRect(contour)

            width, height = sorted(rect[1])

            if width <= 0:

                continue

            ratio = height / width

            fill = area / (width * height)

            if not (
                config.min_width
                <= width
                <= config.max_width
            ):

                continue

            if not (
                config.min_height
                <= height
                <= config.max_height
            ):

                continue

            if not (
                config.min_ratio
                <= ratio
                <= config.max_ratio
            ):

                continue

            if not (
                config.min_area
                <= area
                <= config.max_area
            ):

                continue

            if fill < config.min_fill:

                continue

            x, y, w, h = cv2.boundingRect(
                contour
            )

            if (
                x <= 1
                or y <= 1
                or x + w >= gray.shape[1] - 1
                or y + h >= gray.shape[0] - 1
            ):

                continue

            corners = tuple(
                (float(px), float(py))
                for px, py
                in approx.reshape(4, 2)
            )

            geometry = HiddenCardGeometry(
                corners=corners,
                center=(
                    float(rect[0][0]),
                    float(rect[0][1])
                ),
                width=float(width),
                height=float(height),
                ratio=float(ratio),
                area=float(area),
                fill=float(fill),
            )

            candidates.append(geometry)

        object_count = len(objects)

        candidate_count = len(candidates)

        def finish(
            status,
            reason,
            texture=0.0,
            geometry=None
        ):

            return HiddenCardResult(
                status=status,
                object_count=object_count,
                candidate_count=candidate_count,
                threshold=threshold,
                texture=texture,
                geometry=geometry,
                reason=reason,
            )

        if object_count == 0:

            return finish(
                HiddenCardStatus.EMPTY,
                "Sin objetos significativos"
            )

        if object_count != 1:

            return finish(
                HiddenCardStatus.AMBIGUOUS,
                "Multiples objetos detectados"
            )

        if candidate_count != 1:

            return finish(
                HiddenCardStatus.INVALID_GEOMETRY,
                "Geometria incompatible"
            )

        geometry = candidates[0]

        warped = self.normalize(
            gray,
            geometry.corners
        )

        if warped is None:

            return finish(
                HiddenCardStatus.INVALID_GEOMETRY,
                "No fue posible normalizar la carta"
            )

        density = self.texture_density(warped)

        if density < config.min_texture:

            return finish(
                HiddenCardStatus.INVALID_TEXTURE,
                "Densidad de bordes insuficiente",
                texture=density,
                geometry=geometry,
            )

        return finish(
            HiddenCardStatus.PRESENT,
            "Geometria y textura compatibles con reverso",
            texture=density,
            geometry=geometry,
        )
