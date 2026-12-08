from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np


class Gesture(str, Enum):

    NONE = "NONE"
    HIT = "HIT"
    STAY = "STAY"
    INVALID = "INVALID"


@dataclass(frozen=True, slots=True)
class FingerComponent:

    x: int
    y: int
    width: int
    height: int
    area: int
    accepted: bool
    reasons: tuple


@dataclass(frozen=True, slots=True)
class GestureResult:

    gesture: Gesture
    gray_count: int
    hsv_count: int
    gray_mask: np.ndarray
    hsv_mask: np.ndarray
    components: tuple
    reason: str


class GestureDetector:

    def __init__(self):

        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (3, 3),
        )

    def clean_mask(self, mask):

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            self.kernel,
        )

        return cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            self.kernel,
        )

    def segment_gray(self, image):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

        _, mask = cv2.threshold(
            gray,
            50,
            255,
            cv2.THRESH_BINARY,
        )

        return self.clean_mask(mask)

    def segment_hsv(self, image):

        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV,
        )

        mask = cv2.inRange(
            hsv,
            np.array([0, 15, 45], dtype=np.uint8),
            np.array([40, 230, 255], dtype=np.uint8),
        )

        return self.clean_mask(mask)

    def analyze_components(self, mask):

        count, _, stats, _ = (
            cv2.connectedComponentsWithStats(
                mask,
                connectivity=8,
            )
        )

        components = []

        for index in range(1, count):

            x, y, width, height, area = (
                int(value)
                for value in stats[index]
            )

            if area < 50:

                continue

            reasons = []

            if y > 8:

                reasons.append("entrada")

            if height < 35:

                reasons.append("longitud")

            if area < 250:

                reasons.append("area")

            if not 8 <= width <= 65:

                reasons.append("ancho")

            if height / max(width, 1) < 1.10:

                reasons.append("forma")

            if y + height >= mask.shape[0]:

                reasons.append("punta_cortada")

            components.append(
                FingerComponent(
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    area=area,
                    accepted=not reasons,
                    reasons=tuple(reasons),
                )
            )

        return tuple(components)

    def is_ambiguous(self, components):

        for component in components:

            if component.accepted:

                continue

            # Ignorar fragmentos pequenos del borde.
            # Bloquear componentes grandes que pudieran
            # representar una palma o dedos unidos.

            if (
                component.y <= 8
                and component.area >= 400
                and (
                    component.height >= 45
                    or component.width >= 55
                )
            ):

                return True

        return False

    def matching_positions(self, gray, hsv):

        gray = sorted(
            (item for item in gray if item.accepted),
            key=lambda item: item.x,
        )

        hsv = sorted(
            (item for item in hsv if item.accepted),
            key=lambda item: item.x,
        )

        if len(gray) != len(hsv):

            return False

        for a, b in zip(gray, hsv):

            center_a = a.x + a.width / 2
            center_b = b.x + b.width / 2

            if abs(center_a - center_b) > 12:

                return False

        return True

    def detect(self, image):

        if (
            image.shape != (120, 130, 3)
            or image.dtype != np.uint8
        ):

            raise ValueError(
                "Se requiere ROI BGR de 130 x 120."
            )

        gray_mask = self.segment_gray(image)

        hsv_mask = self.segment_hsv(image)

        gray = self.analyze_components(gray_mask)

        hsv = self.analyze_components(hsv_mask)

        gray_count = sum(
            item.accepted for item in gray
        )

        hsv_count = sum(
            item.accepted for item in hsv
        )

        if gray_count != hsv_count:

            gesture = Gesture.INVALID
            reason = "Metodos no coinciden"

        elif (
            self.is_ambiguous(gray)
            or self.is_ambiguous(hsv)
        ):

            gesture = Gesture.INVALID
            reason = "Componente ambiguo"

        elif not self.matching_positions(gray, hsv):

            gesture = Gesture.INVALID
            reason = "Posiciones no coinciden"

        elif gray_count == 0:

            # Una region con evidencia parcial no debe
            # interpretarse automaticamente como retirada.

            if any(
                item.y <= 8 and item.area >= 150
                for item in gray + hsv
            ):

                gesture = Gesture.INVALID
                reason = "Entrada parcial"

            else:

                gesture = Gesture.NONE
                reason = "Sin dedos validos"

        elif gray_count == 1:

            gesture = Gesture.HIT
            reason = "Un dedo"

        elif gray_count == 2:

            gesture = Gesture.STAY
            reason = "Dos dedos"

        else:

            gesture = Gesture.INVALID
            reason = "Cantidad no permitida"

        return GestureResult(
            gesture=gesture,
            gray_count=gray_count,
            hsv_count=hsv_count,
            gray_mask=gray_mask,
            hsv_mask=hsv_mask,
            components=gray,
            reason=reason,
        )
