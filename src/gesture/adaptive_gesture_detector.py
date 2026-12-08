from dataclasses import replace
import math

import cv2
import numpy as np

from src.gesture.gesture_detector import GestureDetector


class AdaptiveGestureDetector(GestureDetector):

    def __init__(self, improve_inclination=True):

        super().__init__()

        self.improve_inclination = improve_inclination

        self.background = 0.0

        self.threshold = 50

        self.verification_threshold = None

        self.verification = "HSV"

    def segment_gray(self, image):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        self.background = float(
            np.percentile(gray, 20)
        )

        self.threshold = min(
            240,
            max(
                50,
                int(self.background + 35)
            )
        )

        _, mask = cv2.threshold(
            gray,
            self.threshold,
            255,
            cv2.THRESH_BINARY
        )

        return self.clean_mask(mask)

    def segment_hsv(self, image):

        if self.background < 40:

            self.verification = "HSV"

            self.verification_threshold = None

            return super().segment_hsv(image)

        self.verification = "CONTRASTE"

        self.verification_threshold = min(
            245,
            max(
                60,
                int(self.background + 55)
            )
        )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        _, mask = cv2.threshold(
            gray,
            self.verification_threshold,
            255,
            cv2.THRESH_BINARY
        )

        return self.clean_mask(mask)

    def analyze_components(self, mask):

        components = super().analyze_components(mask)

        if not self.improve_inclination:

            return components

        _, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                mask,
                connectivity=8
            )
        )

        updated = []

        for component in components:

            if component.accepted:

                updated.append(component)

                continue

            # Solo reconsiderar rechazos geometricos.
            # No modificar profundidad, entrada ni area.

            eligible = (
                bool(component.reasons)
                and set(component.reasons).issubset(
                    {"ancho", "forma"}
                )
                and component.height >= 55
                and 8 <= component.width <= 75
                and component.x > 0
                and component.x + component.width < mask.shape[1]
            )

            if not eligible:

                updated.append(component)

                continue

            matches = []

            for index in range(1, len(stats)):

                x, y, w, h, area = (
                    int(v) for v in stats[index]
                )

                if (
                    x == component.x
                    and y == component.y
                    and w == component.width
                    and h == component.height
                    and area == component.area
                ):

                    matches.append(index)

            if len(matches) != 1:

                updated.append(component)

                continue

            ys, xs = np.where(labels == matches[0])

            points = np.column_stack(
                (xs, ys)
            ).astype(np.float32)

            rect = cv2.minAreaRect(points)

            box = cv2.boxPoints(rect)

            edges = np.roll(
                box, -1, axis=0
            ) - box

            lengths = np.linalg.norm(
                edges, axis=1
            )

            long_index = int(np.argmax(lengths))

            length = float(lengths[long_index])

            width = float(np.min(lengths))

            dx, dy = edges[long_index]

            inclination = math.degrees(
                math.atan2(
                    abs(float(dx)),
                    abs(float(dy))
                )
            )

            # Rescate conservador de dedos inclinados.

            valid = (
                8 <= width <= 65
                and length >= 55
                and length / max(width, 1) >= 1.65
                and inclination <= 25
            )

            if valid:

                component = replace(
                    component,
                    accepted=True,
                    reasons=()
                )

            updated.append(component)

        return tuple(updated)
