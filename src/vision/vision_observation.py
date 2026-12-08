"""Contratos de observaciones visuales para GAME-09."""

from dataclasses import dataclass
from math import isfinite

from src.blackjack.cards import normalize_card


VALID_ZONES = (
    "PLAYER_1",
    "PLAYER_2",
    "PLAYER_3",
    "DEALER",
)

MIN_CONFIDENCE = 0.80


def validate_probability(value, name):

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or not 0.0 <= value <= 1.0
    ):

        raise ValueError(
            f"{name} debe estar entre 0 y 1."
        )

    return float(value)


def validate_label(label):

    if not isinstance(label, str):

        raise ValueError("Identidad de carta invalida.")

    normalized = normalize_card(label)

    if normalized != label:

        raise ValueError(
            "La etiqueta debe utilizar el formato canonico."
        )

    return normalized


@dataclass(frozen=True, slots=True)
class CardAlternative:

    label: str
    confidence: float

    def __post_init__(self):

        validate_label(self.label)

        object.__setattr__(
            self,
            "confidence",
            validate_probability(
                self.confidence,
                "confidence",
            ),
        )


@dataclass(frozen=True, slots=True)
class CardObservation:
    """Deteccion visual individual, no registrada oficialmente."""

    frame_id: int
    timestamp: float
    zone: str
    label: str
    confidence: float
    margin: float
    corner: tuple[float, float]

    top_k: tuple[CardAlternative, ...] = ()

    def __post_init__(self):

        if (
            type(self.frame_id) is not int
            or self.frame_id < 0
        ):

            raise ValueError("frame_id invalido.")

        if (
            isinstance(self.timestamp, bool)
            or not isinstance(
                self.timestamp,
                (int, float),
            )
            or not isfinite(self.timestamp)
            or self.timestamp < 0
        ):

            raise ValueError("timestamp invalido.")

        if self.zone not in VALID_ZONES:

            raise ValueError("Zona invalida.")

        validate_label(self.label)

        confidence = validate_probability(
            self.confidence,
            "confidence",
        )

        margin = validate_probability(
            self.margin,
            "margin",
        )

        if margin > confidence + 1e-6:

            raise ValueError(
                "El margen no puede superar la confianza."
            )

        if (
            not isinstance(self.corner, tuple)
            or len(self.corner) != 2
        ):

            raise ValueError("Coordenadas invalidas.")

        for coordinate in self.corner:

            if (
                isinstance(coordinate, bool)
                or not isinstance(
                    coordinate,
                    (int, float),
                )
                or not isfinite(coordinate)
                or coordinate < 0
            ):

                raise ValueError(
                    "Coordenada fuera de rango."
                )

        if not isinstance(self.top_k, tuple):

            raise ValueError("top_k debe ser una tupla.")

        labels = set()

        previous = float("inf")

        total_confidence = 0.0

        for alternative in self.top_k:

            if not isinstance(
                alternative,
                CardAlternative,
            ):

                raise ValueError(
                    "Alternativa de clasificacion invalida."
                )

            if alternative.label in labels:

                raise ValueError(
                    "Alternativa duplicada."
                )

            if alternative.confidence > previous:

                raise ValueError(
                    "Alternativas fuera de orden."
                )

            labels.add(alternative.label)

            previous = alternative.confidence

            total_confidence += alternative.confidence

        if total_confidence > 1.0 + 1e-6:

            raise ValueError(
                "Confianzas alternativas inconsistentes."
            )

        if self.top_k:

            first = self.top_k[0]

            if first.label != self.label:

                raise ValueError(
                    "La primera alternativa no coincide."
                )

            if abs(
                first.confidence - confidence
            ) > 1e-6:

                raise ValueError(
                    "Confianza principal inconsistente."
                )

            if len(self.top_k) >= 2:

                expected_margin = (
                    first.confidence
                    - self.top_k[1].confidence
                )

                if abs(
                    expected_margin - margin
                ) > 1e-6:

                    raise ValueError(
                        "Margen de clasificacion inconsistente."
                    )

        object.__setattr__(
            self,
            "confidence",
            confidence,
        )

        object.__setattr__(
            self,
            "margin",
            margin,
        )

        object.__setattr__(
            self,
            "corner",
            tuple(float(x) for x in self.corner),
        )

        object.__setattr__(
            self,
            "timestamp",
            float(self.timestamp),
        )

    @property
    def passes_confidence(self) -> bool:
        """Indica si supera estrictamente el umbral visual."""

        return self.confidence > MIN_CONFIDENCE
