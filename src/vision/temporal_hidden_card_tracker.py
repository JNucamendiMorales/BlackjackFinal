"""Estabilidad temporal de presencia de carta oculta.

No identifica cartas ni ejecuta eventos oficiales.
"""

from dataclasses import dataclass
from enum import Enum
from math import isfinite, dist

from src.vision.hidden_card_detector import (
    HiddenCardResult,
    HiddenCardStatus,
    HiddenCardGeometry,
)


class HiddenTemporalState(str, Enum):

    INACTIVE = "INACTIVE"
    WAITING = "WAITING"
    TRACKING = "TRACKING"
    READY = "READY"


@dataclass(frozen=True, slots=True)
class HiddenTemporalConfig:

    required_seconds: float = 3.0

    max_frame_gap: float = 0.25

    max_candidate_age: float = 0.50

    max_center_distance: float = 15.0

    max_area_change: float = 0.15

    min_texture: float = 0.25

    def __post_init__(self):

        for name in (
            "required_seconds",
            "max_frame_gap",
            "max_candidate_age",
            "max_center_distance",
            "max_area_change",
            "min_texture",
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

        if self.required_seconds < 3.0:

            raise ValueError(
                "Duracion inferior a tres segundos."
            )

        if self.max_frame_gap > 0.25:

            raise ValueError(
                "Intervalo entre fotogramas excesivo."
            )

        if self.max_candidate_age > 0.50:

            raise ValueError(
                "Antiguedad maxima excesiva."
            )

        if self.max_center_distance > 15.0:

            raise ValueError(
                "Desplazamiento permitido excesivo."
            )

        if self.max_area_change > 0.15:

            raise ValueError(
                "Cambio geometrico permitido excesivo."
            )

        if not 0.25 <= self.min_texture <= 1.0:

            raise ValueError(
                "Densidad minima invalida."
            )


@dataclass(frozen=True, slots=True)
class HiddenTemporalResult:

    state: HiddenTemporalState

    context: tuple | None

    frame_id: int

    timestamp: float

    elapsed: float

    required_seconds: float

    progress: float

    frames: int

    minimum_texture: float | None

    newly_ready: bool

    reason: str

    @property
    def ready(self):

        return self.state == HiddenTemporalState.READY


class TemporalHiddenCardTracker:

    def __init__(self, config=None):

        if config is None:

            config = HiddenTemporalConfig()

        if not isinstance(config, HiddenTemporalConfig):

            raise ValueError(
                "HiddenTemporalConfig requerida."
            )

        self.config = config

        self.reset()

    def reset(self):

        self.context = None

        self.last_frame_id = None

        self.last_timestamp = None

        self.clear_evidence()

        self.state = HiddenTemporalState.INACTIVE

    def clear_evidence(self):

        self.started_at = None

        self.anchor_center = None

        self.anchor_area = None

        self.minimum_texture = None

        self.frames = 0

        self.elapsed = 0.0

        self.state = HiddenTemporalState.WAITING

    @staticmethod
    def valid_number(value):

        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and isfinite(value)
        )

    @classmethod
    def valid_context(cls, context):

        if not isinstance(context, tuple):

            return False

        if not context:

            return False

        return all(
            type(value) in (str, int, bool, type(None))
            or (
                isinstance(value, tuple)
                and cls.valid_context(value)
            )
            for value in context
        )

    def make_result(
        self,
        frame_id,
        timestamp,
        reason,
        newly_ready=False
    ):

        return HiddenTemporalResult(
            state=self.state,
            context=self.context,
            frame_id=frame_id,
            timestamp=timestamp,
            elapsed=self.elapsed,
            required_seconds=self.config.required_seconds,
            progress=min(
                1.0,
                self.elapsed / self.config.required_seconds
            ),
            frames=self.frames,
            minimum_texture=self.minimum_texture,
            newly_ready=newly_ready,
            reason=reason,
        )

    def valid_detection(self, detection):

        if not isinstance(detection, HiddenCardResult):

            return False

        if (
            detection.status != HiddenCardStatus.PRESENT
            or detection.object_count != 1
            or detection.candidate_count != 1
        ):

            return False

        if (
            not self.valid_number(detection.texture)
            or not self.config.min_texture
            <= detection.texture <= 1.0
        ):

            return False

        geometry = detection.geometry

        if not isinstance(geometry, HiddenCardGeometry):

            return False

        if (
            not isinstance(geometry.center, tuple)
            or len(geometry.center) != 2
            or not all(
                self.valid_number(value)
                and value >= 0
                for value in geometry.center
            )
        ):

            return False

        if (
            not self.valid_number(geometry.area)
            or not 12000.0 <= geometry.area <= 55000.0
        ):

            return False

        if not all(
            self.valid_number(value)
            for value in (
                geometry.width,
                geometry.height,
                geometry.ratio,
                geometry.fill,
            )
        ):

            return False

        if not (
            100.0 <= geometry.width <= 210.0
            and 150.0 <= geometry.height <= 280.0
            and 1.10 <= geometry.ratio <= 2.10
            and 0.80 <= geometry.fill <= 1.0
        ):

            return False

        return True

    def start_tracking(self, detection, timestamp):

        self.clear_evidence()

        self.started_at = timestamp

        self.anchor_center = detection.geometry.center

        self.anchor_area = detection.geometry.area

        self.minimum_texture = detection.texture

        self.frames = 1

        self.state = HiddenTemporalState.TRACKING

    def update(
        self,
        detection,
        *,
        frame_id,
        timestamp,
        context,
        now,
        authorized=True
    ):

        if (
            type(frame_id) is not int
            or frame_id < 0
            or not self.valid_number(timestamp)
            or timestamp < 0
            or not self.valid_number(now)
            or now < timestamp
            or now - timestamp
            > self.config.max_candidate_age
        ):

            self.clear_evidence()

            return self.make_result(
                frame_id,
                timestamp,
                "Fotograma o tiempo invalido"
            )

        if (
            self.last_frame_id is not None
            and (
                frame_id <= self.last_frame_id
                or timestamp <= self.last_timestamp
            )
        ):

            self.clear_evidence()

            return self.make_result(
                frame_id,
                timestamp,
                "Fotograma repetido o fuera de orden"
            )

        discontinuity = (
            self.last_frame_id is not None
            and (
                frame_id != self.last_frame_id + 1
                or timestamp - self.last_timestamp
                > self.config.max_frame_gap
            )
        )

        self.last_frame_id = frame_id

        self.last_timestamp = timestamp

        if authorized is not True:

            self.clear_evidence()

            self.context = None

            self.state = HiddenTemporalState.INACTIVE

            return self.make_result(
                frame_id,
                timestamp,
                "Contexto no autorizado"
            )

        if not self.valid_context(context):

            self.clear_evidence()

            self.context = None

            self.state = HiddenTemporalState.INACTIVE

            return self.make_result(
                frame_id,
                timestamp,
                "Contexto invalido"
            )

        if context != self.context:

            self.clear_evidence()

            self.context = context

        if discontinuity:

            self.clear_evidence()

        if not self.valid_detection(detection):

            self.clear_evidence()

            return self.make_result(
                frame_id,
                timestamp,
                "Carta oculta sin evidencia valida"
            )

        if self.started_at is None:

            self.start_tracking(
                detection,
                timestamp
            )

            return self.make_result(
                frame_id,
                timestamp,
                "Inicio de estabilidad"
            )

        movement = dist(
            self.anchor_center,
            detection.geometry.center
        )

        area_change = (
            abs(
                detection.geometry.area
                - self.anchor_area
            )
            / self.anchor_area
        )

        if (
            movement > self.config.max_center_distance
            or area_change > self.config.max_area_change
        ):

            self.start_tracking(
                detection,
                timestamp
            )

            return self.make_result(
                frame_id,
                timestamp,
                "Geometria desplazada; reinicio"
            )

        previously_ready = (
            self.state == HiddenTemporalState.READY
        )

        self.frames += 1

        self.minimum_texture = min(
            self.minimum_texture,
            detection.texture
        )

        elapsed = (
            timestamp - self.started_at
        )

        self.elapsed = min(
            elapsed,
            self.config.required_seconds
        )

        if elapsed >= self.config.required_seconds:

            self.state = HiddenTemporalState.READY

            return self.make_result(
                frame_id,
                timestamp,
                "Carta oculta estable",
                newly_ready=not previously_ready
            )

        self.state = HiddenTemporalState.TRACKING

        return self.make_result(
            frame_id,
            timestamp,
            "Validando estabilidad"
        )
