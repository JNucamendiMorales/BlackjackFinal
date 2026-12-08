"""Validacion visual automatica exclusiva de BlackJack V3."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite

from src.vision.vision_observation import VALID_ZONES
from src.vision.vision_adapter import VisionFrame

from src.vision.temporal_card_tracker import (
    TrackerResult,
    StableCardCandidate,
)


@dataclass(frozen=True, slots=True)
class AutomaticCardConfig:

    min_confidence: float = 0.85
    required_seconds: float = 3.0
    max_frame_gap: float = 0.25
    max_candidate_age: float = 0.50

    def __post_init__(self):

        for name in (
            "min_confidence",
            "required_seconds",
            "max_frame_gap",
            "max_candidate_age",
        ):

            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"Configuracion invalida: {name}"
                )

        if not 0.85 <= self.min_confidence < 1.0:
            raise ValueError("Confianza invalida.")

        if self.required_seconds < 3.0:
            raise ValueError("Duracion insuficiente.")

        if self.max_frame_gap > 0.25:
            raise ValueError("Intervalo excesivo.")

        if self.max_candidate_age > 0.50:
            raise ValueError("Antiguedad excesiva.")


@dataclass(frozen=True, slots=True)
class AutomaticCardEvidence:

    candidate: StableCardCandidate

    started_at: float

    elapsed: float

    progress: float

    minimum_confidence: float

    frames: int

    ready: bool

    @property
    def track_id(self):
        return self.candidate.track_id

    @property
    def zone(self):
        return self.candidate.zone

    @property
    def label(self):
        return self.candidate.label


@dataclass(frozen=True, slots=True)
class AutomaticCardResult:

    frame_id: int

    timestamp: float

    evidence: tuple[AutomaticCardEvidence, ...]

    reason: str

    @property
    def ready(self):

        return tuple(
            item
            for item in self.evidence
            if item.ready
        )

    def ready_for(self, zone):

        return tuple(
            item
            for item in self.ready
            if item.zone == zone
        )


class AutomaticCardGate:

    def __init__(self, config=None):

        self.config = (
            AutomaticCardConfig()
            if config is None
            else config
        )

        if not isinstance(
            self.config,
            AutomaticCardConfig
        ):
            raise ValueError("Configuracion invalida.")

        self.reset()

    def reset(self):

        self._evidence = {}

        self._context = None

        self._last_frame_id = None

        self._last_timestamp = None

    def clear_evidence(self):

        self._evidence.clear()

    def _empty(self, visual, reason):

        self.clear_evidence()

        return AutomaticCardResult(
            frame_id=visual.frame_id,
            timestamp=visual.timestamp,
            evidence=(),
            reason=reason,
        )

    def update(
        self,
        visual,
        tracker_result,
        *,
        context,
        allowed_zones,
        now
    ):

        if not isinstance(visual, VisionFrame):

            self.reset()

            raise ValueError("VisionFrame requerido.")

        if not isinstance(tracker_result, TrackerResult):

            self.reset()

            raise ValueError("TrackerResult requerido.")

        if not isinstance(context, tuple) or not context:

            return self._empty(
                visual,
                "Contexto invalido"
            )

        if not isinstance(
            allowed_zones,
            (tuple, list, set, frozenset)
        ):

            return self._empty(
                visual,
                "Zonas autorizadas invalidas"
            )

        if any(
            zone not in VALID_ZONES
            for zone in allowed_zones
        ):

            return self._empty(
                visual,
                "Zona autorizada invalida"
            )

        zones = frozenset(allowed_zones)

        if not zones:

            return self._empty(
                visual,
                "No existen zonas autorizadas"
            )

        signature = (
            context,
            zones,
            frozenset(visual.processed_zones),
        )

        if signature != self._context:

            self.clear_evidence()

            self._context = signature

        frame_id = visual.frame_id

        timestamp = visual.timestamp

        if (
            type(frame_id) is not int
            or frame_id < 0
            or isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not isfinite(timestamp)
            or timestamp < 0
        ):

            return self._empty(
                visual,
                "Fotograma invalido"
            )

        if (
            isinstance(now, bool)
            or not isinstance(now, (int, float))
            or not isfinite(now)
            or now < timestamp
            or now - timestamp
            > self.config.max_candidate_age
        ):

            return self._empty(
                visual,
                "Evidencia antigua o tiempo invalido"
            )

        if (
            tracker_result.frame_id != frame_id
            or tracker_result.timestamp != timestamp
        ):

            return self._empty(
                visual,
                "Fotogramas inconsistentes"
            )

        if self._last_frame_id is not None:

            if (
                frame_id <= self._last_frame_id
                or timestamp <= self._last_timestamp
            ):

                return self._empty(
                    visual,
                    "Fotograma repetido o atrasado"
                )

            if (
                frame_id != self._last_frame_id + 1
                or timestamp - self._last_timestamp
                > self.config.max_frame_gap
            ):

                self.clear_evidence()

        self._last_frame_id = frame_id

        self._last_timestamp = timestamp

        zones = zones.intersection(
            visual.processed_zones
        )

        # Duplicados entre todas las zonas procesadas.

        label_counts = Counter(
            observation.label
            for observation in visual.observations
        )

        track_counts = Counter(
            track.track_id
            for track in tracker_result.tracks
        )

        next_evidence = {}

        for track in tracker_result.tracks:

            candidate = track.candidate

            if (
                candidate is None
                or track.zone not in zones
                or track.missing_frames != 0
                or track_counts[track.track_id] != 1
            ):

                continue

            if (
                candidate.track_id != track.track_id
                or candidate.zone != track.zone
                or candidate.frame_id != frame_id
                or candidate.timestamp != timestamp
                or candidate.corner != track.corner
                or candidate.label != track.latest_label
                or candidate.current_confidence
                != track.latest_confidence
            ):

                continue

            if label_counts[candidate.label] != 1:

                continue

            # Comprobar la observacion CNN actual.
            # No confiar solamente en el promedio.

            matches = tuple(
                observation
                for observation in visual.observations
                if (
                    observation.zone == candidate.zone
                    and observation.label == candidate.label
                    and observation.corner == candidate.corner
                    and observation.frame_id == frame_id
                    and observation.timestamp == timestamp
                    and observation.confidence
                    == candidate.current_confidence
                )
            )

            if len(matches) != 1:

                continue

            confidence = matches[0].confidence

            # Umbral inclusivo: 85.00% es valido.

            if not (
                self.config.min_confidence
                <= confidence <= 1.0
                and self.config.min_confidence
                <= candidate.mean_confidence <= 1.0
                and matches[0].margin >= 0.15
            ):

                continue

            key = (
                track.track_id,
                candidate.zone,
                candidate.label,
            )

            previous = self._evidence.get(key)

            if previous is None:

                started_at = timestamp

                minimum_confidence = confidence

                frames = 1

            else:

                started_at = previous.started_at

                minimum_confidence = min(
                    previous.minimum_confidence,
                    confidence,
                )

                frames = previous.frames + 1

            elapsed = timestamp - started_at

            # Duracion inclusiva: 3.00 segundos.

            ready = (
                elapsed >= self.config.required_seconds
            )

            next_evidence[key] = AutomaticCardEvidence(
                candidate=candidate,
                started_at=started_at,
                elapsed=elapsed,
                progress=min(
                    1.0,
                    elapsed / self.config.required_seconds
                ),
                minimum_confidence=minimum_confidence,
                frames=frames,
                ready=ready,
            )

        # Las cartas ausentes pierden evidencia visual,
        # pero este modulo no modifica el estado oficial.
        #
        # Tampoco se dejan de evaluar cartas listas.

        self._evidence = next_evidence

        return AutomaticCardResult(
            frame_id=frame_id,
            timestamp=timestamp,
            evidence=tuple(
                next_evidence[key]
                for key in sorted(next_evidence)
            ),
            reason="Evidencia visual actualizada",
        )
