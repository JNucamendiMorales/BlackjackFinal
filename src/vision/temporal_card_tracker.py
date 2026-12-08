"""Seguimiento temporal de cartas para GAME-09."""

from collections import deque
from dataclasses import dataclass
from math import dist, isfinite
from statistics import mean

from src.vision.vision_observation import (
    CardObservation,
    MIN_CONFIDENCE,
    VALID_ZONES,
    validate_probability,
)
from src.vision.vision_adapter import VisionFrame


@dataclass(frozen=True, slots=True)
class TrackerConfig:

    window_size: int = 10
    min_matches: int = 8
    min_agreement: float = 0.80
    min_margin: float = 0.15
    max_distance: float = 15.0
    max_missing: int = 3
    max_frame_gap: float = 0.50

    def __post_init__(self):

        if (
            type(self.window_size) is not int
            or self.window_size < 1
        ):
            raise ValueError("window_size invalido.")

        if (
            type(self.min_matches) is not int
            or not 1 <= self.min_matches <= self.window_size
        ):
            raise ValueError("min_matches invalido.")

        if (
            type(self.max_missing) is not int
            or self.max_missing < 0
        ):
            raise ValueError("max_missing invalido.")

        for name in ("min_agreement", "min_margin"):

            value = validate_probability(
                getattr(self, name),
                name,
            )

            object.__setattr__(self, name, value)

        if self.min_agreement <= 0:
            raise ValueError("min_agreement debe ser positivo.")

        for name in ("max_distance", "max_frame_gap"):

            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} invalido.")

            object.__setattr__(
                self,
                name,
                float(value),
            )


@dataclass(frozen=True, slots=True)
class StableCardCandidate:

    track_id: int
    frame_id: int
    timestamp: float
    zone: str
    label: str
    corner: tuple[float, float]

    observations: int
    matching_observations: int
    agreement: float

    current_confidence: float
    mean_confidence: float
    mean_margin: float


@dataclass(frozen=True, slots=True)
class TrackSnapshot:

    track_id: int
    zone: str
    corner: tuple[float, float]

    missing_frames: int
    history_size: int

    latest_label: str | None
    latest_confidence: float | None

    candidate: StableCardCandidate | None

    @property
    def ready(self) -> bool:

        return self.candidate is not None


@dataclass(frozen=True, slots=True)
class TrackerResult:

    frame_id: int
    timestamp: float
    tracks: tuple[TrackSnapshot, ...]

    @property
    def candidates(self):

        return tuple(
            track.candidate
            for track in self.tracks
            if track.candidate is not None
        )

    def candidates_for(self, zone):

        return tuple(
            candidate
            for candidate in self.candidates
            if candidate.zone == zone
        )


@dataclass(slots=True)
class _Track:
    """Estado interno mutable, no expuesto al exterior."""

    track_id: int
    zone: str
    corner: tuple[float, float]
    history: deque
    missing_frames: int = 0


class TemporalCardTracker:
    """Asocia observaciones y evalua su estabilidad temporal."""

    def __init__(self, config=None):

        if config is None:
            config = TrackerConfig()

        if not isinstance(config, TrackerConfig):
            raise ValueError("Configuracion de tracker invalida.")

        self.config = config

        self._tracks = {}
        self._next_track_id = 1

        self._last_frame_id = None
        self._last_timestamp = None

    def reset(self):
        """Invalida evidencia sin reutilizar identificadores."""

        self._tracks.clear()

        self._last_frame_id = None
        self._last_timestamp = None

    def _validate_frame(self, frame):

        if not isinstance(frame, VisionFrame):
            raise ValueError("Se requiere un VisionFrame.")

        if (
            type(frame.frame_id) is not int
            or frame.frame_id < 0
        ):
            raise ValueError("frame_id invalido.")

        if (
            isinstance(frame.timestamp, bool)
            or not isinstance(frame.timestamp, (int, float))
            or not isfinite(frame.timestamp)
            or frame.timestamp < 0
        ):
            raise ValueError("timestamp invalido.")

        if not isinstance(frame.processed_zones, tuple):
            raise ValueError("processed_zones invalido.")

        for zone in frame.processed_zones:

            if zone not in VALID_ZONES:
                raise ValueError("Zona procesada invalida.")

        zones = set(frame.processed_zones)

        if len(zones) != len(frame.processed_zones):
            raise ValueError("Zonas procesadas duplicadas.")

        if not isinstance(frame.observations, tuple):
            raise ValueError("observations invalido.")

        for observation in frame.observations:

            if not isinstance(observation, CardObservation):
                raise ValueError("Observacion invalida.")

            if observation.zone not in zones:
                raise ValueError(
                    "Observacion de zona no procesada."
                )

            if observation.frame_id != frame.frame_id:
                raise ValueError(
                    "frame_id de observacion inconsistente."
                )

            if observation.timestamp != frame.timestamp:
                raise ValueError(
                    "timestamp de observacion inconsistente."
                )

        if (
            self._last_frame_id is not None
            and frame.frame_id <= self._last_frame_id
        ):
            raise ValueError(
                "Fotograma repetido o fuera de orden."
            )

        if (
            self._last_timestamp is not None
            and frame.timestamp <= self._last_timestamp
        ):
            raise ValueError(
                "El timestamp debe ser creciente."
            )

    def _has_gap(self, frame):

        if self._last_frame_id is None:
            return False

        frame_gap = (
            frame.frame_id != self._last_frame_id + 1
        )

        time_gap = (
            frame.timestamp - self._last_timestamp
            > self.config.max_frame_gap
        )

        return frame_gap or time_gap

    def _create_track(self, observation):

        track_id = self._next_track_id
        self._next_track_id += 1

        history = deque(
            [observation],
            maxlen=self.config.window_size,
        )

        self._tracks[track_id] = _Track(
            track_id=track_id,
            zone=observation.zone,
            corner=observation.corner,
            history=history,
        )

    def _associate(self, observations):
        """Asociacion uno a uno por distancia espacial."""

        possible = []

        for track_id, track in self._tracks.items():

            for index, observation in enumerate(observations):

                if observation.zone != track.zone:
                    continue

                distance = dist(
                    track.corner,
                    observation.corner,
                )

                if distance <= self.config.max_distance:

                    possible.append(
                        (distance, track_id, index)
                    )

        possible.sort()

        matched_tracks = set()
        matched_observations = set()

        for _, track_id, index in possible:

            if track_id in matched_tracks:
                continue

            if index in matched_observations:
                continue

            track = self._tracks[track_id]
            observation = observations[index]

            track.corner = observation.corner
            track.history.append(observation)
            track.missing_frames = 0

            matched_tracks.add(track_id)
            matched_observations.add(index)

        return matched_tracks, matched_observations

    def _evaluate(self, track, frame):

        if len(track.history) != self.config.window_size:
            return None

        latest = track.history[-1]

        if latest is None:
            return None

        if latest.frame_id != frame.frame_id:
            return None

        if not latest.passes_confidence:
            return None

        matches = tuple(
            observation
            for observation in track.history
            if (
                observation is not None
                and observation.label == latest.label
                and observation.passes_confidence
            )
        )

        count = len(matches)

        if count < self.config.min_matches:
            return None

        agreement = count / self.config.window_size

        if agreement < self.config.min_agreement:
            return None

        mean_confidence = mean(
            observation.confidence
            for observation in matches
        )

        if mean_confidence <= MIN_CONFIDENCE:
            return None

        mean_margin = mean(
            observation.margin
            for observation in matches
        )

        if mean_margin < self.config.min_margin:
            return None

        return StableCardCandidate(
            track_id=track.track_id,
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            zone=track.zone,
            label=latest.label,
            corner=latest.corner,

            observations=len(track.history),
            matching_observations=count,
            agreement=agreement,

            current_confidence=latest.confidence,
            mean_confidence=mean_confidence,
            mean_margin=mean_margin,
        )

    def _snapshot(self, track, frame):

        latest = track.history[-1]

        return TrackSnapshot(
            track_id=track.track_id,
            zone=track.zone,
            corner=track.corner,

            missing_frames=track.missing_frames,
            history_size=len(track.history),

            latest_label=(
                latest.label
                if latest is not None
                else None
            ),

            latest_confidence=(
                latest.confidence
                if latest is not None
                else None
            ),

            candidate=self._evaluate(track, frame),
        )

    def update(self, frame):
        """Procesa un fotograma y devuelve evidencia inmutable."""

        # Validar antes de modificar cualquier estado.
        self._validate_frame(frame)

        if self._has_gap(frame):
            self._tracks.clear()

        processed_zones = set(frame.processed_zones)

        # Las zonas excluidas pierden toda evidencia previa.
        for track_id in tuple(self._tracks):

            if self._tracks[track_id].zone not in processed_zones:

                del self._tracks[track_id]

        observations = frame.observations

        matched_tracks, matched_observations = (
            self._associate(observations)
        )

        # Registrar ausencias en tracks no asociados.
        for track_id in tuple(self._tracks):

            if track_id in matched_tracks:
                continue

            track = self._tracks[track_id]

            track.history.append(None)
            track.missing_frames += 1

            if track.missing_frames > self.config.max_missing:

                del self._tracks[track_id]

        # Las detecciones nuevas empiezan sin evidencia anterior.
        for index, observation in enumerate(observations):

            if index not in matched_observations:

                self._create_track(observation)

        self._last_frame_id = frame.frame_id
        self._last_timestamp = frame.timestamp

        snapshots = tuple(
            self._snapshot(track, frame)
            for _, track in sorted(self._tracks.items())
        )

        return TrackerResult(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            tracks=snapshots,
        )
