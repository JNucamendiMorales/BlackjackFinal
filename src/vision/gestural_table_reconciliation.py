"""Reconciliacion de jugadores para BlackJack V3."""

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from math import isfinite, dist

from src.blackjack.game_engine import GameEngine
from src.vision.vision_adapter import VisionFrame
from src.vision.temporal_card_tracker import TrackerResult

from src.vision.automatic_card_gate import (
    AutomaticCardGate,
    AutomaticCardEvidence,
)


class ReconciliationStatus(str, Enum):

    RECONCILED = "RECONCILED"
    WAITING = "WAITING"
    MISMATCH = "MISMATCH"
    NEW_CARD_READY = "NEW_CARD_READY"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True, slots=True)
class TableReconciliationResult:

    status: ReconciliationStatus

    frame_id: int

    timestamp: float

    context: tuple

    official: tuple

    observed: tuple

    missing: tuple

    unexpected: tuple

    duplicates: tuple

    pending: tuple

    new_card: AutomaticCardEvidence | None

    reason: str

    @property
    def reconciled(self):

        return (
            self.status
            == ReconciliationStatus.RECONCILED
        )

    @property
    def new_card_ready(self):

        return (
            self.status
            == ReconciliationStatus.NEW_CARD_READY
            and self.new_card is not None
        )


class AutomaticTableReconciliation:

    def __init__(self):

        self.gate = AutomaticCardGate()

        self._game = None

    def reset(self):

        self.gate.reset()

        self._game = None

    @staticmethod
    def official_cards(snapshot):

        return tuple(sorted(
            (zone, label)
            for zone, hand
            in snapshot["players"].items()
            for label in hand["cards"]
        ))

    @classmethod
    def context_signature(cls, game):

        snapshot = game.public_snapshot()

        return (
            snapshot["round_number"],
            snapshot["state"],
            snapshot["active_player"],
            snapshot["expected_recipient"],
            snapshot["expected_card_number"],
            snapshot["deck"]["remaining_count"],
            tuple(sorted(game.public_unknown_cards)),
            cls.official_cards(snapshot),
        )

    def update(
        self,
        game,
        visual,
        tracker_result,
        *,
        now,
        blocked=False
    ):

        if not isinstance(game, GameEngine):

            self.reset()

            raise ValueError("GameEngine requerido.")

        if not isinstance(visual, VisionFrame):

            self.reset()

            raise ValueError("VisionFrame requerido.")

        if not isinstance(
            tracker_result,
            TrackerResult
        ):

            self.reset()

            raise ValueError("TrackerResult requerido.")

        if self._game is not game:

            self.gate.reset()

            self._game = game

        snapshot = game.public_snapshot()

        context = self.context_signature(game)

        official = self.official_cards(snapshot)

        expected = Counter(official)

        observed = ()
        missing = ()
        unexpected = ()
        duplicates = ()
        pending = ()

        def finish(status, reason, new_card=None):

            return TableReconciliationResult(
                status=status,
                frame_id=visual.frame_id,
                timestamp=visual.timestamp,
                context=context,
                official=official,
                observed=observed,
                missing=missing,
                unexpected=unexpected,
                duplicates=duplicates,
                pending=pending,
                new_card=new_card,
                reason=reason,
            )

        if type(blocked) is not bool or blocked:

            self.gate.clear_evidence()

            return finish(
                ReconciliationStatus.BLOCKED,
                "Sesion bloqueada o en recuperacion"
            )

        # Esta etapa solamente autoriza el contexto
        # de jugadores. El dealer se integra despues.

        if snapshot["state"] not in (
            "PLAYER_TURN",
            "PLAYER_WAIT_CARD",
        ):

            self.gate.clear_evidence()

            return finish(
                ReconciliationStatus.BLOCKED,
                "Estado fuera del contexto de jugadores"
            )

        zones = frozenset(
            snapshot["players"]
        )

        # No aceptar regiones faltantes, adicionales
        # ni observaciones del dealer en esta etapa.

        if (
            frozenset(visual.processed_zones) != zones
            or len(visual.processed_zones) != len(zones)
            or any(
                obs.zone not in zones
                for obs in visual.observations
            )
        ):

            self.gate.clear_evidence()

            return finish(
                ReconciliationStatus.BLOCKED,
                "Regiones visuales incorrectas"
            )

        if (
            visual.frame_id != tracker_result.frame_id
            or visual.timestamp != tracker_result.timestamp
            or isinstance(now, bool)
            or not isinstance(now, (int, float))
            or not isfinite(now)
            or now < visual.timestamp
            or now - visual.timestamp
            > self.gate.config.max_candidate_age
        ):

            self.gate.clear_evidence()

            return finish(
                ReconciliationStatus.BLOCKED,
                "Evidencia antigua o inconsistente"
            )

        if any(
            obs.frame_id != visual.frame_id
            or obs.timestamp != visual.timestamp
            for obs in visual.observations
        ):

            self.gate.clear_evidence()

            return finish(
                ReconciliationStatus.BLOCKED,
                "Observaciones de otro fotograma"
            )

        automatic = self.gate.update(
            visual,
            tracker_result,
            context=context,
            allowed_zones=zones,
            now=now,
        )

        # Incluir todas las observaciones actuales,
        # incluso las de baja confianza.

        observed = tuple(sorted(
            (obs.zone, obs.label)
            for obs in visual.observations
        ))

        current = Counter(observed)

        missing = tuple(sorted(
            (expected - current).elements()
        ))

        unexpected = tuple(sorted(
            (current - expected).elements()
        ))

        label_counts = Counter(
            label for _, label in observed
        )

        duplicates = tuple(sorted(
            label
            for label, count in label_counts.items()
            if count > 1
        ))

        # Una identidad oficial ya completo su validacion
        # inicial. Exigir evidencia actual del tracker,
        # pero no repetir otros tres segundos.
        #
        # Una identidad nueva conserva la validacion
        # temporal completa de AutomaticCardGate.

        official_set = set(official)

        ready = {
            (item.zone, item.label): item
            for item in automatic.evidence
            if (
                item.ready
                or (item.zone, item.label) in official_set
            )
        }

        pending = tuple(sorted(
            set(observed) - set(ready)
        ))

        if duplicates:

            return finish(
                ReconciliationStatus.MISMATCH,
                "Identidades visuales duplicadas"
            )

        # Comprobar separacion entre detecciones
        # dentro de una misma region.

        observations = visual.observations

        for i, first in enumerate(observations):

            for second in observations[i + 1:]:

                if (
                    first.zone == second.zone
                    and dist(
                        first.corner,
                        second.corner
                    ) <= 15.0
                ):

                    return finish(
                        ReconciliationStatus.MISMATCH,
                        "Posiciones visuales ambiguas"
                    )

        # --------------------------------------------------
        # TURNO DE DECISION
        # --------------------------------------------------

        if snapshot["state"] == "PLAYER_TURN":

            if unexpected:

                return finish(
                    ReconciliationStatus.MISMATCH,
                    "Cartas inesperadas durante decision"
                )

            if missing:

                return finish(
                    ReconciliationStatus.WAITING,
                    "Cartas oficiales temporalmente ausentes"
                )

            if pending or set(ready) != set(official):

                return finish(
                    ReconciliationStatus.WAITING,
                    "Esperando evidencia visual suficiente"
                )

            return finish(
                ReconciliationStatus.RECONCILED,
                "Manos oficiales reconciliadas"
            )

        # --------------------------------------------------
        # ESPERANDO CARTA ADICIONAL
        # --------------------------------------------------

        recipient = snapshot["expected_recipient"]

        number = snapshot["expected_card_number"]

        if (
            recipient not in zones
            or recipient != snapshot["active_player"]
            or number != len(
                snapshot["players"][recipient]["cards"]
            ) + 1
            or snapshot["expected_hidden"]
        ):

            return finish(
                ReconciliationStatus.BLOCKED,
                "Solicitud de carta inconsistente"
            )

        if len(unexpected) > 1:

            return finish(
                ReconciliationStatus.MISMATCH,
                "Mas de una carta adicional"
            )

        if unexpected:

            zone, label = unexpected[0]

            if zone != recipient:

                return finish(
                    ReconciliationStatus.MISMATCH,
                    "Carta adicional en jugador incorrecto"
                )

            if label not in game.public_unknown_cards:

                return finish(
                    ReconciliationStatus.MISMATCH,
                    "Carta adicional previamente utilizada"
                )

        if missing:

            return finish(
                ReconciliationStatus.WAITING,
                "Faltan cartas oficiales"
            )

        if not unexpected:

            return finish(
                ReconciliationStatus.WAITING,
                "Esperando carta adicional solicitada"
            )

        if pending or set(ready) != set(observed):

            return finish(
                ReconciliationStatus.WAITING,
                "Esperando estabilidad de la mesa"
            )

        item = ready[unexpected[0]]

        return finish(
            ReconciliationStatus.NEW_CARD_READY,
            "Carta adicional visualmente autorizable",
            new_card=item,
        )
