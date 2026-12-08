"""Coordinador transaccional del reparto automatico V3.

La carta oculta se valida exclusivamente por presencia.
No se identifica su valor ni su palo.
"""

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from time import monotonic

import numpy as np

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState

from src.vision.dealer_visibility import DealerVisibility
from src.vision.vision_adapter import VisionFrame
from src.vision.temporal_card_tracker import TrackerResult

from src.vision.automatic_initial_deal import (
    AutomaticInitialDeal,
    PublicDealResult,
    PublicDealStatus,
)

from src.vision.hidden_card_detector import (
    HiddenCardDetector,
)

from src.vision.temporal_hidden_card_tracker import (
    TemporalHiddenCardTracker,
    HiddenTemporalResult,
)

from src.interface.initial_deal_controller import (
    InitialDealController,
    InitialDealResult,
)

from src.interface.round_history_bridge import (
    RoundHistoryBridge,
)

from src.interface.round_event_history import (
    RoundEventHistory,
)


class AutomaticDealState(str, Enum):

    INACTIVE = "INACTIVE"
    WAITING = "WAITING"
    BLOCKED = "BLOCKED"
    REGISTERED = "REGISTERED"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class AutomaticDealResult:

    state: AutomaticDealState

    frame_id: int

    timestamp: float

    public: PublicDealResult | None

    hidden: HiddenTemporalResult | None

    transaction: InitialDealResult | None

    history: RoundEventHistory | None

    reason: str

    @property
    def registered(self):

        return (
            self.state == AutomaticDealState.REGISTERED
            and self.transaction is not None
            and self.history is not None
        )

    @property
    def game(self):

        if not self.registered:
            return None

        return self.transaction.game


class AutomaticInitialDealController:

    def __init__(self, visibility, *, clock=None):

        if not isinstance(visibility, DealerVisibility):

            raise ValueError(
                "DealerVisibility requerida."
            )

        if clock is not None and not callable(clock):

            raise ValueError(
                "Reloj de validacion invalido."
            )

        self._clock = (
            monotonic
            if clock is None
            else clock
        )

        self.visibility = visibility

        dealer = visibility.vision_config.zone(
            "DEALER"
        )

        self.hidden_bounds = (
            visibility.visible_bounds[2],
            dealer.y1,
            dealer.x2,
            dealer.y2,
        )

        x1, y1, x2, y2 = self.hidden_bounds

        if not (
            0 <= x1 < x2
            and 0 <= y1 < y2
        ):

            raise ValueError(
                "Region oculta invalida."
            )

        self.public_validator = AutomaticInitialDeal(
            visibility
        )

        self.hidden_detector = HiddenCardDetector()

        self.hidden_tracker = TemporalHiddenCardTracker()

        self.initial_controller = InitialDealController(
            self.public_validator.context
        )

        self.history_bridge = RoundHistoryBridge()

        self._game = None

        self._signature = None

        self._last_frame_id = None

        self._last_timestamp = None

        self._committed_game = None

        self._committed_signature = None

        self._fatal_error = None

    def clear_evidence(self):

        self.public_validator.reset()

        self.hidden_tracker.reset()

    def reset(self):

        # No elimina un registro ya emitido
        # ni desbloquea un fallo transaccional.

        self.clear_evidence()

    @staticmethod
    def valid_number(value):

        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and isfinite(value)
        )

    @staticmethod
    def fingerprint(game):

        return (
            game.public_snapshot(),
            game.public_unknown_cards,
        )

    def update(
        self,
        game,
        frame,
        visual,
        tracker_result,
        *,
        now,
        blocked=False
    ):

        public = None

        hidden = None

        frame_id = getattr(
            visual,
            "frame_id",
            -1
        )

        timestamp = getattr(
            visual,
            "timestamp",
            0.0
        )

        def finish(
            state,
            reason,
            transaction=None,
            history=None
        ):

            return AutomaticDealResult(
                state=state,
                frame_id=frame_id,
                timestamp=timestamp,
                public=public,
                hidden=hidden,
                transaction=transaction,
                history=history,
                reason=reason,
            )

        def reject(state, reason):

            self.clear_evidence()

            return finish(
                state,
                reason
            )

        if self._fatal_error is not None:

            return reject(
                AutomaticDealState.ERROR,
                self._fatal_error
            )

        if not isinstance(game, GameEngine):

            return reject(
                AutomaticDealState.BLOCKED,
                "GameEngine invalido"
            )

        signature = self.public_validator.signature(
            game
        )

        if (
            game is self._committed_game
            and signature == self._committed_signature
        ):

            return reject(
                AutomaticDealState.BLOCKED,
                "Reparto ya emitido para este motor"
            )

        if (
            game.state != GameState.INITIAL_DEAL
            or not 1 <= game.player_count <= 3
        ):

            return reject(
                AutomaticDealState.INACTIVE,
                "Fuera del reparto inicial"
            )

        if game.deal_progress != 0:

            return reject(
                AutomaticDealState.BLOCKED,
                "Reparto oficial parcialmente iniciado"
            )

        if (
            self._game is not game
            or self._signature != signature
        ):

            self.clear_evidence()

            self._game = game

            self._signature = signature

            self._last_frame_id = None

            self._last_timestamp = None

        if type(blocked) is not bool or blocked:

            return reject(
                AutomaticDealState.BLOCKED,
                "Sesion bloqueada"
            )

        if not isinstance(visual, VisionFrame):

            return reject(
                AutomaticDealState.BLOCKED,
                "VisionFrame invalido"
            )

        if not isinstance(tracker_result, TrackerResult):

            return reject(
                AutomaticDealState.BLOCKED,
                "TrackerResult invalido"
            )

        if (
            type(frame_id) is not int
            or frame_id < 0
            or not self.valid_number(timestamp)
            or timestamp < 0
            or not self.valid_number(now)
            or now < timestamp
            or now - timestamp > 0.50
        ):

            return reject(
                AutomaticDealState.BLOCKED,
                "Fotograma o tiempo invalido"
            )

        if (
            tracker_result.frame_id != frame_id
            or tracker_result.timestamp != timestamp
        ):

            return reject(
                AutomaticDealState.BLOCKED,
                "Evidencias de fotogramas diferentes"
            )

        if self._last_frame_id is not None:

            if (
                frame_id <= self._last_frame_id
                or timestamp <= self._last_timestamp
            ):

                return reject(
                    AutomaticDealState.BLOCKED,
                    "Fotograma repetido o fuera de orden"
                )

            if (
                frame_id != self._last_frame_id + 1
                or timestamp - self._last_timestamp > 0.25
            ):

                self.clear_evidence()

        self._last_frame_id = frame_id

        self._last_timestamp = timestamp

        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.shape != (720, 1280, 3)
        ):

            return reject(
                AutomaticDealState.BLOCKED,
                "Imagen BGR incompatible con calibracion HD"
            )

        hx1, hy1, hx2, hy2 = self.hidden_bounds

        if (
            hx2 > frame.shape[1]
            or hy2 > frame.shape[0]
        ):

            return reject(
                AutomaticDealState.BLOCKED,
                "Region oculta fuera de imagen"
            )

        before = self.fingerprint(game)

        try:

            public = self.public_validator.update(
                game,
                visual,
                tracker_result,
                now=now,
                blocked=False,
            )

            if public.status == PublicDealStatus.BLOCKED:

                return reject(
                    AutomaticDealState.BLOCKED,
                    public.reason
                )

            roi = frame[
                hy1:hy2,
                hx1:hx2
            ]

            detection = self.hidden_detector.detect(
                roi
            )

            hidden = self.hidden_tracker.update(
                detection,
                frame_id=frame_id,
                timestamp=timestamp,
                context=signature,
                now=now,
                authorized=True,
            )

            if self.fingerprint(game) != before:

                raise RuntimeError(
                    "Motor modificado durante validacion"
                )

            if public.status == PublicDealStatus.MISMATCH:

                return finish(
                    AutomaticDealState.BLOCKED,
                    public.reason
                )

            if not public.ready or not hidden.ready:

                return finish(
                    AutomaticDealState.WAITING,
                    "Esperando validacion simultanea"
                )

            if (
                public.context != signature
                or hidden.context != signature
                or public.frame_id != frame_id
                or hidden.frame_id != frame_id
                or public.timestamp != timestamp
                or hidden.timestamp != timestamp
                or hidden.elapsed < 3.0
                or hidden.minimum_texture is None
                or hidden.minimum_texture < 0.25
                or not detection.present
            ):

                return reject(
                    AutomaticDealState.BLOCKED,
                    "Evidencias simultaneas inconsistentes"
                )

            if (
                self.public_validator.signature(game)
                != signature
            ):

                return reject(
                    AutomaticDealState.BLOCKED,
                    "Contexto oficial modificado"
                )

            # Registro sobre copia independiente.

            transaction = (
                self.initial_controller.register_initial_deal(
                    game,
                    visual,
                    tracker_result,
                    hidden_confirmed=True,
                    now=now,
                )
            )

            actual_hands = tuple(
                (
                    zone,
                    tuple(card.label for card in cards)
                )
                for zone, cards
                in transaction.plan.player_hands
            )

            if actual_hands != public.player_hands:

                raise RuntimeError(
                    "Manos registradas inconsistentes"
                )

            if (
                transaction.plan.dealer_visible.label
                != public.dealer_visible
            ):

                raise RuntimeError(
                    "Dealer visible inconsistente"
                )

            # Construccion local del historial.

            history = self.history_bridge.record_initial_deal(
                game,
                transaction
            )

            self.history_bridge.verify_current(
                transaction.game,
                history
            )

            if self.fingerprint(game) != before:

                raise RuntimeError(
                    "Motor original modificado"
                )

            # Comprobacion final antes de publicar.
            #
            # Una transaccion caducada no debe marcar
            # la ronda como registrada.

            completed_at = self._clock()

            if (
                not self.valid_number(completed_at)
                or completed_at < now
                or completed_at < timestamp
            ):

                raise RuntimeError(
                    "Reloj final inconsistente"
                )

            if completed_at - timestamp > 0.50:

                return reject(
                    AutomaticDealState.BLOCKED,
                    "Evidencia caducada antes de publicar"
                )

            self._committed_game = game

            self._committed_signature = signature

            self.clear_evidence()

            return finish(
                AutomaticDealState.REGISTERED,
                "Reparto e historial validados",
                transaction=transaction,
                history=history,
            )

        except Exception as error:

            self._fatal_error = (
                f"Fallo de integracion: "
                f"{type(error).__name__}: {error}"
            )

            self.clear_evidence()

            return finish(
                AutomaticDealState.ERROR,
                self._fatal_error
            )
