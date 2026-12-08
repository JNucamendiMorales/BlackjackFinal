"""Reconstruccion transaccional de rondas GAME-09."""

from dataclasses import dataclass
from enum import Enum

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent
from src.blackjack.cards import normalize_card

from src.interface.round_event_history import (
    RoundEventHistory,
)


class CardAuthority(str, Enum):

    """Fuente oficial de identidad de las cartas."""

    CNN_ONLY = "CNN_ONLY"

    NFC_PRIMARY = "NFC_PRIMARY"


@dataclass(frozen=True, slots=True)
class CardCorrection:

    """Identifica una sustitucion dentro del historial."""

    sequence: int

    recipient: str

    card_number: int

    old_label: str

    new_label: str

    def __post_init__(self):

        if (
            type(self.sequence) is not int
            or self.sequence < 1
        ):

            raise ValueError(
                "Secuencia de correccion invalida."
            )

        if self.recipient not in (
            "PLAYER_1",
            "PLAYER_2",
            "PLAYER_3",
            "DEALER",
        ):

            raise ValueError(
                "Destinatario invalido."
            )

        limit = (
            5 if self.recipient == "DEALER" else 4
        )

        if (
            type(self.card_number) is not int
            or not 1 <= self.card_number <= limit
        ):

            raise ValueError(
                "Numero de carta invalido."
            )

        old_label = normalize_card(self.old_label)

        new_label = normalize_card(self.new_label)

        if old_label == new_label:

            raise ValueError(
                "La correccion no cambia la identidad."
            )

        object.__setattr__(
            self,
            "old_label",
            old_label,
        )

        object.__setattr__(
            self,
            "new_label",
            new_label,
        )


@dataclass(frozen=True, slots=True)
class ReconstructionResult:

    """Propuesta independiente de motor e historial corregidos."""

    game: GameEngine

    history: RoundEventHistory

    correction: CardCorrection

    @property
    def snapshot(self):

        return self.game.public_snapshot()

    @property
    def remaining_count(self):

        return self.game.remaining_count

    @property
    def unknown_cards(self):

        return self.game.public_unknown_cards


class RoundReconstruction:

    """Reconstruye una ronda sin modificar el motor original."""

    def __init__(
        self,
        authority=CardAuthority.CNN_ONLY,
    ):

        if not isinstance(
            authority,
            CardAuthority,
        ):

            raise ValueError(
                "Fuente de autoridad invalida."
            )

        self._authority = authority

    @property
    def authority(self):

        return self._authority

    @staticmethod
    def _event_context(game, event):

        if event in (
            GameEvent.CARD_CONFIRMED,
            GameEvent.HIDDEN_CARD_RESERVED,
            GameEvent.HIDDEN_CARD_REVEALED,
        ):

            return (
                game.expected_recipient,
                game.expected_card_number,
            )

        if event in (
            GameEvent.HIT,
            GameEvent.STAND,
        ):

            return (
                game.active_player,
                None,
            )

        if event == GameEvent.CONTINUE:

            if game.state != GameState.DEALER_TURN:

                raise ValueError(
                    "Evaluacion historica incompatible."
                )

            return ("DEALER", None)

        raise ValueError(
            "Evento historico no soportado."
        )

    @staticmethod
    def _verify_target(
        history,
        correction,
    ):

        if not isinstance(
            correction,
            CardCorrection,
        ):

            raise ValueError(
                "Correccion invalida."
            )

        if correction.sequence > history.count:

            raise ValueError(
                "Evento de correccion inexistente."
            )

        record = history.records[
            correction.sequence - 1
        ]

        if record.sequence != correction.sequence:

            raise RuntimeError(
                "Secuencia historica inconsistente."
            )

        if record.event not in (
            GameEvent.CARD_CONFIRMED,
            GameEvent.HIDDEN_CARD_REVEALED,
        ):

            raise ValueError(
                "El evento no contiene una identidad publica."
            )

        if (
            record.recipient != correction.recipient
            or record.card_number != correction.card_number
            or record.payload != correction.old_label
        ):

            raise ValueError(
                "La correccion no coincide con el evento original."
            )

        return record

    @staticmethod
    def _verify_final(
        original,
        corrected,
        correction,
    ):

        before = original.public_snapshot()

        after = corrected.public_snapshot()

        if corrected.round_number != original.round_number:

            raise RuntimeError(
                "Numero de ronda modificado."
            )

        if corrected.player_count != original.player_count:

            raise RuntimeError(
                "Cantidad de jugadores modificada."
            )

        if corrected.deal_progress != original.deal_progress:

            raise RuntimeError(
                "Progreso del reparto modificado."
            )

        if corrected.dealer_revealed != original.dealer_revealed:

            raise RuntimeError(
                "Visibilidad del dealer modificada."
            )

        if before["deck"] != after["deck"]:

            raise RuntimeError(
                "Cantidad de cartas de la baraja modificada."
            )

        expected_unknown = (
            original.public_unknown_cards
            | {correction.old_label}
        ) - {correction.new_label}

        if corrected.public_unknown_cards != expected_unknown:

            raise RuntimeError(
                "Memoria publica corregida inconsistente."
            )

        expected_hands = {

            name: tuple(data["cards"])

            for name, data in before["players"].items()

        }

        expected_hands["DEALER"] = tuple(
            before["dealer"]["cards"]
        )

        original_hand = list(
            expected_hands[correction.recipient]
        )

        index = correction.card_number - 1

        if index >= len(original_hand):

            raise ValueError(
                "La carta no existe en la mano oficial."
            )

        if original_hand[index] != correction.old_label:

            raise ValueError(
                "La identidad anterior no coincide."
            )

        original_hand[index] = correction.new_label

        expected_hands[correction.recipient] = tuple(
            original_hand
        )

        actual_hands = {

            name: tuple(data["cards"])

            for name, data in after["players"].items()

        }

        actual_hands["DEALER"] = tuple(
            after["dealer"]["cards"]
        )

        if actual_hands != expected_hands:

            raise RuntimeError(
                "La reconstruccion modifico otras cartas."
            )

        if not original.dealer_revealed:

            if "??" in before["dealer"]["cards"]:

                if "??" not in after["dealer"]["cards"]:

                    raise RuntimeError(
                        "Se perdio la reserva oculta."
                    )

    def propose(
        self,
        game,
        history,
        correction,
    ):

        """Construye una propuesta sin adoptarla automaticamente."""

        if self.authority != CardAuthority.CNN_ONLY:

            raise ValueError(
                "La CNN no puede corregir identidades oficiales NFC."
            )

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor oficial invalido."
            )

        if not isinstance(
            history,
            RoundEventHistory,
        ):

            raise ValueError(
                "Historial oficial invalido."
            )

        history.verify_current(game)

        if game.state not in (
            GameState.PLAYER_TURN,
            GameState.DEALER_REVEAL,
            GameState.DEALER_TURN,
            GameState.ROUND_RESULTS,
        ):

            raise ValueError(
                "Estado incompatible con una correccion."
            )

        original_record = self._verify_target(
            history,
            correction,
        )

        if (
            correction.new_label
            not in game.public_unknown_cards
        ):

            raise ValueError(
                "La nueva identidad ya fue utilizada."
            )

        before = game.public_snapshot()

        unknown_before = game.public_unknown_cards

        records_before = history.records

        reconstructed = history.checkpoint_copy()

        corrected_history = RoundEventHistory(
            reconstructed
        )

        for record in records_before:

            if record.round_number != reconstructed.round_number:

                raise ValueError(
                    "Ronda historica incompatible."
                )

            if reconstructed.state != record.state_before:

                raise ValueError(
                    f"Evento {record.sequence}: "
                    "estado anterior incompatible."
                )

            recipient, number = self._event_context(
                reconstructed,
                record.event,
            )

            if (
                recipient != record.recipient
                or number != record.card_number
            ):

                raise ValueError(
                    f"Evento {record.sequence}: "
                    "destinatario historico incompatible."
                )

            if (
                reconstructed.remaining_count
                != record.remaining_before
            ):

                raise ValueError(
                    f"Evento {record.sequence}: "
                    "consumo anterior incompatible."
                )

            payload = (
                correction.new_label
                if record.sequence == original_record.sequence
                else record.payload
            )

            try:

                reconstructed = corrected_history.apply(
                    reconstructed,
                    record.event,
                    payload,
                )

            except ValueError as error:

                raise ValueError(
                    f"Evento {record.sequence} incompatible: {error}"
                ) from error

            if (
                reconstructed.remaining_count
                != record.remaining_after
            ):

                raise RuntimeError(
                    f"Evento {record.sequence}: "
                    "consumo posterior incompatible."
                )

        self._verify_final(
            game,
            reconstructed,
            correction,
        )

        if corrected_history.count != history.count:

            raise RuntimeError(
                "Cantidad de eventos modificada."
            )

        if not corrected_history.verify_current(
            reconstructed
        ):

            raise RuntimeError(
                "Historial corregido inconsistente."
            )

        verified = corrected_history.reconstruct()

        if (
            verified.public_snapshot()
            != reconstructed.public_snapshot()
            or verified.public_unknown_cards
            != reconstructed.public_unknown_cards
        ):

            raise RuntimeError(
                "La reconstruccion no es reproducible."
            )

        if (
            game.public_snapshot() != before
            or game.public_unknown_cards != unknown_before
            or history.records != records_before
        ):

            raise RuntimeError(
                "El estado original fue modificado."
            )

        history.verify_current(game)

        return ReconstructionResult(
            game=reconstructed,
            history=corrected_history,
            correction=correction,
        )
