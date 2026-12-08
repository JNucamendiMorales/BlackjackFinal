"""Puente entre transacciones oficiales e historial GAME-09."""

from copy import deepcopy

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent

from src.interface.initial_deal_controller import (
    InitialDealResult,
)

from src.interface.round_event_history import (
    RoundEventHistory,
)


class HistoryIntegrationError(RuntimeError):

    """Inconsistencia critica entre el motor y el historial."""


class RoundHistoryBridge:

    """Registra transacciones sin modificar el motor oficial.

    La sesion debe detener el avance si se produce
    HistoryIntegrationError.
    """

    @staticmethod
    def _validate_game(game):

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor oficial invalido."
            )

    @staticmethod
    def _validate_history(history):

        if not isinstance(history, RoundEventHistory):

            raise ValueError(
                "Historial oficial invalido."
            )

    @staticmethod
    def _signature(game):

        return (
            game.public_snapshot(),
            game.public_unknown_cards,
        )

    @classmethod
    def verify_current(cls, game, history):

        """Verifica la correspondencia entre motor e historial."""

        try:

            cls._validate_game(game)

            cls._validate_history(history)

            history.verify_current(game)

        except Exception as error:

            raise HistoryIntegrationError(
                f"Motor e historial inconsistentes: {error}"
            ) from error

        return True

    @classmethod
    def capture_before(cls, game, history):

        """Obtiene referencia independiente antes de un evento."""

        cls.verify_current(
            game,
            history,
        )

        try:

            before = deepcopy(game)

            if before is game:

                raise RuntimeError(
                    "No se obtuvo copia independiente."
                )

            if cls._signature(before) != cls._signature(game):

                raise RuntimeError(
                    "Copia anterior inconsistente."
                )

            history.verify_current(before)

        except Exception as error:

            raise HistoryIntegrationError(
                f"No se pudo capturar referencia anterior: {error}"
            ) from error

        return before

    @classmethod
    def record_initial_deal(cls, before, transaction):

        """Construye el historial de un reparto ya registrado.

        No vuelve a ejecutar eventos sobre el motor oficial.
        El historial se construye localmente y se devuelve
        solamente si reproduce exactamente la transaccion.
        """

        try:

            cls._validate_game(before)

            if not isinstance(
                transaction,
                InitialDealResult,
            ):

                raise ValueError(
                    "Transaccion de reparto invalida."
                )

            official = transaction.game

            plan = transaction.plan

            cls._validate_game(official)

            if official is before:

                raise ValueError(
                    "El reparto no devolvio motor independiente."
                )

            if before.state != GameState.INITIAL_DEAL:

                raise ValueError(
                    "Estado inicial incompatible."
                )

            if before.deal_progress != 0:

                raise ValueError(
                    "El reparto inicial ya habia comenzado."
                )

            if official.state not in (
                GameState.PLAYER_TURN,
                GameState.DEALER_REVEAL,
            ):

                raise ValueError(
                    "Estado final de reparto incompatible."
                )

            if (
                plan.round_number != before.round_number
                or official.round_number != before.round_number
                or plan.player_count != before.player_count
                or official.player_count != before.player_count
            ):

                raise ValueError(
                    "Ronda o cantidad de jugadores inconsistente."
                )

            if (
                plan.remaining_before != before.remaining_count
                or plan.unknown_before != before.public_unknown_cards
            ):

                raise ValueError(
                    "Referencia original del reparto inconsistente."
                )

            if plan.hidden_reserved is not True:

                raise ValueError(
                    "Falta reserva de carta oculta."
                )

            original_signature = cls._signature(before)

            official_signature = cls._signature(official)

            expected_players = tuple(
                before.public_snapshot()["players"]
            )

            player_names = tuple(
                name for name, _ in plan.player_hands
            )

            if player_names != expected_players:

                raise ValueError(
                    "Orden de destinatarios inconsistente."
                )

            if any(
                len(cards) != 2
                for _, cards in plan.player_hands
            ):

                raise ValueError(
                    "Manos iniciales incompletas."
                )

            expected_count = 2 * (before.player_count + 1)

            if (
                plan.physical_count != expected_count
                or before.deal_total != expected_count
                or official.deal_progress != expected_count
            ):

                raise ValueError(
                    "Cantidad fisica de reparto inconsistente."
                )

            # Crear el historial desde el checkpoint original.

            history = RoundEventHistory(before)

            replay = history.checkpoint_copy()

            for index in range(2):

                for recipient, cards in plan.player_hands:

                    if (
                        replay.state != GameState.INITIAL_DEAL
                        or replay.expected_recipient != recipient
                        or replay.expected_card_number != index + 1
                        or replay.expected_hidden
                    ):

                        raise ValueError(
                            "Secuencia historica de reparto incompatible."
                        )

                    replay = history.apply(
                        replay,
                        GameEvent.CARD_CONFIRMED,
                        cards[index].label,
                    )

                if (
                    replay.state != GameState.INITIAL_DEAL
                    or replay.expected_recipient != "DEALER"
                    or replay.expected_card_number != index + 1
                ):

                    raise ValueError(
                        "Secuencia del dealer incompatible."
                    )

                if index == 0:

                    if replay.expected_hidden:

                        raise ValueError(
                            "Carta visible del dealer incompatible."
                        )

                    replay = history.apply(
                        replay,
                        GameEvent.CARD_CONFIRMED,
                        plan.dealer_visible.label,
                    )

                else:

                    if not replay.expected_hidden:

                        raise ValueError(
                            "El motor no espera carta oculta."
                        )

                    replay = history.apply(
                        replay,
                        GameEvent.HIDDEN_CARD_RESERVED,
                    )

            # Comprobar que la reconstruccion reproduce
            # exactamente la transaccion ya validada.

            if cls._signature(replay) != official_signature:

                raise ValueError(
                    "El reparto historico no reproduce la transaccion."
                )

            if history.count != expected_count:

                raise ValueError(
                    "Cantidad de eventos iniciales incorrecta."
                )

            if history.records[-1].event != (
                GameEvent.HIDDEN_CARD_RESERVED
            ):

                raise ValueError(
                    "Evento final de reparto incorrecto."
                )

            if history.records[-1].payload is not None:

                raise ValueError(
                    "Identidad oculta registrada prematuramente."
                )

            if official.dealer_revealed:

                raise ValueError(
                    "Revelacion prematura del dealer."
                )

            if (
                official.remaining_count
                != before.remaining_count - expected_count
            ):

                raise ValueError(
                    "Consumo inicial inconsistente."
                )

            history.verify_current(official)

            verified = history.reconstruct()

            if cls._signature(verified) != official_signature:

                raise ValueError(
                    "Historial inicial no reproducible."
                )

            if cls._signature(before) != original_signature:

                raise RuntimeError(
                    "Motor original modificado."
                )

            if cls._signature(official) != official_signature:

                raise RuntimeError(
                    "Motor oficial modificado."
                )

            return history

        except Exception as error:

            raise HistoryIntegrationError(
                f"No se pudo registrar el reparto inicial: {error}"
            ) from error

    @classmethod
    def record_event(
        cls,
        history,
        before,
        after,
        event,
        payload=None,
    ):

        """Registra un evento oficial previamente ejecutado.

        No aplica el evento sobre el motor activo.

        before debe conservar el estado inmediatamente anterior.
        after debe ser el motor resultante de la operacion oficial.
        """

        try:

            cls._validate_game(before)

            cls._validate_game(after)

            cls._validate_history(history)

            if before is after:

                raise ValueError(
                    "Se requiere referencia anterior independiente."
                )

            history.verify_current(before)

            before_signature = cls._signature(before)

            after_signature = cls._signature(after)

            previous_count = history.count

            # append() reproduce el evento sobre una copia
            # y verifica el resultado antes de registrarlo.

            record = history.append(
                before,
                after,
                event,
                payload,
            )

            if history.count != previous_count + 1:

                raise RuntimeError(
                    "Cantidad de eventos registrados inconsistente."
                )

            if cls._signature(before) != before_signature:

                raise RuntimeError(
                    "Referencia anterior modificada."
                )

            if cls._signature(after) != after_signature:

                raise RuntimeError(
                    "Motor posterior modificado."
                )

            history.verify_current(after)

            return record

        except Exception as error:

            # Un fallo de integracion no equivale a una
            # simple observacion visual rechazada.
            #
            # La sesion debe detener el avance y no intentar
            # ejecutar nuevamente el evento oficial.

            raise HistoryIntegrationError(
                f"No se pudo registrar el evento oficial: {error}"
            ) from error
