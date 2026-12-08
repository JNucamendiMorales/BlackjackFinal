"""Gestion de rondas de una sesion fisica de Blackjack."""

from copy import deepcopy
from dataclasses import dataclass

from src.blackjack.states import GameState, GameEvent
from src.interface.round_event_history import RoundEventHistory


@dataclass(frozen=True, slots=True)
class ArchivedRound:

    """Resumen independiente de una ronda completada."""

    round_number: int
    player_count: int
    deck_cycle: int
    remaining_count: int
    cards_consumed: int
    event_count: int

    snapshot: dict
    unknown_cards: frozenset
    history: RoundEventHistory

    def reconstruct(self):

        return self.history.reconstruct()


class SessionController:

    """Coordina transiciones sin sustituir al motor oficial.

    El motor conserva la autoridad sobre las cartas, las
    manos, los resultados y los estados de la partida.
    """

    def __init__(self):

        self._archives = []

        self._deck_cycle = 1

        self._shuffle_count = 0

    @property
    def completed_rounds(self):

        return len(self._archives)

    @property
    def deck_cycle(self):

        return self._deck_cycle

    @property
    def shuffle_count(self):

        return self._shuffle_count

    @property
    def archives(self):

        # No exponer las copias internas a modificaciones.
        return tuple(deepcopy(self._archives))

    @staticmethod
    def _require_state(game, *states):

        if game.state not in states:

            raise ValueError(
                "Estado incompatible con la operacion: "
                + game.state.value
            )

    @staticmethod
    def _signature(game):

        return (
            game.public_snapshot(),
            game.public_unknown_cards,
            game.remaining_count,
            game.allowed_events,
        )

    def archive_round(self, game, history):

        """Archiva una ronda completa antes de abandonar resultados."""

        self._require_state(
            game,
            GameState.ROUND_RESULTS,
        )

        if not isinstance(history, RoundEventHistory):

            raise ValueError(
                "Se requiere un historial oficial."
            )

        if history.round_number != game.round_number:

            raise ValueError(
                "El historial pertenece a otra ronda."
            )

        if (
            not game.dealer_revealed
            or game.active_player is not None
        ):

            raise ValueError(
                "La ronda no ha concluido correctamente."
            )

        if self._archives:

            expected = (
                self._archives[-1].round_number + 1
            )

        else:

            expected = 1

        if game.round_number != expected:

            raise ValueError(
                "Ronda duplicada o fuera de secuencia."
            )

        if not history.verify_current(game):

            raise ValueError(
                "Historial incompatible con la ronda."
            )

        reconstructed = history.reconstruct()

        if self._signature(reconstructed) != self._signature(game):

            raise ValueError(
                "La reconstruccion no coincide con el motor."
            )

        records = history.records

        if not records:

            raise ValueError(
                "No existen eventos para archivar."
            )

        initial_remaining = records[0].remaining_before

        cards_consumed = (
            initial_remaining - game.remaining_count
        )

        if cards_consumed <= 0:

            raise ValueError(
                "Consumo de cartas invalido."
            )

        if len(game.public_unknown_cards) != game.remaining_count:

            raise ValueError(
                "Existen identidades ocultas pendientes."
            )

        archived = ArchivedRound(

            round_number=game.round_number,

            player_count=game.player_count,

            deck_cycle=self._deck_cycle,

            remaining_count=game.remaining_count,

            cards_consumed=cards_consumed,

            event_count=history.count,

            snapshot=game.public_snapshot(),

            unknown_cards=game.public_unknown_cards,

            history=deepcopy(history),

        )

        self._archives.append(archived)

        return deepcopy(archived)

    def open_round_menu(self, game, history):

        """Archiva y abre el menu mediante el evento oficial."""

        self._require_state(
            game,
            GameState.ROUND_RESULTS,
        )

        # Verificar primero la transicion sobre una copia.
        trial = deepcopy(game)

        trial.dispatch(GameEvent.CONTINUE)

        if trial.state != GameState.ROUND_MENU:

            raise RuntimeError(
                "El motor no abrio el menu de ronda."
            )

        archived = self.archive_round(
            game,
            history,
        )

        try:

            game.dispatch(GameEvent.CONTINUE)

        except BaseException:

            self._archives.pop()

            raise

        return archived

    def _require_archived_round(self, game):

        if not self._archives:

            raise ValueError(
                "No existe una ronda archivada."
            )

        if self._archives[-1].round_number != game.round_number:

            raise ValueError(
                "La ronda anterior no fue archivada."
            )

    def new_round(self, game):

        """Solicita otra ronda conservando la baraja."""

        self._require_state(
            game,
            GameState.ROUND_MENU,
        )

        self._require_archived_round(game)

        game.dispatch(GameEvent.NEW_ROUND)

        return game.state

    def change_players(self, game):

        """Regresa a la seleccion de jugadores."""

        self._require_state(

            game,

            GameState.ROUND_MENU,

            GameState.SHUFFLE_REQUIRED,

        )

        self._require_archived_round(game)

        game.dispatch(GameEvent.CHANGE_PLAYERS)

        return game.state

    def select_players(self, game, count):

        self._require_state(
            game,
            GameState.SELECT_PLAYERS,
        )

        if type(count) is not int or count not in (1, 2, 3):

            raise ValueError(
                "Selecciona entre 1 y 3 jugadores."
            )

        game.dispatch(
            GameEvent.SELECT_PLAYER_COUNT,
            count,
        )

        return game.state

    def confirm_players(self, game, *, confirmed=False):

        self._require_state(
            game,
            GameState.CONFIRM_START,
        )

        if confirmed is not True:

            raise ValueError(
                "Se requiere confirmacion de jugadores."
            )

        game.dispatch(GameEvent.CONFIRM)

        return game.state

    def cancel_players(self, game):

        self._require_state(
            game,
            GameState.CONFIRM_START,
        )

        game.dispatch(GameEvent.CANCEL)

        return game.state

    def confirm_shuffle(self, game, *, confirmed=False):

        """Reinicia memoria solo tras confirmacion humana."""

        self._require_state(
            game,
            GameState.SHUFFLE_REQUIRED,
        )

        self._require_archived_round(game)

        if confirmed is not True:

            raise ValueError(
                "Debes confirmar la mezcla fisica."
            )

        game.dispatch(GameEvent.SHUFFLE_CONFIRMED)

        self._shuffle_count += 1

        self._deck_cycle += 1

        return game.state

    def finish(self, game):

        """Finaliza la sesion mediante el evento oficial."""

        if game.state == GameState.ROUND_RESULTS:

            raise ValueError(
                "Archiva primero la ronda completada."
            )

        game.dispatch(GameEvent.EXIT)

        return game.state

    def summary(self):

        """Devuelve estadisticas de las rondas archivadas."""

        return {

            "completed_rounds": self.completed_rounds,

            "shuffle_count": self.shuffle_count,

            "deck_cycle": self.deck_cycle,

            "cards_consumed": sum(

                item.cards_consumed

                for item in self._archives

            ),

            "official_events": sum(

                item.event_count

                for item in self._archives

            ),

            "rounds": tuple(

                {

                    "round_number": item.round_number,

                    "player_count": item.player_count,

                    "deck_cycle": item.deck_cycle,

                    "remaining_count": item.remaining_count,

                    "cards_consumed": item.cards_consumed,

                    "event_count": item.event_count,

                    "results": deepcopy(
                        item.snapshot["results"]
                    ),

                }

                for item in self._archives

            ),

        }
