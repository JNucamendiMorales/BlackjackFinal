"""Estados y eventos oficiales del motor de Blackjack."""

from enum import Enum
from types import MappingProxyType


class GameState(str, Enum):
    """Estados posibles de una sesion."""

    WELCOME = "WELCOME"
    SELECT_PLAYERS = "SELECT_PLAYERS"
    CONFIRM_START = "CONFIRM_START"

    SHUFFLE_REQUIRED = "SHUFFLE_REQUIRED"

    INITIAL_DEAL = "INITIAL_DEAL"

    PLAYER_TURN = "PLAYER_TURN"
    PLAYER_WAIT_CARD = "PLAYER_WAIT_CARD"

    DEALER_REVEAL = "DEALER_REVEAL"
    DEALER_TURN = "DEALER_TURN"
    DEALER_WAIT_CARD = "DEALER_WAIT_CARD"

    ROUND_RESULTS = "ROUND_RESULTS"
    ROUND_MENU = "ROUND_MENU"

    SESSION_ENDED = "SESSION_ENDED"


class GameEvent(str, Enum):
    """Eventos independientes del dispositivo de entrada."""

    CONTINUE = "CONTINUE"

    SELECT_PLAYER_COUNT = "SELECT_PLAYER_COUNT"

    CONFIRM = "CONFIRM"
    CANCEL = "CANCEL"

    HIT = "HIT"
    STAND = "STAND"

    CARD_CONFIRMED = "CARD_CONFIRMED"

    HIDDEN_CARD_RESERVED = "HIDDEN_CARD_RESERVED"
    HIDDEN_CARD_REVEALED = "HIDDEN_CARD_REVEALED"

    SHUFFLE_CONFIRMED = "SHUFFLE_CONFIRMED"

    NEW_ROUND = "NEW_ROUND"
    CHANGE_PLAYERS = "CHANGE_PLAYERS"

    EXIT = "EXIT"


# Eventos admitidos potencialmente en cada estado.
# El motor debe verificar tambien las condiciones concretas
# de la partida antes de ejecutar cualquier evento.

ALLOWED_EVENTS = MappingProxyType({

    GameState.WELCOME: frozenset({
        GameEvent.CONTINUE,
        GameEvent.EXIT,
    }),

    GameState.SELECT_PLAYERS: frozenset({
        GameEvent.SELECT_PLAYER_COUNT,
        GameEvent.EXIT,
    }),

    GameState.CONFIRM_START: frozenset({
        GameEvent.CONFIRM,
        GameEvent.CANCEL,
        GameEvent.EXIT,
    }),

    GameState.SHUFFLE_REQUIRED: frozenset({
        GameEvent.SHUFFLE_CONFIRMED,
        GameEvent.CHANGE_PLAYERS,
        GameEvent.EXIT,
    }),

    GameState.INITIAL_DEAL: frozenset({
        GameEvent.CARD_CONFIRMED,
        GameEvent.HIDDEN_CARD_RESERVED,
        GameEvent.EXIT,
    }),

    GameState.PLAYER_TURN: frozenset({
        GameEvent.HIT,
        GameEvent.STAND,
        GameEvent.EXIT,
    }),

    GameState.PLAYER_WAIT_CARD: frozenset({
        GameEvent.CARD_CONFIRMED,
        GameEvent.EXIT,
    }),

    GameState.DEALER_REVEAL: frozenset({
        GameEvent.HIDDEN_CARD_REVEALED,
        GameEvent.EXIT,
    }),

    GameState.DEALER_TURN: frozenset({
        GameEvent.CONTINUE,
        GameEvent.EXIT,
    }),

    GameState.DEALER_WAIT_CARD: frozenset({
        GameEvent.CARD_CONFIRMED,
        GameEvent.EXIT,
    }),

    GameState.ROUND_RESULTS: frozenset({
        GameEvent.CONTINUE,
        GameEvent.EXIT,
    }),

    GameState.ROUND_MENU: frozenset({
        GameEvent.NEW_ROUND,
        GameEvent.CHANGE_PLAYERS,
        GameEvent.EXIT,
    }),

    GameState.SESSION_ENDED: frozenset(),

})


def allowed_events(state: GameState) -> frozenset[GameEvent]:
    """Devuelve los eventos potencialmente permitidos."""

    if not isinstance(state, GameState):
        raise ValueError("Estado de juego invalido.")

    return ALLOWED_EVENTS[state]


def is_event_allowed(
    state: GameState,
    event: GameEvent,
) -> bool:
    """Comprueba si un evento es compatible con el estado."""

    if not isinstance(event, GameEvent):
        raise ValueError("Evento de juego invalido.")

    return event in allowed_events(state)


def validate_event(
    state: GameState,
    event: GameEvent,
) -> None:
    """Rechaza eventos incompatibles con el estado actual."""

    if not is_event_allowed(state, event):
        raise ValueError(
            f"Evento {event.value} no permitido "
            f"en estado {state.value}."
        )
