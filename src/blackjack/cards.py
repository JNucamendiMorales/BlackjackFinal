"""Representacion oficial de las cartas de BlackjackFinal."""

from typing import Final


RANKS: Final = (
    "2", "3", "4", "5", "6", "7",
    "8", "9", "10", "J", "Q", "K", "A"
)

SUITS: Final = ("C", "D", "T", "P")

SUIT_SYMBOLS: Final = {
    "C": "♥",
    "D": "♦",
    "T": "♣",
    "P": "♠",
}

SUIT_NAMES: Final = {
    "C": "corazones",
    "D": "diamantes",
    "T": "tréboles",
    "P": "picas",
}

RANK_NAMES: Final = {
    "A": "As",
    "J": "Jota",
    "Q": "Reina",
    "K": "Rey",
}

SYMBOL_TO_SUIT: Final = {
    symbol: suit
    for suit, symbol in SUIT_SYMBOLS.items()
}

FULL_DECK: Final = frozenset(
    f"{rank}_{suit}"
    for rank in RANKS
    for suit in SUITS
)


def normalize_card(value: str) -> str:
    """Convierte una carta al identificador oficial.

    Ejemplos:
        ac     -> A_C
        10d    -> 10_D
        Q_T    -> Q_T
        K-P    -> K_P
        A|♥    -> A_C
        7♠     -> 7_P
    """

    if not isinstance(value, str):
        raise ValueError("La carta debe ser una cadena de texto.")

    value = (
        value.strip()
        .upper()
        .replace(" ", "")
        .replace("\ufe0f", "")
        .replace("\ufe0e", "")
        .replace("-", "_")
        .replace("|", "_")
    )

    for symbol, suit in SYMBOL_TO_SUIT.items():
        value = value.replace(symbol, suit)

    if "_" in value:
        parts = value.split("_")

        if len(parts) != 2:
            raise ValueError(f"Formato de carta invalido: {value!r}")

        rank, suit = parts

    else:
        rank = value[:-1]
        suit = value[-1:]

    card = f"{rank}_{suit}"

    if card not in FULL_DECK:
        raise ValueError(f"Carta invalida: {value!r}")

    return card


def is_valid_card(value: object) -> bool:
    """Indica si la carta puede normalizarse correctamente."""

    try:
        normalize_card(value)
    except ValueError:
        return False

    return True


def card_rank(card: str) -> str:
    """Devuelve el rango de una carta."""

    return normalize_card(card).split("_")[0]


def card_suit(card: str) -> str:
    """Devuelve el palo de una carta."""

    return normalize_card(card).split("_")[1]


def card_value(card: str) -> int:
    """Valor inicial de una carta.

    El as vale inicialmente 11.
    El ajuste a 1 corresponde al modulo de manos.
    """

    rank = card_rank(card)

    if rank == "A":
        return 11

    if rank in ("J", "Q", "K"):
        return 10

    return int(rank)


def card_symbol(card: str) -> str:
    """Representacion visual, por ejemplo A♥."""

    rank, suit = normalize_card(card).split("_")

    return f"{rank}{SUIT_SYMBOLS[suit]}"


def card_name(card: str) -> str:
    """Nombre de la carta en español."""

    rank, suit = normalize_card(card).split("_")

    name = RANK_NAMES.get(rank, rank)

    return f"{name} de {SUIT_NAMES[suit]}"
