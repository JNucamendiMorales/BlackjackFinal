"""Memoria de una baraja de 52 cartas."""

from collections import Counter

from .cards import (
    FULL_DECK,
    normalize_card,
    card_value,
)

from .rules import GameRules, DEFAULT_RULES


class Deck:
    """Memoria de la baraja durante una sesion de Blackjack."""

    def __init__(self, rules: GameRules = DEFAULT_RULES):
        self._rules = rules

        self._used: set[str] = set()
        self._public: set[str] = set()
        self._hidden: set[str] = set()

        self._reserved_hidden = 0

    @property
    def used_cards(self) -> frozenset[str]:
        """Identidades registradas. Informacion privada del motor."""
        return frozenset(self._used)

    @property
    def public_cards(self) -> frozenset[str]:
        """Cartas cuya identidad es publicamente conocida."""
        return frozenset(self._public)

    @property
    def hidden_cards(self) -> frozenset[str]:
        """Cartas registradas cuya identidad permanece oculta."""
        return frozenset(self._hidden)

    @property
    def reserved_hidden_count(self) -> int:
        """Cartas ocultas cuya identidad aun no se conoce."""
        return self._reserved_hidden

    @property
    def hidden_count(self) -> int:
        """Cantidad total de cartas ocultas."""
        return len(self._hidden) + self._reserved_hidden

    @property
    def used_count(self) -> int:
        """Cantidad de cartas fisicamente utilizadas."""
        return len(self._used) + self._reserved_hidden

    @property
    def remaining_count(self) -> int:
        """Cantidad de cartas fisicas disponibles."""
        return self._rules.total_cards - self.used_count

    @property
    def unknown_cards(self) -> frozenset[str]:
        """Identidades posibles desde la perspectiva publica.

        Incluye las cartas ocultas del dealer.
        """
        return FULL_DECK - self._public

    @property
    def is_empty(self) -> bool:
        return self.remaining_count == 0

    def register(self, card: str, *, public: bool = True) -> str:
        """Registra una carta fisicamente utilizada."""

        card = normalize_card(card)

        if type(public) is not bool:
            raise ValueError("public debe ser booleano.")

        if card in self._used:
            raise ValueError(f"Carta ya utilizada: {card}")

        if self.is_empty:
            raise ValueError("La baraja esta agotada.")

        self._used.add(card)

        if public:
            self._public.add(card)
        else:
            self._hidden.add(card)

        return card

    def reserve_hidden(self) -> None:
        """Reserva una carta oculta sin conocer su identidad."""

        if self.is_empty:
            raise ValueError("La baraja esta agotada.")

        self._reserved_hidden += 1

    def reveal(self, card: str) -> str:
        """Revela una carta previamente registrada como privada."""

        card = normalize_card(card)

        if card not in self._hidden:
            raise ValueError(
                "La carta no esta registrada como oculta."
            )

        self._hidden.remove(card)
        self._public.add(card)

        return card

    def reveal_reserved(self, card: str) -> str:
        """Identifica y revela una carta previamente reservada."""

        card = normalize_card(card)

        if self._reserved_hidden == 0:
            raise ValueError("No existen cartas ocultas reservadas.")

        if card in self._used:
            raise ValueError(f"Carta ya utilizada: {card}")

        self._reserved_hidden -= 1

        self._used.add(card)
        self._public.add(card)

        return card

    def unknown_value_counts(self) -> dict[int, int]:
        """Distribucion de valores desde la perspectiva publica.

        Las figuras y el diez se agrupan como valor 10.
        Los ases se representan inicialmente como 11.
        """

        counts = Counter(
            card_value(card)
            for card in self.unknown_cards
        )

        return {
            value: counts.get(value, 0)
            for value in range(2, 12)
        }

    def can_start_round(self, players: int) -> bool:
        """Comprueba si puede iniciarse una ronda completa."""

        required = self._rules.required_round_cards(players)

        return (
            self.hidden_count == 0
            and self.remaining_count >= required
        )

    def reset(self, *, shuffled: bool = False) -> None:
        """Reinicia la memoria tras confirmar la mezcla fisica."""

        if shuffled is not True:
            raise ValueError(
                "Debes confirmar que las 52 cartas fueron mezcladas."
            )

        self._used.clear()
        self._public.clear()
        self._hidden.clear()

        self._reserved_hidden = 0
