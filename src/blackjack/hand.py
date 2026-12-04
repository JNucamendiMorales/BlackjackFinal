"""Representacion y calculo oficial de manos de Blackjack."""

from collections.abc import Iterable

from .cards import (
    normalize_card,
    card_value,
    card_symbol,
)

from .rules import DEFAULT_RULES


class Hand:
    """Mano oficial de un participante."""

    def __init__(
        self,
        cards: Iterable[str] = (),
        *,
        max_cards: int = DEFAULT_RULES.max_player_cards,
    ):

        if type(max_cards) is not int:
            raise ValueError("El limite de cartas debe ser entero.")

        if not 2 <= max_cards <= DEFAULT_RULES.max_dealer_cards:
            raise ValueError("Limite de cartas invalido.")

        self._max_cards = max_cards
        self._cards: list[str] = []

        if isinstance(cards, str):
            raise ValueError("Se esperaba una coleccion de cartas.")

        for card in cards:
            self.add_card(card)

    @property
    def cards(self) -> tuple[str, ...]:
        """Cartas oficiales de la mano."""
        return tuple(self._cards)

    @property
    def max_cards(self) -> int:
        """Limite de cartas de la mano."""
        return self._max_cards

    @property
    def count(self) -> int:
        """Cantidad de cartas."""
        return len(self._cards)

    @property
    def aces(self) -> int:
        """Cantidad de ases."""
        return sum(
            card_value(card) == 11
            for card in self._cards
        )

    @property
    def hard_total(self) -> int:
        """Puntuacion contando todos los ases como 1."""

        return sum(
            1 if card_value(card) == 11 else card_value(card)
            for card in self._cards
        )

    @property
    def is_soft(self) -> bool:
        """Indica si un as puede conservar su valor de 11."""

        return (
            self.aces > 0
            and self.hard_total + 10 <= DEFAULT_RULES.target_score
        )

    @property
    def total(self) -> int:
        """Mejor puntuacion legal o puntuacion de bust."""

        if self.is_soft:
            return self.hard_total + 10

        return self.hard_total

    @property
    def is_bust(self) -> bool:
        """Indica si la mano supera 21."""
        return self.total > DEFAULT_RULES.target_score

    @property
    def is_twenty_one(self) -> bool:
        """Indica si la mano tiene exactamente 21 puntos."""
        return self.total == DEFAULT_RULES.target_score

    @property
    def is_blackjack(self) -> bool:
        """Blackjack natural: exactamente dos cartas y 21 puntos."""

        return (
            self.count == DEFAULT_RULES.initial_cards
            and self.is_twenty_one
        )

    @property
    def is_full(self) -> bool:
        """Indica si se alcanzo el limite de cartas."""
        return self.count >= self.max_cards

    @property
    def can_hit(self) -> bool:
        """Indica si la mano permite recibir otra carta.

        No determina si es el turno del participante.
        Esa responsabilidad corresponde al motor del juego.
        """

        return (
            not self.is_full
            and not self.is_bust
            and not self.is_twenty_one
        )

    @property
    def display_total(self) -> str:
        """Puntuacion visual, por ejemplo 7/17."""

        if self.count == 0:
            return "0"

        if self.is_soft:
            return f"{self.hard_total}/{self.total}"

        return str(self.total)

    def add_card(self, card: str) -> None:
        """Agrega una carta valida a la mano oficial."""

        card = normalize_card(card)

        if card in self._cards:
            raise ValueError(f"Carta duplicada: {card}")

        if not self.can_hit:
            raise ValueError(
                "La mano no puede recibir mas cartas."
            )

        self._cards.append(card)

    def score_if_hit(self, card: str) -> int:
        """Simula una carta adicional sin modificar la mano oficial."""

        simulated = Hand(
            self.cards,
            max_cards=self.max_cards,
        )

        simulated.add_card(card)

        return simulated.total

    def symbols(self) -> tuple[str, ...]:
        """Representacion visual de las cartas."""

        return tuple(
            card_symbol(card)
            for card in self._cards
        )

    def __len__(self) -> int:
        return self.count

    def __repr__(self) -> str:
        return (
            f"Hand(cards={self.cards!r}, "
            f"total={self.total}, "
            f"max_cards={self.max_cards})"
        )
