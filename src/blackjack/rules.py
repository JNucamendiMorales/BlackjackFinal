"""Configuracion central de las reglas de BlackjackFinal."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GameRules:
    """Reglas oficiales del prototipo de Blackjack."""

    min_players: int = 1
    max_players: int = 3

    deck_count: int = 1
    cards_per_deck: int = 52

    initial_cards: int = 2

    max_player_cards: int = 4
    max_dealer_cards: int = 5

    target_score: int = 21
    dealer_stand_score: int = 17

    dealer_hits_soft_17: bool = False
    dealer_hole_card: bool = True

    natural_blackjack_priority: bool = True

    allow_split: bool = False
    allow_double: bool = False
    allow_insurance: bool = False
    allow_surrender: bool = False

    preserve_deck_between_rounds: bool = True
    require_full_round_capacity: bool = True

    def __post_init__(self):
        if not 1 <= self.min_players <= self.max_players <= 3:
            raise ValueError("Cantidad de jugadores invalida.")

        if self.deck_count != 1 or self.cards_per_deck != 52:
            raise ValueError("El prototipo requiere una baraja de 52 cartas.")

        if self.initial_cards != 2:
            raise ValueError("El reparto inicial requiere dos cartas.")

        if not self.initial_cards <= self.max_player_cards <= 4:
            raise ValueError("Limite de cartas del jugador invalido.")

        if not self.initial_cards <= self.max_dealer_cards <= 5:
            raise ValueError("Limite de cartas del dealer invalido.")

        if self.target_score != 21:
            raise ValueError("La puntuacion objetivo debe ser 21.")

        if self.dealer_stand_score != 17:
            raise ValueError("El dealer debe plantarse desde 17.")

        if self.dealer_hits_soft_17:
            raise ValueError("El prototipo utiliza la regla S17.")

    @property
    def total_cards(self) -> int:
        """Cantidad total de cartas de la baraja."""
        return self.deck_count * self.cards_per_deck

    def validate_player_count(self, players: int) -> None:
        """Valida la cantidad de jugadores."""
        if type(players) is not int:
            raise ValueError("La cantidad de jugadores debe ser entera.")

        if not self.min_players <= players <= self.max_players:
            raise ValueError(
                f"Se permiten entre {self.min_players} "
                f"y {self.max_players} jugadores."
            )

    def initial_round_cards(self, players: int) -> int:
        """Cartas necesarias para el reparto inicial."""
        self.validate_player_count(players)

        return (players + 1) * self.initial_cards

    def max_round_cards(self, players: int) -> int:
        """Maximo de cartas que puede consumir una ronda."""
        self.validate_player_count(players)

        return (
            players * self.max_player_cards
            + self.max_dealer_cards
        )

    def required_round_cards(self, players: int) -> int:
        """Reserva necesaria antes de iniciar una ronda."""
        if self.require_full_round_capacity:
            return self.max_round_cards(players)

        return self.initial_round_cards(players)


DEFAULT_RULES = GameRules()
