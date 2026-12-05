"""
BLACKJACK FINAL
Motor probabilistico V2.

GAME-07.3

Probabilidades inmediatas dependientes de la composicion
publicamente desconocida de una baraja de 52 cartas.

No utiliza la identidad privada de la carta oculta.
No modifica el estado oficial de la partida.
"""

from dataclasses import dataclass
from collections import Counter
from math import fsum

from src.blackjack.cards import (
    FULL_DECK,
    normalize_card,
    card_value,
)

from src.blackjack.hand import Hand
from src.blackjack.rules import DEFAULT_RULES


VALUES = tuple(range(2, 12))

FULL_VALUE_COUNTS = (
    4, 4, 4, 4, 4,
    4, 4, 4, 16, 4,
)

RULES = DEFAULT_RULES


# ============================================================
# 1. VALIDACION DE IDENTIDADES
# ============================================================

def normalize_cards(cards):

    if isinstance(cards, (str, bytes)):

        raise ValueError(
            "Se esperaba una coleccion de cartas."
        )

    try:

        normalized = tuple(
            normalize_card(card)
            for card in cards
        )

    except TypeError as exc:

        raise ValueError(
            "Coleccion de cartas invalida."
        ) from exc

    if len(normalized) != len(set(normalized)):

        raise ValueError(
            "Identidades de cartas duplicadas."
        )

    return normalized


# ============================================================
# 2. REPRESENTACION MATEMATICA DE UNA MANO
# ============================================================

@dataclass(frozen=True, slots=True)
class HandState:

    hard_total: int

    aces: int

    card_count: int

    def __post_init__(self):

        fields = (
            self.hard_total,
            self.aces,
            self.card_count,
        )

        if any(type(value) is not int for value in fields):

            raise ValueError(
                "El estado de mano requiere enteros."
            )

        if not 0 <= self.card_count <= RULES.max_dealer_cards:

            raise ValueError(
                "Cantidad de cartas invalida."
            )

        if not 0 <= self.aces <= min(4, self.card_count):

            raise ValueError(
                "Cantidad de ases invalida."
            )

        non_aces = self.card_count - self.aces

        minimum = self.aces + 2 * non_aces

        maximum = self.aces + 10 * non_aces

        if not minimum <= self.hard_total <= maximum:

            raise ValueError(
                "Puntuacion dura inconsistente."
            )

    @classmethod
    def from_hand(cls, hand):

        if not isinstance(hand, Hand):

            raise ValueError(
                "Se esperaba una instancia de Hand."
            )

        return cls(
            hard_total=hand.hard_total,
            aces=hand.aces,
            card_count=hand.count,
        )

    @property
    def is_soft(self):

        return (
            self.aces > 0
            and self.hard_total + 10 <= RULES.target_score
        )

    @property
    def total(self):

        return (
            self.hard_total + 10
            if self.is_soft
            else self.hard_total
        )

    @property
    def is_bust(self):

        return self.total > RULES.target_score

    @property
    def is_twenty_one(self):

        return self.total == RULES.target_score

    @property
    def is_blackjack(self):

        return (
            self.card_count == RULES.initial_cards
            and self.is_twenty_one
        )

    def is_terminal(self, max_cards):

        if (
            type(max_cards) is not int
            or not RULES.initial_cards
            <= max_cards
            <= RULES.max_dealer_cards
        ):

            raise ValueError(
                "Limite de cartas invalido."
            )

        return (
            self.is_bust
            or self.is_twenty_one
            or self.card_count >= max_cards
        )

    def can_hit(self, max_cards):

        return not self.is_terminal(max_cards)

    def add_value(self, value, *, max_cards):

        if type(value) is not int or value not in VALUES:

            raise ValueError(
                "Valor nominal invalido."
            )

        if not self.can_hit(max_cards):

            raise ValueError(
                "La mano no admite otra carta."
            )

        ace = value == 11

        return HandState(
            hard_total=(
                self.hard_total
                + (1 if ace else value)
            ),
            aces=self.aces + int(ace),
            card_count=self.card_count + 1,
        )

    def state_name(self, max_cards):

        if self.is_blackjack:
            return "blackjack"

        if self.is_bust:
            return "excedida"

        if self.is_twenty_one:
            return "veintiuno"

        if self.card_count >= max_cards:
            return "limite_cartas"

        return "abierta"


# ============================================================
# 3. COMPOSICION DE LA BARAJA
# ============================================================

def validate_value_counts(counts):

    if not isinstance(counts, tuple):

        raise ValueError(
            "La composicion debe ser una tupla."
        )

    if len(counts) != len(VALUES):

        raise ValueError(
            "Se requieren diez valores nominales."
        )

    for count, maximum in zip(
        counts,
        FULL_VALUE_COUNTS,
    ):

        if (
            type(count) is not int
            or not 0 <= count <= maximum
        ):

            raise ValueError(
                "Composicion de baraja invalida."
            )

    return counts


def build_value_counts(cards):

    cards = normalize_cards(cards)

    counts = Counter(
        card_value(card)
        for card in cards
    )

    return validate_value_counts(
        tuple(
            counts[value]
            for value in VALUES
        )
    )


def draw_value(counts, value):

    validate_value_counts(counts)

    if type(value) is not int or value not in VALUES:

        raise ValueError(
            "Valor nominal invalido."
        )

    index = VALUES.index(value)

    if counts[index] <= 0:

        raise ValueError(
            "No hay cartas disponibles de ese valor."
        )

    return (
        counts[:index]
        + (counts[index] - 1,)
        + counts[index + 1:]
    )


# ============================================================
# 4. CONTEXTO PUBLICO
# ============================================================

@dataclass(frozen=True, slots=True)
class ProbabilityContext:

    player_cards: tuple[str, ...]

    dealer_visible: str

    unknown_cards: frozenset[str]

    remaining_count: int

    turn_active: bool = True

    def __post_init__(self):

        player_cards = normalize_cards(
            self.player_cards
        )

        dealer_visible = normalize_card(
            self.dealer_visible
        )

        unknown_cards = normalize_cards(
            self.unknown_cards
        )

        if type(self.turn_active) is not bool:

            raise ValueError(
                "turn_active debe ser booleano."
            )

        if (
            type(self.remaining_count) is not int
            or not 0 <= self.remaining_count
            <= RULES.total_cards
        ):

            raise ValueError(
                "Cantidad restante invalida."
            )

        if not RULES.initial_cards <= len(
            player_cards
        ) <= RULES.max_player_cards:

            raise ValueError(
                "Cantidad de cartas del jugador invalida."
            )

        Hand(
            player_cards,
            max_cards=RULES.max_player_cards,
        )

        if dealer_visible in player_cards:

            raise ValueError(
                "Existe una carta publica duplicada."
            )

        public_cards = {
            *player_cards,
            dealer_visible,
        }

        unknown_set = frozenset(unknown_cards)

        if public_cards.intersection(unknown_set):

            raise ValueError(
                "Una carta publica aparece como desconocida."
            )

        if len(unknown_set) != self.remaining_count + 1:

            raise ValueError(
                "Debe existir exactamente una carta oculta "
                "entre las identidades desconocidas."
            )

        object.__setattr__(
            self,
            "player_cards",
            player_cards,
        )

        object.__setattr__(
            self,
            "dealer_visible",
            dealer_visible,
        )

        object.__setattr__(
            self,
            "unknown_cards",
            unknown_set,
        )

    @property
    def unknown_count(self):

        return len(self.unknown_cards)

    @property
    def player_state(self):

        return HandState.from_hand(
            Hand(
                self.player_cards,
                max_cards=RULES.max_player_cards,
            )
        )

    @property
    def dealer_value(self):

        return card_value(self.dealer_visible)

    @property
    def value_counts(self):

        return build_value_counts(
            self.unknown_cards
        )

    @property
    def can_hit(self):

        return (
            self.turn_active
            and self.remaining_count > 0
            and self.player_state.can_hit(
                RULES.max_player_cards
            )
        )


# ============================================================
# 5. ESCENARIOS PROBABILISTICOS
# ============================================================

@dataclass(frozen=True, slots=True)
class NextCardScenario:

    value: int

    count: int

    probability: float

    resulting_hand: HandState

    change: int

    state: str

    @property
    def total(self):

        return self.resulting_hand.total

    @property
    def is_bust(self):

        return self.resulting_hand.is_bust

    @property
    def is_terminal(self):

        return self.state != "abierta"

    @property
    def effect(self):

        if self.is_bust:
            return "exceso"

        if self.change > 0:
            return "mejora"

        if self.change < 0:
            return "disminucion"

        return "igualdad"


@dataclass(frozen=True, slots=True)
class ImmediateAnalysis:

    hit_available: bool

    scenarios: tuple[NextCardScenario, ...]

    bust_probability: float | None

    safe_probability: float | None

    reach_21_probability: float | None

    improve_probability: float | None

    decrease_probability: float | None

    same_probability: float | None

    terminal_probability: float | None

    continue_probability: float | None


# ============================================================
# 6. PROBABILIDADES INMEDIATAS
# ============================================================

def analyze_immediate(context):

    if not isinstance(context, ProbabilityContext):

        raise ValueError(
            "Se esperaba ProbabilityContext."
        )

    if not context.can_hit:

        return ImmediateAnalysis(
            hit_available=False,
            scenarios=(),
            bust_probability=None,
            safe_probability=None,
            reach_21_probability=None,
            improve_probability=None,
            decrease_probability=None,
            same_probability=None,
            terminal_probability=None,
            continue_probability=None,
        )

    hand = context.player_state

    counts = context.value_counts

    n = context.unknown_count

    scenarios = []

    for value, count in zip(VALUES, counts):

        if count == 0:

            continue

        resulting = hand.add_value(
            value,
            max_cards=RULES.max_player_cards,
        )

        scenario = NextCardScenario(
            value=value,
            count=count,
            probability=count / n,
            resulting_hand=resulting,
            change=resulting.total - hand.total,
            state=resulting.state_name(
                RULES.max_player_cards
            ),
        )

        scenarios.append(scenario)

    scenarios = tuple(scenarios)

    # Las categorias se calculan mediante el numero
    # de identidades fisicas que cumplen cada condicion.

    def probability(predicate):

        return sum(
            scenario.count
            for scenario in scenarios
            if predicate(scenario)
        ) / n

    return ImmediateAnalysis(
        hit_available=True,
        scenarios=scenarios,

        bust_probability=probability(
            lambda s: s.is_bust
        ),

        safe_probability=probability(
            lambda s: not s.is_bust
        ),

        reach_21_probability=probability(
            lambda s: s.total == RULES.target_score
        ),

        improve_probability=probability(
            lambda s: s.effect == "mejora"
        ),

        decrease_probability=probability(
            lambda s: s.effect == "disminucion"
        ),

        same_probability=probability(
            lambda s: s.effect == "igualdad"
        ),

        terminal_probability=probability(
            lambda s: s.is_terminal
        ),

        continue_probability=probability(
            lambda s: not s.is_terminal
        ),
    )


# ============================================================
# 7. BLACKJACK NATURAL DEL DEALER
# ============================================================

def dealer_blackjack_probability(context):

    if not isinstance(context, ProbabilityContext):

        raise ValueError(
            "Se esperaba ProbabilityContext."
        )

    counts = context.value_counts

    visible = context.dealer_value

    n = context.unknown_count

    if visible == 11:

        return counts[VALUES.index(10)] / n

    if visible == 10:

        return counts[VALUES.index(11)] / n

    return 0.0
