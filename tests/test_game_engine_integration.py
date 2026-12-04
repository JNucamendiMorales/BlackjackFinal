"""Validacion integral y reproducible del motor de Blackjack."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter
import sys


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.blackjack.cards import FULL_DECK
from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent


S = GameState
E = GameEvent

SESSIONS = 100
ROUNDS = 5

DECK = sorted(FULL_DECK)

STATS = Counter()
OUTCOMES = Counter()
REASONS = Counter()
STATES = Counter()
PLAYER_STATUS = Counter()
DEALER_STATUS = Counter()
REJECTED = Counter()


def reference_score(cards):
    """Calculo independiente de puntuaciones."""

    total = 0
    aces = 0

    for card in cards:

        rank = card.split("_")[0]

        if rank == "A":
            total += 11
            aces += 1

        elif rank in ("J", "Q", "K"):
            total += 10

        else:
            total += int(rank)

    while total > 21 and aces:
        total -= 10
        aces -= 1

    return total


def reference_natural(cards):

    return len(cards) == 2 and reference_score(cards) == 21


def reference_result(player, dealer):
    """Comparacion independiente de manos."""

    pt = reference_score(player)
    dt = reference_score(dealer)

    pb = reference_natural(player)
    db = reference_natural(dealer)

    if pt > 21:
        return "LOSS", "PLAYER_BUST", -1

    if pb and db:
        return "PUSH", "BOTH_BLACKJACK", 0

    if pb:
        return "WIN", "PLAYER_BLACKJACK", 1

    if db:
        return "LOSS", "DEALER_BLACKJACK", -1

    if dt > 21:
        return "WIN", "DEALER_BUST", 1

    if pt > dt:
        return "WIN", "HIGHER_SCORE", 1

    if pt == dt:
        return "PUSH", "EQUAL_SCORE", 0

    return "LOSS", "LOWER_SCORE", -1


def reject(engine, event, payload=None):
    """Comprueba que un evento invalido no modifica el motor."""

    before = engine.public_snapshot()
    unknown = engine.public_unknown_cards

    try:
        engine.dispatch(event, payload)

    except ValueError:

        assert engine.public_snapshot() == before
        assert engine.public_unknown_cards == unknown

        REJECTED[event.value] += 1

    else:
        raise AssertionError(
            f"Evento invalido aceptado: {event.value}"
        )


def dispatch(engine, event, payload=None):

    assert event in engine.allowed_events

    engine.dispatch(event, payload)

    STATES[engine.state.value] += 1
    STATS["events"] += 1


def new_engine(players):

    engine = GameEngine()

    assert engine.state == S.WELCOME
    STATES[S.WELCOME.value] += 1

    reject(engine, E.HIT)

    dispatch(engine, E.CONTINUE)

    assert engine.state == S.SELECT_PLAYERS

    dispatch(engine, E.SELECT_PLAYER_COUNT, players)

    assert engine.state == S.CONFIRM_START

    dispatch(engine, E.CONFIRM)

    assert engine.state == S.INITIAL_DEAL

    return engine


def verify_round_state(
    engine,
    physical,
    expected_players,
    expected_dealer,
    hidden,
    revealed,
    public_seen,
):
    """Compara el motor con el registro fisico independiente."""

    snapshot = engine.public_snapshot()

    assert engine.remaining_count == len(physical)

    assert snapshot["deck"]["used_count"] == (
        52 - len(physical)
    )

    assert engine.public_unknown_cards == (
        FULL_DECK - public_seen
    )

    current_cards = []

    assert set(snapshot["players"]) == set(expected_players)

    for name, cards in expected_players.items():

        data = snapshot["players"][name]

        assert data["cards"] == tuple(cards)
        assert data["count"] == len(cards)
        assert data["total"] == reference_score(cards)
        assert data["is_blackjack"] == reference_natural(cards)

        assert data["is_bust"] == (
            reference_score(cards) > 21
        )

        assert len(cards) <= 4

        current_cards.extend(cards)

    if revealed:

        expected = tuple(expected_dealer)

        assert snapshot["dealer"]["revealed"]

        assert snapshot["dealer"]["total"] == (
            reference_score(expected_dealer)
        )

    else:

        expected = tuple(expected_dealer)

        if hidden is not None:

            expected += ("??",)

            assert hidden in engine.public_unknown_cards

            assert len(engine.public_unknown_cards) == (
                len(physical) + 1
            )

        assert not snapshot["dealer"]["revealed"]

        assert snapshot["dealer"]["total"] == (
            reference_score(expected_dealer)
        )

        assert not snapshot["dealer"]["is_blackjack"]

    assert snapshot["dealer"]["cards"] == expected
    assert snapshot["dealer"]["count"] == len(expected)
    assert len(expected) <= 5

    current_cards.extend(expected_dealer)

    if hidden is not None and not revealed:
        current_cards.append(hidden)

    assert len(current_cards) == len(set(current_cards))

    assert set(current_cards).isdisjoint(physical)

    STATS["state_checks"] += 1


def play_round(engine, physical, rng, nfc, public_seen, trace):

    assert engine.state == S.INITIAL_DEAL

    before_count = len(physical)

    players = {
        f"PLAYER_{i}": []
        for i in range(1, engine.player_count + 1)
    }

    dealer = []
    hidden = None

    expected_order = (
        tuple(players) + ("DEALER",)
    ) * 2

    assert engine.deal_total == len(expected_order)

    # -------------------------------------------------
    # Reparto inicial.
    # -------------------------------------------------

    for i, recipient in enumerate(expected_order):

        assert engine.state == S.INITIAL_DEAL
        assert engine.expected_recipient == recipient
        assert engine.deal_progress == i

        number = 1 if i < len(players) + 1 else 2

        assert engine.expected_card_number == number

        card = physical.pop()

        if i == len(expected_order) - 1:

            assert engine.expected_hidden

            hidden = card

            if nfc:
                dispatch(engine, E.CARD_CONFIRMED, card)
            else:
                dispatch(engine, E.HIDDEN_CARD_RESERVED)

        else:

            assert not engine.expected_hidden

            dispatch(engine, E.CARD_CONFIRMED, card)

            public_seen.add(card)

            if recipient == "DEALER":
                dealer.append(card)
            else:
                players[recipient].append(card)

        verify_round_state(
            engine, physical, players, dealer,
            hidden, False, public_seen,
        )

    assert hidden is not None
    assert engine.deal_progress == len(expected_order)

    trace.append(engine.public_snapshot())

    # -------------------------------------------------
    # Turnos de jugadores.
    # -------------------------------------------------

    visited = []

    while engine.state == S.PLAYER_TURN:

        name = engine.active_player

        assert name in players

        cards = players[name]
        total = reference_score(cards)

        assert total < 21
        assert len(cards) < 4

        if not visited or visited[-1] != name:

            assert name not in visited
            visited.append(name)

        # Decisiones variadas, no estrategia inteligente.
        hit = rng.random() < 0.55

        if hit:

            before = engine.remaining_count

            dispatch(engine, E.HIT)

            assert engine.state == S.PLAYER_WAIT_CARD

            assert engine.expected_recipient == name

            assert engine.expected_card_number == (
                len(cards) + 1
            )

            assert engine.remaining_count == before

            reject(engine, E.HIT)
            reject(engine, E.STAND)

            # Una carta publica anterior no puede reutilizarse.
            reject(engine, E.CARD_CONFIRMED, cards[0])

            card = physical.pop()

            dispatch(engine, E.CARD_CONFIRMED, card)

            cards.append(card)
            public_seen.add(card)

        else:

            dispatch(engine, E.STAND)

        verify_round_state(
            engine, physical, players, dealer,
            hidden, False, public_seen,
        )

        trace.append(engine.public_snapshot())

    assert engine.state == S.DEALER_REVEAL

    assert visited == sorted(visited)

    assert engine.active_player is None

    # -------------------------------------------------
    # Revelacion.
    # -------------------------------------------------

    before = engine.remaining_count

    reject(engine, E.HIDDEN_CARD_REVEALED, dealer[0])

    dispatch(engine, E.HIDDEN_CARD_REVEALED, hidden)

    dealer.append(hidden)
    public_seen.add(hidden)

    assert engine.remaining_count == before

    assert engine.state == S.DEALER_TURN

    verify_round_state(
        engine, physical, players, dealer,
        hidden, True, public_seen,
    )

    trace.append(engine.public_snapshot())

    reject(engine, E.HIDDEN_CARD_REVEALED, hidden)

    # -------------------------------------------------
    # Turno del dealer.
    # -------------------------------------------------

    everyone_bust = all(
        reference_score(cards) > 21
        for cards in players.values()
    )

    dispatch(engine, E.CONTINUE)

    while (
        not everyone_bust
        and reference_score(dealer) < 17
        and len(dealer) < 5
    ):

        assert engine.state == S.DEALER_WAIT_CARD

        assert engine.expected_recipient == "DEALER"

        assert engine.expected_card_number == (
            len(dealer) + 1
        )

        reject(engine, E.HIT)
        reject(engine, E.CARD_CONFIRMED, dealer[0])

        card = physical.pop()

        dispatch(engine, E.CARD_CONFIRMED, card)

        dealer.append(card)
        public_seen.add(card)

        verify_round_state(
            engine, physical, players, dealer,
            hidden, True, public_seen,
        )

        trace.append(engine.public_snapshot())

    assert engine.state == S.ROUND_RESULTS

    if everyone_bust:
        assert len(dealer) == 2

    else:
        assert (
            reference_score(dealer) >= 17
            or len(dealer) == 5
        )

    # -------------------------------------------------
    # Resultados independientes.
    # -------------------------------------------------

    snapshot = engine.public_snapshot()

    assert set(snapshot["results"]) == set(players)

    for name, cards in players.items():

        expected = reference_result(cards, dealer)

        result = snapshot["results"][name]

        actual = (
            result["outcome"],
            result["reason"],
            result["reward"],
        )

        assert actual == expected, (
            name, cards, dealer, actual, expected
        )

        assert result["player_total"] == reference_score(cards)

        assert result["dealer_total"] == reference_score(dealer)

        status = snapshot["players"][name]["status"]

        if reference_natural(cards):
            expected_status = "BLACKJACK"

        elif reference_score(cards) > 21:
            expected_status = "BUST"

        elif reference_score(cards) == 21:
            expected_status = "TWENTY_ONE"

        elif len(cards) == 4:
            expected_status = "CARD_LIMIT"

        else:
            expected_status = "STOOD"

        assert status == expected_status

        PLAYER_STATUS[status] += 1

        OUTCOMES[result["outcome"]] += 1
        REASONS[result["reason"]] += 1

        STATS["results"] += 1

    DEALER_STATUS[snapshot["dealer"]["status"]] += 1

    consumed = before_count - len(physical)

    assert consumed == (
        sum(len(cards) for cards in players.values())
        + len(dealer)
    )

    assert 2 * (len(players) + 1) <= consumed

    assert consumed <= 4 * len(players) + 5

    assert engine.public_unknown_cards == frozenset(physical)

    reject(engine, E.NEW_ROUND)
    reject(engine, E.CARD_CONFIRMED, dealer[0])

    trace.append(snapshot)

    dispatch(engine, E.CONTINUE)

    assert engine.state == S.ROUND_MENU

    assert engine.public_snapshot()["results"] == snapshot["results"]

    STATS["rounds"] += 1
    STATS["cards_consumed"] += consumed


def run_session(players, seed, nfc):

    rng = Random(seed)

    physical = DECK.copy()
    rng.shuffle(physical)

    public_seen = set()

    engine = new_engine(players)

    trace = []

    for number in range(1, ROUNDS + 1):

        assert engine.round_number == number

        assert engine.state == S.INITIAL_DEAL

        assert engine.public_snapshot()["results"] == {}

        assert engine.public_unknown_cards == frozenset(physical)

        play_round(
            engine, physical, rng,
            nfc, public_seen, trace,
        )

        if number == ROUNDS:
            break

        before = len(physical)

        dispatch(engine, E.NEW_ROUND)

        required = 4 * players + 5

        if before < required:

            assert engine.state == S.SHUFFLE_REQUIRED

            assert engine.round_number == number

            assert engine.remaining_count == before

            reject(engine, E.NEW_ROUND)

            dispatch(engine, E.SHUFFLE_CONFIRMED)

            physical = DECK.copy()
            rng.shuffle(physical)

            public_seen.clear()

            assert engine.remaining_count == 52

            STATS["shuffles"] += 1

        else:

            assert engine.state == S.INITIAL_DEAL

            assert engine.remaining_count == before

        assert engine.round_number == number + 1

        assert engine.deal_progress == 0

        trace.append(engine.public_snapshot())

    before_exit = engine.public_snapshot()

    dispatch(engine, E.EXIT)

    assert engine.state == S.SESSION_ENDED

    assert not engine.allowed_events

    assert engine.remaining_count == len(physical)

    assert engine.public_snapshot()["results"] == (
        before_exit["results"]
    )

    reject(engine, E.CONTINUE)
    reject(engine, E.NEW_ROUND)

    STATS["sessions"] += 1

    return trace


def main():

    start = perf_counter()

    print("===== GAME-04.8: VALIDACION INTEGRAL =====")

    print("Sesiones por configuracion:", SESSIONS)
    print("Rondas por sesion:", ROUNDS)

    for players in (1, 2, 3):

        print(f"\\n===== {players} JUGADOR(ES) =====")

        for seed in range(SESSIONS):

            reference = run_session(
                players, seed, nfc=False,
            )

            candidate = run_session(
                players, seed, nfc=True,
            )

            assert candidate == reference, (
                f"Diferencia publica: jugadores={players}, "
                f"seed={seed}"
            )

            STATS["equivalent_sessions"] += 1

        print("[OK] 100 sesiones sin NFC.")
        print("[OK] 100 sesiones con NFC simulado.")
        print("[OK] 100 pares de sesiones equivalentes.")
        print("[OK] 1000 rondas completas.")
        print(
            f"[OK] {1000 * players} "
            "resultados individuales correctos."
        )

    assert STATS["sessions"] == 600
    assert STATS["rounds"] == 3000
    assert STATS["results"] == 6000

    assert STATS["equivalent_sessions"] == 300

    assert set(STATES) == {
        state.value for state in S
    }

    print("\\n===== COBERTURA DE ESTADOS =====")

    for state in S:
        print(f"{state.value:<24} {STATES[state.value]}")

    print("\\n===== ESTADOS DE JUGADORES =====")

    for name, count in sorted(PLAYER_STATUS.items()):
        print(f"{name:<24} {count}")

    print("\\n===== ESTADOS DEL DEALER =====")

    for name, count in sorted(DEALER_STATUS.items()):
        print(f"{name:<24} {count}")

    print("\\n===== DISTRIBUCION DE RESULTADOS =====")

    for name, count in sorted(OUTCOMES.items()):
        print(f"{name:<24} {count}")

    print("\\n===== MOTIVOS DE RESULTADO =====")

    for name, count in sorted(REASONS.items()):
        print(f"{name:<24} {count}")

    print("\\n===== EVENTOS INVALIDOS RECHAZADOS =====")

    for name, count in sorted(REJECTED.items()):
        print(f"{name:<24} {count}")

    print("\\n===== RESUMEN FINAL =====")

    print("Sesiones completas:", STATS["sessions"])
    print("Rondas completas:", STATS["rounds"])
    print("Resultados correctos:", STATS["results"])
    print("Pares NFC equivalentes:", STATS["equivalent_sessions"])
    print("Eventos procesados:", STATS["events"])
    print("Eventos rechazados:", sum(REJECTED.values()))
    print("Estados comprobados:", STATS["state_checks"])
    print("Cartas consumidas:", STATS["cards_consumed"])
    print("Mezclas confirmadas:", STATS["shuffles"])

    print(f"Tiempo total: {perf_counter() - start:.3f} segundos")

    engine_path = ROOT / "src" / "blackjack" / "game_engine.py"

    print(
        "SHA256 game_engine.py:",
        sha256(engine_path.read_bytes()).hexdigest()
    )

    print("\\n[OK] VALIDACION INTEGRAL SUPERADA.")
    print("[OK] Motor central funcionalmente validado.")
    print("[OK] Informacion publica equivalente con y sin NFC.")


if __name__ == "__main__":
    main()
