"""Vocabulario contextual de BlackJack21."""

COMMANDS = {
    "si": "YES",
    "no": "NO",
    "uno": "PLAYERS_1",
    "dos": "PLAYERS_2",
    "tres": "PLAYERS_3",
    "hit": "HIT",
    "comer": "HIT",
    "stay": "STAY",
    "plantarse": "STAY"
}

ALLOWED_WORDS = {
    "WELCOME": ("si", "no"),
    "SELECT_PLAYERS": ("uno", "dos", "tres"),
    "CONFIRM_START": ("si", "no"),
    "PLAYER_TURN": ("hit", "comer", "stay", "plantarse"),
    "ROUND_MENU": ("si", "no")
}


def allowed_words(state, decision_allowed=False, clearing=False):
    if clearing:
        return ()

    state = getattr(state, "value", state)

    if state == "PLAYER_TURN" and not decision_allowed:
        return ()

    return ALLOWED_WORDS.get(state, ())


def resolve_command(word, state, decision_allowed=False, clearing=False):
    word = str(word).strip().lower().replace("í", "i")

    allowed = allowed_words(
        state,
        decision_allowed,
        clearing
    )

    if word not in allowed:
        return None

    return COMMANDS.get(word)
