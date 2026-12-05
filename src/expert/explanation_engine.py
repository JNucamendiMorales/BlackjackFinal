"""
BLACKJACK
GAME-08.3 - Generador de explicaciones dinamicas.

Utiliza recomendaciones previamente calculadas.
No modifica el motor central.
No ejecuta acciones.
No consulta Prolog.
No recalcula distribuciones.
"""

from dataclasses import dataclass, asdict

from src.expert.recommendation_engine import PlayerRecommendation


@dataclass(frozen=True, slots=True)
class RecommendationExplanation:

    action: str
    reason_codes: tuple[str, ...]

    brief: str
    normal: str
    detailed: str

    def as_dict(self):
        return asdict(self)


class ExplanationEngine:

    @staticmethod
    def _percent(value):

        if value is None:
            return "No aplica"

        return f"{value * 100:.2f}%"

    @staticmethod
    def _format_ranks(ranks):

        if not ranks:
            return ""

        if len(ranks) == 1:
            return ranks[0]

        return ", ".join(ranks[:-1]) + " y " + ranks[-1]

    @staticmethod
    def _singular_rank(rank):

        labels = {
            "A": "Un as",
            "J": "Una jota",
            "Q": "Una reina",
            "K": "Un rey",
        }

        return labels.get(rank, "Un " + rank)

    def _rank_sentence(self, ranks, singular, plural):

        if len(ranks) == 1:

            return (
                self._singular_rank(ranks[0])
                + " "
                + singular
            )

        return (
            "Las cartas de rango "
            + self._format_ranks(ranks)
            + " "
            + plural
        )

    def _scenario_explanations(self, recommendation):

        summary = recommendation.scenarios

        reasons = []
        sentences = []
        details = []

        if not summary.available:

            return reasons, sentences, details

        if summary.safe_ranks:

            reasons.append("SAFE_RANKS_AVAILABLE")

        if summary.improve_ranks:

            reasons.append("SCORE_INCREASE_AVAILABLE")

            sentences.append(
                self._rank_sentence(
                    summary.improve_ranks,
                    "aumentaría tu puntuación sin superar 21.",
                    "aumentarían tu puntuación sin superar 21.",
                )
            )

        if summary.reach_21_ranks:

            reasons.append("REACH_21_AVAILABLE")

            sentences.append(
                "Puedes alcanzar exactamente 21 con: "
                + self._format_ranks(summary.reach_21_ranks)
                + ". La probabilidad es del "
                + self._percent(
                    recommendation.risk.reach_21_probability
                )
                + "."
            )

        if summary.bust_ranks:

            reasons.append("BUST_RANKS_AVAILABLE")

            sentences.append(
                self._rank_sentence(
                    summary.bust_ranks,
                    "provocaría un exceso inmediato.",
                    "provocarían un exceso inmediato.",
                )
            )

        if summary.decrease_ranks:

            reasons.append("SCORE_DECREASE_AVAILABLE")

            sentence = (
                self._rank_sentence(
                    summary.decrease_ranks,
                    "disminuiría tu puntuación",
                    "disminuirían tu puntuación",
                )
            )

            if recommendation.hand_type == "blanda":

                sentence += (
                    " debido al reajuste del valor del as"
                )

            sentences.append(sentence + ".")

        if summary.same_ranks:

            reasons.append("SCORE_UNCHANGED_AVAILABLE")

            sentences.append(
                self._rank_sentence(
                    summary.same_ranks,
                    "mantendría tu puntuación actual.",
                    "mantendrían tu puntuación actual.",
                )
            )

        details.extend([
            "",
            "ESCENARIOS HIPOTÉTICOS AL PEDIR CARTA",
            "Las cantidades incluyen las identidades desconocidas, "
            "entre ellas la carta oculta del dealer.",
            "",
        ])

        effect_labels = {
            "mejora": "Aumento sin exceso",
            "disminucion": "Disminución",
            "igualdad": "Sin cambio",
            "exceso": "Exceso inmediato",
        }

        for scenario in summary.scenarios:

            effect = effect_labels[scenario.effect]

            details.append(
                f"{scenario.rank}: "
                f"{scenario.count} cartas desconocidas | "
                f"Probabilidad: {self._percent(scenario.probability)} | "
                f"Total: {scenario.resulting_total} | "
                f"Mano: {scenario.resulting_hand_type} | "
                f"Consecuencia: {effect} | "
                f"Estado: {scenario.state}"
            )

        details.extend([
            "",
            "RESUMEN DE CONSECUENCIAS INMEDIATAS",
            "Sin exceso: "
            + self._percent(
                recommendation.risk.safe_probability
            ),
            "Exceso: "
            + self._percent(
                recommendation.risk.bust_probability
            ),
            "Aumento de puntuación sin exceso: "
            + self._percent(
                recommendation.risk.improve_probability
            ),
            "Disminución de puntuación: "
            + self._percent(
                recommendation.risk.decrease_probability
            ),
            "Sin cambio de puntuación: "
            + self._percent(
                recommendation.risk.same_probability
            ),
            "Alcanzar exactamente 21: "
            + self._percent(
                recommendation.risk.reach_21_probability
            ),
            "",
            "Alcanzar 21 forma parte de los escenarios seguros "
            "y no constituye una categoría adicional independiente.",
            "Aumentar la puntuación no equivale necesariamente "
            "a mejorar el valor esperado.",
        ])

        return reasons, sentences, details

    @staticmethod
    def _risk_level(probability):

        if probability is None:
            return None

        if not 0 <= probability <= 1:
            raise ValueError("Probabilidad de exceso invalida.")

        if probability == 0:
            return "RISK_NONE"

        if probability < 0.25:
            return "RISK_LOW"

        if probability < 0.50:
            return "RISK_MODERATE"

        if probability < 0.75:
            return "RISK_HIGH"

        if probability < 1:
            return "RISK_VERY_HIGH"

        return "RISK_CERTAIN"

    def _contextual_presentation(self, r):

        codes = []

        risk = r.risk.bust_probability

        risk_level = self._risk_level(risk)

        if risk_level is not None:
            codes.append(risk_level)

        dealer_rank = r.dealer_visible.rsplit("_", 1)[0]

        dealer_names = {
            "A": "un as",
            "J": "una jota",
            "Q": "una reina",
            "K": "un rey",
        }

        dealer_label = dealer_names.get(
            dealer_rank,
            "un " + dealer_rank,
        )

        hand_label = (
            "una mano blanda de"
            if r.hand_type == "blanda"
            else ""
        )

        if hand_label:

            introduction = (
                f"Tienes {hand_label} {r.player_total} puntos "
                f"frente a {dealer_label}."
            )

        else:

            introduction = (
                f"Tienes {r.player_total} puntos "
                f"frente a {dealer_label}."
            )

        sentences = [introduction]

        if not r.hit_available:

            brief = (
                "Plántate. Es la única acción disponible."
            )

            sentences.append(
                "No puedes pedir otra carta en este contexto. "
                "Plantarse es la única acción disponible."
            )

            return codes, brief, " ".join(sentences)

        if r.is_tie:

            brief = (
                "Ambas opciones son equivalentes según el valor esperado. "
                "Se sugiere plantarse."
            )

            sentences.append(
                "Las dos acciones tienen valores esperados equivalentes "
                "dentro de la tolerancia matemática del sistema. "
                "Se sugiere plantarse como criterio de desempate."
            )

            if risk == 1:

                brief += (
                    " Pedir provocaría un exceso inevitable."
                )

                sentences.append(
                    "Cualquier carta posible haría que superaras 21."
                )

            elif risk is not None and risk > 0:

                sentences.append(
                    f"Pedir presenta un riesgo inmediato del "
                    f"{self._percent(risk)} de superar 21."
                )

                if risk >= 0.50:

                    brief += (
                        " Pedir presenta un riesgo elevado."
                    )

            return codes, brief, " ".join(sentences)

        selected = (
            r.hit if r.action == "pedir" else r.stand
        )

        alternative = (
            r.stand if r.action == "pedir" else r.hit
        )

        tolerance = 1e-12

        higher_win = (
            selected.win_probability
            > alternative.win_probability + tolerance
        )

        lower_win = (
            selected.win_probability
            < alternative.win_probability - tolerance
        )

        lower_loss = (
            selected.loss_probability
            < alternative.loss_probability - tolerance
        )

        small_advantage = (
            r.ev_difference is not None
            and tolerance < abs(r.ev_difference) <= 0.01
        )

        if small_advantage:
            codes.append("SMALL_EV_ADVANTAGE")

        if r.action == "pedir":

            sentences.append(
                "Te recomiendo pedir carta."
            )

            if risk == 0:

                if r.risk.improve_probability >= 1 - tolerance:

                    brief = (
                        "Pide carta. Puedes aumentar tu puntuación "
                        "sin riesgo inmediato de pasarte."
                    )

                    sentences.append(
                        "Todas las cartas posibles aumentarían "
                        "tu puntuación sin superar 21."
                    )

                elif r.hand_type == "blanda":

                    brief = (
                        "Pide carta. Tu as puede ajustar su valor "
                        "para evitar un exceso inmediato."
                    )

                    sentences.append(
                        "El valor flexible del as permite recibir "
                        "otra carta sin superar 21."
                    )

                else:

                    brief = (
                        "Pide carta. No existe riesgo inmediato "
                        "de superar 21."
                    )

                    sentences.append(
                        "Puedes recibir una carta sin exceder 21."
                    )

            else:

                if lower_win and lower_loss:

                    brief = (
                        "Pide carta. Aunque puedes pasarte, "
                        "esta opción reduce la probabilidad final de perder."
                    )

                elif higher_win:

                    brief = (
                        "Pide carta. El modelo estima una mayor "
                        "probabilidad final de victoria."
                    )

                else:

                    brief = (
                        "Pide carta. El modelo encuentra un "
                        "mejor balance esperado."
                    )

                sentences.append(
                    f"Existe un riesgo inmediato del "
                    f"{self._percent(risk)} de superar 21."
                )

        else:

            sentences.append(
                "Te recomiendo plantarte."
            )

            if risk == 0:

                codes.append("STAND_DESPITE_SAFE_HIT")

                brief = (
                    "Plántate. Aunque puedes pedir sin pasarte "
                    "inmediatamente, conservar tu mano ofrece "
                    "un mejor balance esperado."
                )

                sentences.append(
                    "Aunque la siguiente carta no provocaría "
                    "un exceso inmediato, conservar tu mano "
                    "ofrece un mejor valor esperado."
                )

            elif risk == 1:

                brief = (
                    "Plántate. Cualquier carta posible "
                    "haría que superaras 21."
                )

                sentences.append(
                    "Pedir otra carta provocaría un exceso inevitable."
                )

            elif risk >= 0.50:

                brief = (
                    f"Plántate. Tienes {r.player_total} puntos "
                    "y pedir presenta un riesgo elevado."
                )

                sentences.append(
                    f"Pedir otra carta implica un riesgo inmediato "
                    f"del {self._percent(risk)} de superar 21."
                )

            else:

                brief = (
                    "Plántate. Conservar tu mano ofrece "
                    "un mejor balance esperado."
                )

                sentences.append(
                    "Conservar tu mano ofrece un mejor "
                    "valor esperado que pedir."
                )

        action_label = (
            "Pedir carta"
            if r.action == "pedir"
            else "Plantarse"
        )

        if higher_win:

            sentences.append(
                f"{action_label} aumenta tu probabilidad final "
                f"de victoria del "
                f"{self._percent(alternative.win_probability)} "
                f"al {self._percent(selected.win_probability)}."
            )

        elif lower_win and lower_loss:

            sentences.append(
                f"{action_label} reduce la probabilidad final "
                f"de derrota del "
                f"{self._percent(alternative.loss_probability)} "
                f"al {self._percent(selected.loss_probability)}, "
                f"aunque también disminuye la probabilidad "
                f"de victoria."
            )

        elif lower_loss:

            sentences.append(
                f"{action_label} reduce tu probabilidad final "
                f"de derrota al "
                f"{self._percent(selected.loss_probability)}."
            )

        else:

            sentences.append(
                "La recomendación se basa en el mejor balance "
                "esperado de victorias, derrotas y empates."
            )

        if small_advantage:

            if risk == 1:

                # No ocultar el exceso inevitable.
                brief += (
                    " La ventaja estimada es pequeña."
                )

            elif risk is not None and risk >= 0.50:

                brief = (
                    "Pide carta. La ventaja estimada es pequeña "
                    "y existe un riesgo elevado de pasarte."
                    if r.action == "pedir"
                    else
                    "Plántate. La ventaja estimada es pequeña "
                    "y pedir presenta un riesgo elevado."
                )

            else:

                brief = (
                    "Pide carta. La ventaja estimada es pequeña."
                    if r.action == "pedir"
                    else
                    "Plántate. La ventaja estimada es pequeña."
                )

            sentences.append(
                "La diferencia de valor esperado entre "
                "ambas opciones es pequeña."
            )

        if not r.reference_agrees:

            sentences.append(
                f"La estrategia de referencia sugiere "
                f"{r.reference_action}, pero la evaluación "
                f"matemática favorece {r.action}."
            )

        ranks = r.scenarios.reach_21_ranks

        if r.action == "pedir" and ranks:

            if ranks == ("A",):

                sentences.append(
                    "Con un as alcanzarías exactamente 21."
                )

            elif len(ranks) == 1:

                sentences.append(
                    f"Con un {ranks[0]} alcanzarías exactamente 21."
                )

            else:

                sentences.append(
                    "Podrías alcanzar exactamente 21 con "
                    + self._format_ranks(ranks)
                    + "."
                )

        if r.best_expected_value < -tolerance:

            sentences.append(
                "La situación sigue siendo desfavorable "
                "incluso con la opción recomendada."
            )

        return codes, brief, " ".join(sentences)

    def explain(self, recommendation):

        if not isinstance(recommendation, PlayerRecommendation):
            raise TypeError(
                "Se esperaba PlayerRecommendation."
            )

        r = recommendation

        if r.action not in r.legal_actions:
            raise ValueError(
                "La accion recomendada no es legal."
            )

        reasons = []
        sentences = []

        if not r.hit_available:

            reasons.append("ONLY_STAND_AVAILABLE")

            brief = "Plántate. No puedes pedir otra carta."

            sentences.append(
                "Plantarse es la única acción disponible."
            )

        elif r.is_tie:

            reasons.append("EV_TIE")

            brief = (
                "Ambas opciones tienen un valor esperado equivalente. "
                "Se sugiere plantarse."
            )

            sentences.append(
                "Pedir y plantarse tienen valores esperados equivalentes "
                "dentro de la tolerancia matemática del sistema."
            )

        elif r.action == "pedir":

            reasons.append("HIT_HIGHER_EV")

            brief = (
                "Pide carta. Esta opción ofrece un mejor valor esperado."
            )

            sentences.append(
                "Pedir carta ofrece un mejor valor esperado "
                "que plantarse."
            )

        elif r.action == "plantarse":

            reasons.append("STAND_HIGHER_EV")

            brief = (
                "Plántate. Conservar tu mano ofrece un mejor valor esperado."
            )

            sentences.append(
                "Conservar tu mano ofrece un mejor valor esperado "
                "que pedir otra carta."
            )

        else:

            raise ValueError(
                "Accion desconocida."
            )

        if r.hand_type == "blanda":

            reasons.append("SOFT_HAND")

            sentences.append(
                "Tu mano es blanda: un as puede pasar de valer 11 "
                "a valer 1 si es necesario."
            )

        if r.hit_available:

            risk = r.risk.bust_probability

            if risk is None:
                raise ValueError(
                    "Falta la probabilidad de exceso."
                )

            if risk == 0:

                reasons.append("NO_IMMEDIATE_BUST")

                sentences.append(
                    "La siguiente carta no puede hacer que superes 21 "
                    "según las cartas desconocidas disponibles."
                )

            elif risk == 1:

                reasons.append("CERTAIN_IMMEDIATE_BUST")

                sentences.append(
                    "Cualquier carta disponible haría que superaras 21."
                )

            else:

                reasons.append("IMMEDIATE_BUST_RISK")

                sentences.append(
                    f"Al pedir una carta existe un riesgo inmediato "
                    f"del {self._percent(risk)} de superar 21."
                )

            selected = (
                r.hit if r.action == "pedir" else r.stand
            )

            alternative = (
                r.stand if r.action == "pedir" else r.hit
            )

            if not r.is_tie:

                tolerance = 1e-12

                if (
                    selected.win_probability
                    < alternative.win_probability - tolerance
                ):

                    reasons.append("LOWER_WIN_PROBABILITY")

                    sentences.append(
                        f"La opción recomendada reduce la probabilidad "
                        f"final de victoria del "
                        f"{self._percent(alternative.win_probability)} "
                        f"al {self._percent(selected.win_probability)}."
                    )

                elif (
                    selected.win_probability
                    > alternative.win_probability + tolerance
                ):

                    reasons.append("HIGHER_WIN_PROBABILITY")

                    sentences.append(
                        f"La opción recomendada aumenta la probabilidad "
                        f"final de victoria del "
                        f"{self._percent(alternative.win_probability)} "
                        f"al {self._percent(selected.win_probability)}."
                    )

                if (
                    selected.loss_probability
                    < alternative.loss_probability - tolerance
                ):

                    reasons.append("LOWER_LOSS_PROBABILITY")

                    selected_label = (
                        "Pedir carta"
                        if r.action == "pedir"
                        else "Plantarse"
                    )

                    sentences.append(
                        f"{selected_label} reduce la probabilidad "
                        f"final de derrota del "
                        f"{self._percent(alternative.loss_probability)} "
                        f"al {self._percent(selected.loss_probability)}."
                    )

                if (
                    selected.push_probability
                    > alternative.push_probability + tolerance
                ):

                    reasons.append("HIGHER_PUSH_PROBABILITY")

                    sentences.append(
                        f"La opción recomendada aumenta la probabilidad "
                        f"final de empate del "
                        f"{self._percent(alternative.push_probability)} "
                        f"al {self._percent(selected.push_probability)}."
                    )

        if not r.reference_agrees:

            reasons.append("REFERENCE_DISAGREEMENT")

        if r.best_expected_value < -1e-12:

            reasons.append("NEGATIVE_BEST_EV")

            sentences.append(
                "La situación sigue siendo desfavorable, incluso "
                "al elegir la opción recomendada."
            )

        scenario_reasons, scenario_sentences, scenario_details = (
            self._scenario_explanations(r)
        )

        reasons.extend(scenario_reasons)

        sentences.extend(scenario_sentences)

        normal = (
            f"Tienes {r.player_total} puntos. "
            + " ".join(sentences)
        )

        details = [
            normal,
            "",
            f"Jugador: {r.active_player}",
            f"Ronda: {r.round_number}",
            f"Cartas: {', '.join(r.player_cards)}",
            f"Tipo de mano: {r.hand_type}",
            f"Dealer visible: {r.dealer_visible}",
            f"Cartas restantes: {r.remaining_count}",
            f"Identidades desconocidas: {r.unknown_count}",
            "",
        ]

        for evaluation in (r.hit, r.stand):

            if evaluation is None:
                continue

            details.extend([
                f"Acción: {evaluation.action}",
                f"Victoria: {self._percent(evaluation.win_probability)}",
                f"Derrota: {self._percent(evaluation.loss_probability)}",
                f"Empate: {self._percent(evaluation.push_probability)}",
                f"Valor esperado: {evaluation.expected_value:+.6f}",
                "",
            ])

        if r.ev_difference is not None:

            details.append(
                f"Diferencia EV (pedir - plantarse): "
                f"{r.ev_difference:+.6f}"
            )

        details.append(
            "Probabilidad de Blackjack natural del dealer: "
            + self._percent(r.dealer_blackjack_probability)
        )

        details.append(
            f"Estrategia de referencia: {r.reference_action}"
        )

        if not r.reference_agrees:

            details.append(
                "La decisión matemática tiene prioridad sobre "
                "la estrategia de referencia."
            )

        details.extend([
            "",
            "El valor esperado utiliza +1 para victoria, "
            "-1 para derrota y 0 para empate.",
            "Las probabilidades corresponden al modelo matemático "
            "y no garantizan el resultado de la partida.",
        ])

        details.extend(scenario_details)

        contextual_codes, brief, normal = (
            self._contextual_presentation(r)
        )

        reasons.extend(contextual_codes)

        return RecommendationExplanation(
            action=r.action,
            reason_codes=tuple(reasons),
            brief=brief,
            normal=normal,
            detailed=chr(10).join(details),
        )
