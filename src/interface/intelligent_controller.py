"""
BLACKJACK PROTOTYPE

GAME-09.8.3
Controlador de publicacion inteligente.

Coordina los motores matematico y simbolico existentes.

No modifica GameEngine.
No ejecuta decisiones del jugador.
No accede a identidades privadas.
No utiliza servicios externos.
"""

from dataclasses import dataclass
from enum import Enum
from time import perf_counter

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState

from src.expert.intelligent_engine import (
    IntelligentEngine,
    IntelligentAnalysis,
    capture_public_context,
)

from src.expert.recommendation_engine import (
    RecommendationEngine,
    PlayerRecommendation,
)

from src.expert.explanation_engine import (
    ExplanationEngine,
    RecommendationExplanation,
)


class IntelligentStatus(str, Enum):

    INACTIVE = "INACTIVE"

    WAITING = "WAITING"

    BLOCKED = "BLOCKED"

    READY = "READY"

    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class IntelligentPublication:

    status: IntelligentStatus

    reason: str

    recommendation: PlayerRecommendation | None = None

    explanation: RecommendationExplanation | None = None

    elapsed_ms: float = 0.0

    reused: bool = False

    revision: int = 0

    @property
    def ready(self):

        return (
            self.status == IntelligentStatus.READY
            and self.recommendation is not None
            and self.explanation is not None
        )


@dataclass(frozen=True, slots=True)
class IntelligentStatistics:

    attempts: int

    analyses: int

    reuses: int

    failures: int

    invalidations: int

    total_analysis_ms: float

    last_analysis_ms: float

    max_analysis_ms: float

    @property
    def average_analysis_ms(self):

        if self.analyses == 0:

            return 0.0

        return (
            self.total_analysis_ms / self.analyses
        )


@dataclass(frozen=True, slots=True)
class _CachedAnalysis:

    analysis: IntelligentAnalysis

    recommendation: PlayerRecommendation

    explanation: RecommendationExplanation

    elapsed_ms: float


class IntelligentController:

    """Publica recomendaciones solamente en contextos validos.

    Debe utilizarse desde el mismo hilo que administra
    GameEngine y sus controladores.

    Los permisos de confirmacion y reconciliacion
    deben obtenerse de los controladores oficiales.

    No sustituye las protecciones de HIT/STAND.
    """

    def __init__(self):

        # Inicializacion diferida:
        # un fallo de Prolog no impide abrir la partida.

        self._intelligence = None

        self._recommendations = None

        self._explanations = None

        self._game = None

        self._cache = None

        self._failure_context = None

        self._failure_message = ""

        self._revision = 0

        self._attempts = 0

        self._analyses = 0

        self._reuses = 0

        self._failures = 0

        self._invalidations = 0

        self._total_ms = 0.0

        self._last_ms = 0.0

        self._max_ms = 0.0

        self._publication = IntelligentPublication(
            status=IntelligentStatus.INACTIVE,
            reason="No existe un contexto de decision.",
        )

    @property
    def publication(self):

        """Ultima publicacion producida por update().

        La interfaz debe llamar update() antes de mostrarla.
        """

        return self._publication

    @property
    def statistics(self):

        return IntelligentStatistics(

            attempts=self._attempts,

            analyses=self._analyses,

            reuses=self._reuses,

            failures=self._failures,

            invalidations=self._invalidations,

            total_analysis_ms=self._total_ms,

            last_analysis_ms=self._last_ms,

            max_analysis_ms=self._max_ms,

        )

    def _hide(
        self,
        status,
        reason,
    ):

        self._publication = IntelligentPublication(

            status=status,

            reason=reason,

            revision=self._revision,

        )

        return self._publication

    def _discard(self):

        """Elimina resultados y fallos del contexto anterior."""

        if (
            self._cache is not None
            or self._failure_context is not None
        ):

            self._invalidations += 1

        self._cache = None

        self._failure_context = None

        self._failure_message = ""

    def invalidate(
        self,
        reason="Contexto inteligente invalidado.",
    ):

        """Invalida la recomendacion y permite un calculo nuevo."""

        self._discard()

        return self._hide(

            IntelligentStatus.WAITING,

            str(reason),

        )

    def reset(self):

        """Desvincula la partida y elimina el contexto vigente.

        Las estadisticas acumuladas se conservan.
        """

        self._discard()

        self._game = None

        if self._intelligence is not None:

            self._intelligence.clear_cache()

        return self._hide(

            IntelligentStatus.INACTIVE,

            "Controlador reiniciado.",

        )

    def _initialize_engines(self):

        if self._intelligence is None:

            self._intelligence = IntelligentEngine()

        if self._recommendations is None:

            self._recommendations = RecommendationEngine()

        if self._explanations is None:

            self._explanations = ExplanationEngine()

    def _publish_cached(
        self,
        game,
        *,
        reused,
    ):

        cache = self._cache

        if cache is None:

            raise RuntimeError(
                "No existe un analisis almacenado."
            )

        # Verificar vigencia antes de cada publicacion.

        cache.analysis.verify_current(game)

        if reused:

            self._reuses += 1

        self._publication = IntelligentPublication(

            status=IntelligentStatus.READY,

            reason="Analisis inteligente vigente.",

            recommendation=cache.recommendation,

            explanation=cache.explanation,

            elapsed_ms=cache.elapsed_ms,

            reused=reused,

            revision=self._revision,

        )

        return self._publication

    def _fail(
        self,
        context,
        error,
    ):

        self._cache = None

        self._failures += 1

        self._failure_context = context

        self._failure_message = (
            type(error).__name__
            + ": "
            + str(error)
        )

        return self._hide(

            IntelligentStatus.ERROR,

            self._failure_message,

        )

    def update(
        self,
        game,
        *,
        confirmed,
        reconciled,
        mismatches=(),
        recovery_active=False,
        session_blocked=False,
    ):

        """Actualiza la publicacion inteligente.

        confirmed:
            Resultado oficial de HandConfirmationController.

        reconciled:
            Evidencia visual completa y coincidente.

        mismatches:
            Jugadores con discrepancias estables.

        recovery_active:
            Indica una recuperacion en curso.

        session_blocked:
            Indica bloqueo general, error critico o
            aceptacion terminal pendiente.

        Los argumentos visuales y de confirmacion deben
        corresponder al contexto actual del mismo game.
        """

        # Ocultar resultados antes de cualquier validacion.

        self._hide(

            IntelligentStatus.WAITING,

            "Validando contexto inteligente.",

        )

        if not isinstance(game, GameEngine):

            self._discard()

            self._game = None

            raise TypeError(
                "Se esperaba GameEngine."
            )

        for name, value in (

            ("confirmed", confirmed),

            ("reconciled", reconciled),

            ("recovery_active", recovery_active),

            ("session_blocked", session_blocked),

        ):

            if type(value) is not bool:

                self._discard()

                raise ValueError(
                    name + " debe ser booleano."
                )

        if not isinstance(mismatches, tuple):

            self._discard()

            raise ValueError(
                "Las discrepancias deben ser una tupla."
            )

        if any(
            not isinstance(name, str)
            for name in mismatches
        ):

            self._discard()

            raise ValueError(
                "Identificadores de discrepancia invalidos."
            )

        if len(set(mismatches)) != len(mismatches):

            self._discard()

            raise ValueError(
                "Discrepancias duplicadas."
            )

        if reconciled and mismatches:

            self._discard()

            raise ValueError(
                "La reconciliacion contradice las discrepancias."
            )

        # Una reconstruccion puede reemplazar GameEngine.
        # No transferir automaticamente el analisis anterior.

        if game is not self._game:

            self._discard()

            self._game = game

        if session_blocked or recovery_active:

            self._discard()

            return self._hide(

                IntelligentStatus.BLOCKED,

                "Sesion bloqueada o recuperacion activa.",

            )

        if (
            game.state != GameState.PLAYER_TURN
            or game.dealer_revealed
        ):

            self._discard()

            return self._hide(

                IntelligentStatus.INACTIVE,

                "No corresponde analizar un jugador.",

            )

        # Comprobar vigencia incluso cuando la publicacion
        # debe permanecer suspendida temporalmente.

        if self._cache is not None:

            try:

                self._cache.analysis.verify_current(
                    game
                )

            except Exception:

                self._discard()

        if self._failure_context is not None:

            try:

                self._failure_context.verify_current(
                    game
                )

            except Exception:

                self._discard()

        if mismatches:

            players = game.public_snapshot()["players"]

            if any(
                name not in players
                for name in mismatches
            ):

                self._discard()

                raise ValueError(
                    "Discrepancia de jugador inexistente."
                )

            return self._hide(

                IntelligentStatus.BLOCKED,

                "Discrepancia visual: "
                + ", ".join(mismatches),

            )

        if not confirmed:

            self._discard()

            return self._hide(

                IntelligentStatus.WAITING,

                "Esperando confirmacion de la mano.",

            )

        if not reconciled:

            return self._hide(

                IntelligentStatus.WAITING,

                "Esperando evidencia visual estable.",

            )

        if self._failure_context is not None:

            # Evitar repetir una consulta fallida
            # en cada fotograma del mismo contexto.

            return self._hide(

                IntelligentStatus.ERROR,

                self._failure_message,

            )

        if self._cache is not None:

            return self._publish_cached(

                game,

                reused=True,

            )

        # No se ejecuta ningun motor inteligente
        # hasta satisfacer todas las protecciones.

        try:

            context = capture_public_context(
                game
            )

        except Exception as error:

            self._failures += 1

            return self._hide(

                IntelligentStatus.ERROR,

                type(error).__name__
                + ": "
                + str(error),

            )

        self._attempts += 1

        started = perf_counter()

        try:

            self._initialize_engines()

            analysis = self._intelligence.analyze(
                game
            )

            context.verify_current(game)

            analysis.verify_current(game)

            recommendation = (
                self._recommendations.build_current(

                    analysis,

                    game,

                )
            )

            explanation = (
                self._explanations.explain(
                    recommendation
                )
            )

            # Verificaciones finales antes de publicar.

            context.verify_current(game)

            analysis.verify_current(game)

            if (
                recommendation.active_player
                != context.active_player
                or recommendation.round_number
                    != context.round_number
                or recommendation.player_cards
                    != context.player_cards
                or recommendation.dealer_visible
                    != context.dealer_visible
                or recommendation.remaining_count
                    != context.remaining_count
                or recommendation.unknown_count
                    != context.unknown_count
                or recommendation.legal_actions
                    != context.legal_actions
                or recommendation.action
                    not in context.legal_actions
                or explanation.action
                    != recommendation.action
            ):

                raise RuntimeError(
                    "Publicacion inteligente inconsistente."
                )

            elapsed = (
                perf_counter() - started
            ) * 1000

            self._cache = _CachedAnalysis(

                analysis=analysis,

                recommendation=recommendation,

                explanation=explanation,

                elapsed_ms=elapsed,

            )

            self._revision += 1

            publication = self._publish_cached(

                game,

                reused=False,

            )

        except Exception as error:

            return self._fail(

                context,

                error,

            )

        self._analyses += 1

        self._total_ms += elapsed

        self._last_ms = elapsed

        self._max_ms = max(

            self._max_ms,

            elapsed,

        )

        return publication
