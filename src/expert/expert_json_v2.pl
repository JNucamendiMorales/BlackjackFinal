% ============================================================
% BLACKJACK FINAL
% CAPA DE COMUNICACION JSON V2
%
% GAME-06.6.2
%
% Convierte inferencias simbolicas a estructuras JSON.
% No modifica las reglas del sistema experto.
% No utiliza servicios externos ni conexiones de red.
% ============================================================

:- use_module(library(http/json)).

:- ensure_loaded('blackjack_rules_v2.pl').


% ============================================================
% 1. NORMALIZACION DE RANGOS
% ============================================================

% Los rangos se representan mediante cadenas uniformes
% compatibles con las etiquetas de Python y CNN52.

rango_json(Rango, Texto) :-
    rango_valido(Rango),

    (
        integer(Rango)
    ->
        number_string(Rango, Texto)
    ;
        atom_string(Rango, Original),
        string_upper(Original, Texto)
    ).


% ============================================================
% 2. ESCENARIOS DEL JUGADOR
% ============================================================

escenario_jugador_json(
    escenario(
        Rango,
        Valor,
        Cantidad,
        Puntuacion,
        Cambio,
        Tipo,
        Estado
    ),
    JSON
) :-
    rango_json(Rango, RangoJSON),

    JSON = _{
        rango:RangoJSON,
        valor:Valor,
        cantidad:Cantidad,
        puntuacion:Puntuacion,
        cambio:Cambio,
        tipo:Tipo,
        estado:Estado
    }.


% ============================================================
% 3. DECISIONES DEL DEALER
% ============================================================

% Todas las decisiones tienen la misma estructura.
% null indica ausencia de un motivo terminal o de error.

decision_dealer_json(
    pedir,
    _{
        accion:pedir,
        motivo:null
    }
).

decision_dealer_json(
    plantarse,
    _{
        accion:plantarse,
        motivo:null
    }
).

decision_dealer_json(
    finalizar(Motivo),
    _{
        accion:finalizar,
        motivo:Motivo
    }
) :-
    atom(Motivo).

decision_dealer_json(
    error(Motivo),
    _{
        accion:error,
        motivo:Motivo
    }
) :-
    atom(Motivo).


% ============================================================
% 4. ESCENARIOS DEL DEALER
% ============================================================

escenario_dealer_json(
    escenario_dealer(
        Rango,
        Valor,
        Cantidad,
        Puntuacion,
        Tipo,
        Estado,
        Decision
    ),
    JSON
) :-
    rango_json(Rango, RangoJSON),

    decision_dealer_json(
        Decision,
        DecisionJSON
    ),

    JSON = _{
        rango:RangoJSON,
        valor:Valor,
        cantidad:Cantidad,
        puntuacion:Puntuacion,
        tipo:Tipo,
        estado:Estado,
        decision:DecisionJSON
    }.


% ============================================================
% 5. SERIALIZACION DEL JUGADOR
% ============================================================

jugador_json(Jugador, JSON) :-
    get_dict(cartas, Jugador, Cartas),

    maplist(
        rango_json,
        Cartas,
        CartasJSON
    ),

    get_dict(
        escenarios,
        Jugador,
        Escenarios
    ),

    maplist(
        escenario_jugador_json,
        Escenarios,
        EscenariosJSON
    ),

    put_dict(
        _{
            cartas:CartasJSON,
            escenarios:EscenariosJSON
        },
        Jugador,
        JSON
    ).


% ============================================================
% 6. SERIALIZACION DEL DEALER
% ============================================================

comparacion_json(no_aplica, null) :-
    !.

comparacion_json(Comparacion, Comparacion) :-
    is_dict(Comparacion).


dealer_json(Dealer, JSON) :-
    get_dict(visible, Dealer, Visible),

    rango_json(Visible, VisibleJSON),

    get_dict(
        escenarios,
        Dealer,
        Escenarios
    ),

    maplist(
        escenario_dealer_json,
        Escenarios,
        EscenariosJSON
    ),

    get_dict(
        comparacion,
        Dealer,
        Comparacion
    ),

    comparacion_json(
        Comparacion,
        ComparacionJSON
    ),

    put_dict(
        _{
            visible:VisibleJSON,
            escenarios:EscenariosJSON,
            comparacion:ComparacionJSON
        },
        Dealer,
        JSON
    ).


% ============================================================
% 7. SERIALIZACION DEL ANALISIS COMPLETO
% ============================================================

analisis_a_json(Analisis, JSON) :-
    is_dict(Analisis),

    get_dict(jugador, Analisis, Jugador),

    jugador_json(
        Jugador,
        JugadorJSON
    ),

    get_dict(dealer, Analisis, Dealer),

    dealer_json(
        Dealer,
        DealerJSON
    ),

    get_dict(baraja, Analisis, Baraja),

    get_dict(conjunto, Analisis, Conjunto),

    JSON = _{
        version_esquema:2,
        jugador:JugadorJSON,
        dealer:DealerJSON,
        baraja:Baraja,
        conjunto:Conjunto
    }.


% ============================================================
% 8. CONSULTA PRINCIPAL SERIALIZABLE
% ============================================================

analisis_json(
    Cartas,
    Visible,
    Disponibilidad,
    Restantes,
    TurnoActivo,
    JSON
) :-
    analisis_conjunto(
        Cartas,
        Visible,
        Disponibilidad,
        Restantes,
        TurnoActivo,
        Analisis
    ),

    analisis_a_json(
        Analisis,
        JSON
    ).


% ============================================================
% 9. EMISION DE JSON A PYTHON
% ============================================================

% stdout contiene exclusivamente la respuesta JSON.

emitir_analisis_json(
    Cartas,
    Visible,
    Disponibilidad,
    Restantes,
    TurnoActivo
) :-
    analisis_json(
        Cartas,
        Visible,
        Disponibilidad,
        Restantes,
        TurnoActivo,
        JSON
    ),

    json_write_dict(
        current_output,
        JSON,
        [width(0)]
    ),

    nl.
