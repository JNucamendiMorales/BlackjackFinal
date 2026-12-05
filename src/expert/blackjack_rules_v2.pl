% ============================================================
% BLACKJACK FINAL
% SISTEMA EXPERTO PROLOG V2
%
% GAME-06.3
% Hechos y predicados fundamentales.
%
% No utiliza modelos preentrenados ni APIs externas.
% ============================================================


% ============================================================
% 1. CONOCIMIENTO ESTATICO
% ============================================================

cantidad_barajas(1).
cantidad_cartas_baraja(52).

limite_jugadores(1, 3).

cartas_iniciales(2).

limite_cartas(jugador, 4).
limite_cartas(dealer, 5).

puntuacion_objetivo(21).

dealer_se_planta_desde(17).
dealer_pide_17_blando(false).

prioridad_blackjack_natural(true).

accion_habilitada(pedir).
accion_habilitada(plantarse).

accion_deshabilitada(dividir).
accion_deshabilitada(doblar).
accion_deshabilitada(seguro).
accion_deshabilitada(rendicion).

conservar_baraja_entre_rondas(true).
requiere_capacidad_maxima(true).


% ============================================================
% 2. VALORES Y COMPOSICION DE LA BARAJA
% ============================================================

valor_carta(a, 11).

valor_carta(2, 2).
valor_carta(3, 3).
valor_carta(4, 4).
valor_carta(5, 5).
valor_carta(6, 6).
valor_carta(7, 7).
valor_carta(8, 8).
valor_carta(9, 9).
valor_carta(10, 10).

valor_carta(j, 10).
valor_carta(q, 10).
valor_carta(k, 10).


% Cada rango tiene cuatro cartas en una baraja completa.

cantidad_por_rango(Rango, 4) :-
    valor_carta(Rango, _).


% Agrupa los rangos por su valor nominal.

cantidad_por_valor(Valor, Cantidad) :-
    setof(
        Rango,
        valor_carta(Rango, Valor),
        Rangos
    ),
    length(Rangos, NumeroRangos),
    Cantidad is NumeroRangos * 4.


% ============================================================
% 3. VALIDACION DE MANOS
% ============================================================

rango_valido(Rango) :-
    ground(Rango),
    valor_carta(Rango, _).


contar_rango(_, [], 0).

contar_rango(Rango, [Carta|Resto], Cantidad) :-
    contar_rango(Rango, Resto, Parcial),
    (
        Carta == Rango
    ->
        Cantidad is Parcial + 1
    ;
        Cantidad = Parcial
    ).


mano_valida(Cartas) :-
    is_list(Cartas),
    ground(Cartas),
    maplist(rango_valido, Cartas),
    sort(Cartas, Rangos),
    forall(
        member(Rango, Rangos),
        (
            contar_rango(Rango, Cartas, Cantidad),
            cantidad_por_rango(Rango, Maximo),
            Cantidad =< Maximo
        )
    ).


% Valida tambien el limite fisico del participante.

mano_valida_para(Participante, Cartas) :-
    limite_cartas(Participante, Maximo),
    mano_valida(Cartas),
    length(Cartas, Cantidad),
    Cantidad =< Maximo.


% ============================================================
% 4. CALCULO RECURSIVO DE PUNTUACIONES
% ============================================================

sumar_cartas([], 0, 0).

sumar_cartas([Carta|Resto], Total, Ases) :-
    valor_carta(Carta, Valor),
    sumar_cartas(Resto, Parcial, AsesParciales),

    Total is Parcial + Valor,

    (
        Carta == a
    ->
        Ases is AsesParciales + 1
    ;
        Ases = AsesParciales
    ).


% Reduce los ases de 11 a 1 cuando sea necesario.

ajustar_ases(Total, Ases, Ajustado) :-
    puntuacion_objetivo(Objetivo),
    Total > Objetivo,
    Ases > 0,
    !,

    NuevoTotal is Total - 10,
    NuevosAses is Ases - 1,

    ajustar_ases(
        NuevoTotal,
        NuevosAses,
        Ajustado
    ).

ajustar_ases(Total, _, Total).


% Puntuacion definitiva de la mano.

puntuacion(Cartas, Total) :-
    mano_valida(Cartas),
    sumar_cartas(Cartas, Suma, Ases),
    ajustar_ases(Suma, Ases, Total).


% Puntuacion considerando todos los ases como 1.

puntuacion_dura(Cartas, Total) :-
    mano_valida(Cartas),
    sumar_cartas(Cartas, Suma, Ases),
    Total is Suma - 10 * Ases.


% ============================================================
% 5. INFERENCIAS FUNDAMENTALES
% ============================================================

% Una mano blanda conserva un as valorado en 11.

mano_blanda(Cartas) :-
    puntuacion_dura(Cartas, Dura),
    puntuacion(Cartas, Total),
    Total =:= Dura + 10.


% Blackjack natural: dos cartas y exactamente 21.

blackjack_natural(Cartas) :-
    cartas_iniciales(Cantidad),
    length(Cartas, Cantidad),
    puntuacion_objetivo(Objetivo),
    puntuacion(Cartas, Objetivo).


% Mano que supera la puntuacion objetivo.

mano_excedida(Cartas) :-
    puntuacion(Cartas, Total),
    puntuacion_objetivo(Objetivo),
    Total > Objetivo.


% Mano con 21 puntos que no es Blackjack natural.

veintiuno_ordinario(Cartas) :-
    puntuacion_objetivo(Objetivo),
    puntuacion(Cartas, Objetivo),
    \+ blackjack_natural(Cartas).


% Mano que ha alcanzado el limite fisico.

mano_llena(Participante, Cartas) :-
    mano_valida_para(Participante, Cartas),
    limite_cartas(Participante, Maximo),
    length(Cartas, Maximo).


% ============================================================
% 6. CLASIFICACION DE MANOS
% ============================================================

estado_mano(Participante, Cartas, Estado) :-
    mano_valida_para(Participante, Cartas),

    (
        blackjack_natural(Cartas)
    ->
        Estado = blackjack

    ;
        mano_excedida(Cartas)
    ->
        Estado = excedida

    ;
        veintiuno_ordinario(Cartas)
    ->
        Estado = veintiuno

    ;
        mano_llena(Participante, Cartas)
    ->
        Estado = limite_cartas

    ;
        Estado = abierta
    ).


% ============================================================
% GAME-06.4
% 7. CONDICIONES TERMINALES Y ACCIONES LEGALES
% ============================================================

mano_terminal(Participante, Cartas, Motivo) :-
    estado_mano(Participante, Cartas, Estado),
    Estado \= abierta,
    Motivo = Estado.


mano_en_juego(Participante, Cartas) :-
    estado_mano(Participante, Cartas, abierta),
    cartas_iniciales(Minimo),
    length(Cartas, Cantidad),
    Cantidad >= Minimo.


cantidad_restante_valida(Restantes) :-
    integer(Restantes),
    cantidad_cartas_baraja(Maximo),
    Restantes >= 0,
    Restantes =< Maximo.


turno_valido(true).
turno_valido(false).


% Puede comer solamente durante su turno de decision.

puede_comer(Cartas, Restantes, TurnoActivo) :-
    TurnoActivo == true,
    cantidad_restante_valida(Restantes),
    Restantes > 0,
    accion_habilitada(pedir),
    mano_en_juego(jugador, Cartas).


% Condicion de la mano para plantarse.
% El turno se comprueba en acciones_legales/4.

puede_quedarse(Cartas) :-
    accion_habilitada(plantarse),
    mano_en_juego(jugador, Cartas).


% Devuelve las acciones legales en el contexto actual.
%
% TurnoActivo significa que el motor se encuentra en
% PLAYER_TURN y la mano pertenece al jugador activo.

acciones_legales(Cartas, Restantes, TurnoActivo, Acciones) :-
    mano_valida_para(jugador, Cartas),
    cantidad_restante_valida(Restantes),
    ground(TurnoActivo),
    turno_valido(TurnoActivo),

    (
        TurnoActivo == true,
        puede_quedarse(Cartas)
    ->
        (
            puede_comer(Cartas, Restantes, TurnoActivo)
        ->
            Acciones = [pedir, plantarse]
        ;
            Acciones = [plantarse]
        )
    ;
        Acciones = []
    ).


% ============================================================
% 8. INFERENCIAS DEL DEALER
% ============================================================

% Esta consulta se utiliza solamente despues de revelar
% la carta oculta del dealer.
%
% TodosExcedidos indica si todos los jugadores superaron 21.

decision_dealer(
    Cartas,
    Restantes,
    TodosExcedidos,
    Decision
) :-
    mano_valida_para(dealer, Cartas),
    cantidad_restante_valida(Restantes),
    ground(TodosExcedidos),
    turno_valido(TodosExcedidos),
    cartas_iniciales(Minimo),
    length(Cartas, Cantidad),
    Cantidad >= Minimo,

    (
        mano_terminal(dealer, Cartas, Motivo)
    ->
        Decision = finalizar(Motivo)

    ;
        TodosExcedidos == true
    ->
        Decision = finalizar(omitido)

    ;
        puntuacion(Cartas, Total),
        dealer_se_planta_desde(Umbral),
        Total >= Umbral
    ->
        Decision = plantarse

    ;
        Restantes > 0
    ->
        Decision = pedir

    ;
        Decision = error(baraja_agotada)
    ).


% ============================================================
% 9. ESTRATEGIA BASICA DE REFERENCIA
% ============================================================

% Reglas convencionales de pedir o plantarse.
% No constituyen la recomendacion probabilistica definitiva.

valor_dealer_valido(Valor) :-
    integer(Valor),
    between(2, 11, Valor).


estrategia_basica(Cartas, Dealer, Accion) :-
    mano_en_juego(jugador, Cartas),
    valor_dealer_valido(Dealer),
    puntuacion(Cartas, Total),

    (
        mano_blanda(Cartas)
    ->
        estrategia_blanda(Total, Dealer, Accion)
    ;
        estrategia_dura(Total, Dealer, Accion)
    ).


% Estrategia para manos blandas.

estrategia_blanda(Total, _, plantarse) :-
    Total >= 19,
    !.

estrategia_blanda(18, Dealer, Accion) :-
    !,
    (
        between(2, 8, Dealer)
    ->
        Accion = plantarse
    ;
        Accion = pedir
    ).

estrategia_blanda(_, _, pedir).


% Estrategia para manos duras.

estrategia_dura(Total, _, plantarse) :-
    Total >= 17,
    !.

estrategia_dura(Total, Dealer, plantarse) :-
    between(13, 16, Total),
    between(2, 6, Dealer),
    !.

estrategia_dura(12, Dealer, plantarse) :-
    between(4, 6, Dealer),
    !.

estrategia_dura(_, _, pedir).


% ============================================================
% 10. ESTRATEGIA AJUSTADA A LAS ACCIONES LEGALES
% ============================================================

estrategia_referencia(
    Cartas,
    Dealer,
    Restantes,
    TurnoActivo,
    Accion
) :-
    valor_dealer_valido(Dealer),

    acciones_legales(
        Cartas,
        Restantes,
        TurnoActivo,
        Acciones
    ),

    (
        Acciones == []
    ->
        Accion = ninguna

    ;
        Acciones == [plantarse]
    ->
        Accion = plantarse

    ;
        estrategia_basica(Cartas, Dealer, Accion),
        memberchk(Accion, Acciones)
    ).


% ============================================================
% GAME-06.5.1
% 11. CONOCIMIENTO DINAMICO DE LA BARAJA
% ============================================================

% Orden canonico de los trece rangos.

rangos_baraja([
    2,3,4,5,6,7,8,9,10,j,q,k,a
]).


% Valida un elemento de disponibilidad.
% Cada rango tiene entre cero y cuatro cartas desconocidas.

entrada_disponibilidad_valida(
    disponible(Rango, Cantidad)
) :-
    rango_valido(Rango),
    integer(Cantidad),
    cantidad_por_rango(Rango, Maximo),
    Cantidad >= 0,
    Cantidad =< Maximo.


% La disponibilidad debe contener los trece rangos,
% exactamente una vez cada uno.

disponibilidad_valida(Disponibilidad) :-
    is_list(Disponibilidad),
    ground(Disponibilidad),

    maplist(
        entrada_disponibilidad_valida,
        Disponibilidad
    ),

    rangos_baraja(RangosOficiales),

    length(RangosOficiales, CantidadRangos),
    length(Disponibilidad, CantidadRangos),

    findall(
        Rango,
        member(
            disponible(Rango, _),
            Disponibilidad
        ),
        RangosRecibidos
    ),

    sort(RangosOficiales, OficialesOrdenados),
    sort(RangosRecibidos, RecibidosOrdenados),

    OficialesOrdenados == RecibidosOrdenados.


% Construye la disponibilidad de una baraja completa.

disponibilidad_inicial(Disponibilidad) :-
    rangos_baraja(Rangos),

    findall(
        disponible(Rango, Cantidad),
        (
            member(Rango, Rangos),
            cantidad_por_rango(Rango, Cantidad)
        ),
        Disponibilidad
    ).


% Consulta por rango, incluyendo cantidades iguales a cero.

rango_disponible(
    Disponibilidad,
    Rango,
    Cantidad
) :-
    disponibilidad_valida(Disponibilidad),

    member(
        disponible(Rango, Cantidad),
        Disponibilidad
    ).


% Consulta por valor nominal.
% 10, J, Q y K pertenecen al valor 10.
% El as se representa nominalmente mediante 11.

valor_disponible(
    Disponibilidad,
    Valor,
    Cantidad
) :-
    disponibilidad_valida(Disponibilidad),

    between(2, 11, Valor),

    findall(
        Numero,
        (
            member(
                disponible(Rango, Numero),
                Disponibilidad
            ),
            valor_carta(Rango, Valor)
        ),
        Cantidades
    ),

    sum_list(Cantidades, Cantidad).


% Cantidad total de identidades publicamente desconocidas.

total_desconocidas(
    Disponibilidad,
    Total
) :-
    disponibilidad_valida(Disponibilidad),

    findall(
        Cantidad,
        member(
            disponible(_, Cantidad),
            Disponibilidad
        ),
        Cantidades
    ),

    sum_list(Cantidades, Total).


% Rangos que todavia constituyen posibilidades publicas.

rangos_posibles(
    Disponibilidad,
    Rangos
) :-
    disponibilidad_valida(Disponibilidad),

    rangos_baraja(Orden),

    findall(
        Rango,
        (
            member(Rango, Orden),

            memberchk(
                disponible(Rango, Cantidad),
                Disponibilidad
            ),

            Cantidad > 0
        ),
        Rangos
    ).


% Valores nominales con disponibilidad positiva.

valores_posibles(
    Disponibilidad,
    Valores
) :-
    disponibilidad_valida(Disponibilidad),

    findall(
        Valor,
        (
            between(2, 11, Valor),

            valor_disponible(
                Disponibilidad,
                Valor,
                Cantidad
            ),

            Cantidad > 0
        ),
        Valores
    ).


% ============================================================
% 12. COHERENCIA DEL CONOCIMIENTO PUBLICO
% ============================================================

% El prototipo solo admite una carta oculta pendiente.
%
% Desconocidas = Restantes fisicas + Ocultas.

contexto_baraja_valido(
    Disponibilidad,
    Restantes,
    Ocultas
) :-
    cantidad_restante_valida(Restantes),

    integer(Ocultas),
    between(0, 1, Ocultas),

    total_desconocidas(
        Disponibilidad,
        Desconocidas
    ),

    Desconocidas =:= Restantes + Ocultas.


% Comprueba una lista de rangos publicamente conocidos.
%
% Si la lista contiene solo las cartas visibles de la
% ronda actual, la suma por rango puede ser menor que 4,
% debido a las cartas utilizadas en rondas anteriores.
%
% Nunca puede superar 4.
%
% Esta consulta no requiere conocer la identidad privada
% de la carta oculta del dealer.

disponibilidad_coherente(
    Disponibilidad,
    CartasPublicas
) :-
    disponibilidad_valida(Disponibilidad),

    mano_valida(CartasPublicas),

    rangos_baraja(Rangos),

    forall(
        member(Rango, Rangos),
        (
            contar_rango(
                Rango,
                CartasPublicas,
                Conocidas
            ),

            memberchk(
                disponible(Rango, Desconocidas),
                Disponibilidad
            ),

            cantidad_por_rango(Rango, Maximo),

            Conocidas + Desconocidas =< Maximo
        )
    ).


% Verificacion estricta cuando se proporcionan todas las
% cartas publicas acumuladas desde la ultima mezcla.

disponibilidad_coherente_completa(
    Disponibilidad,
    CartasPublicas
) :-
    disponibilidad_valida(Disponibilidad),

    mano_valida(CartasPublicas),

    rangos_baraja(Rangos),

    forall(
        member(Rango, Rangos),
        (
            contar_rango(
                Rango,
                CartasPublicas,
                Conocidas
            ),

            memberchk(
                disponible(Rango, Desconocidas),
                Disponibilidad
            ),

            cantidad_por_rango(Rango, Maximo),

            Conocidas + Desconocidas =:= Maximo
        )
    ).


% ============================================================
% GAME-06.5.2
% 13. CONTEXTO PARA ESCENARIOS HIPOTETICOS
% ============================================================

% Durante el turno del jugador existe una carta oculta
% del dealer pendiente de revelar.
%
% La disponibilidad representa conocimiento publico,
% no las identidades reales del mazo fisico.

contexto_comer_valido(
    Cartas,
    Disponibilidad,
    Restantes,
    TurnoActivo
) :-
    mano_valida_para(jugador, Cartas),

    contexto_baraja_valido(
        Disponibilidad,
        Restantes,
        1
    ),

    disponibilidad_coherente(
        Disponibilidad,
        Cartas
    ),

    ground(TurnoActivo),
    turno_valido(TurnoActivo).


% ============================================================
% 14. CARACTERISTICAS DE MANOS HIPOTETICAS
% ============================================================

tipo_mano(Cartas, Tipo) :-
    mano_valida(Cartas),

    (
        mano_blanda(Cartas)
    ->
        Tipo = blanda
    ;
        Tipo = dura
    ).


% Diferencia entre puntuacion nueva y anterior.

cambio_puntuacion(Anterior, Nueva, Cambio) :-
    integer(Anterior),
    integer(Nueva),

    Anterior >= 0,
    Nueva >= 0,

    Cambio is Nueva - Anterior.


% Una puntuacion superior a 21 no constituye una mejora.

efecto_puntuacion(Anterior, Nueva, Efecto) :-
    cambio_puntuacion(
        Anterior,
        Nueva,
        Cambio
    ),

    puntuacion_objetivo(Objetivo),

    (
        Nueva > Objetivo
    ->
        Efecto = exceso

    ;
        Cambio > 0
    ->
        Efecto = mejora

    ;
        Cambio < 0
    ->
        Efecto = disminucion

    ;
        Efecto = igualdad
    ).


% ============================================================
% 15. GENERACION DE ESCENARIOS
% ============================================================

% Estructura:
%
% escenario(
%     Rango,
%     ValorNominal,
%     CantidadPublicamenteDesconocida,
%     PuntuacionResultante,
%     CambioPuntuacion,
%     TipoMano,
%     EstadoResultante
% ).
%
% Los escenarios no modifican las cartas reales.
% Las cantidades incluyen la posible carta oculta.
%
% Este predicado describe una consecuencia hipotetica.
% La legalidad contextual se comprueba en escenarios_comer/5.

escenario_comer(
    Cartas,
    Disponibilidad,
    Rango,
    Escenario
) :-
    mano_en_juego(jugador, Cartas),

    disponibilidad_coherente(
        Disponibilidad,
        Cartas
    ),

    rango_disponible(
        Disponibilidad,
        Rango,
        Cantidad
    ),

    Cantidad > 0,

    valor_carta(Rango, Valor),

    puntuacion(Cartas, Anterior),

    append(
        Cartas,
        [Rango],
        NuevaMano
    ),

    mano_valida_para(
        jugador,
        NuevaMano
    ),

    puntuacion(
        NuevaMano,
        NuevaPuntuacion
    ),

    cambio_puntuacion(
        Anterior,
        NuevaPuntuacion,
        Cambio
    ),

    tipo_mano(
        NuevaMano,
        Tipo
    ),

    estado_mano(
        jugador,
        NuevaMano,
        Estado
    ),

    Escenario = escenario(
        Rango,
        Valor,
        Cantidad,
        NuevaPuntuacion,
        Cambio,
        Tipo,
        Estado
    ).


% Genera escenarios solamente si pedir es una accion legal.
%
% Un contexto valido sin permiso para pedir devuelve [].
% Un contexto inconsistente es rechazado.
%
% Si existe al menos una carta fisica y una carta oculta,
% cualquier identidad publicamente desconocida puede ser
% una carta adicional bajo el conocimiento disponible.

escenarios_comer(
    Cartas,
    Disponibilidad,
    Restantes,
    TurnoActivo,
    Escenarios
) :-
    contexto_comer_valido(
        Cartas,
        Disponibilidad,
        Restantes,
        TurnoActivo
    ),

    (
        puede_comer(
            Cartas,
            Restantes,
            TurnoActivo
        )
    ->
        rangos_posibles(
            Disponibilidad,
            Rangos
        ),

        findall(
            Escenario,
            (
                member(Rango, Rangos),

                escenario_comer(
                    Cartas,
                    Disponibilidad,
                    Rango,
                    Escenario
                )
            ),
            Escenarios
        ),

        Escenarios \= []

    ;
        Escenarios = []
    ).


% ============================================================
% 16. INFERENCIAS SOBRE ESCENARIOS
% ============================================================

% Existe al menos un escenario que supera 21.

existe_riesgo_exceso(Escenarios) :-
    memberchk(
        escenario(_,_,_,_,_,_,excedida),
        Escenarios
    ).


% Una lista vacia no representa una accion segura.

comer_sin_riesgo(Escenarios) :-
    is_list(Escenarios),
    ground(Escenarios),

    Escenarios \= [],

    \+ existe_riesgo_exceso(Escenarios).


% Todas las cartas posibles provocan exceso.

exceso_inevitable(Escenarios) :-
    is_list(Escenarios),
    ground(Escenarios),

    Escenarios \= [],

    forall(
        member(
            escenario(_,_,_,_,_,_,Estado),
            Escenarios
        ),
        Estado == excedida
    ).


% Existe una carta que permite alcanzar exactamente 21.

puede_alcanzar_21(Escenarios) :-
    puntuacion_objetivo(Objetivo),

    memberchk(
        escenario(_,_,_,Objetivo,_,_,_),
        Escenarios
    ).


% Existe una mejora de puntuacion sin superar 21.

puede_mejorar_puntuacion(Escenarios) :-
    member(
        escenario(_,_,_,_,Cambio,_,Estado),
        Escenarios
    ),

    Cambio > 0,
    Estado \= excedida,
    !.


% Existe una carta que disminuye la puntuacion efectiva.

puede_disminuir_puntuacion(Escenarios) :-
    member(
        escenario(_,_,_,_,Cambio,_,Estado),
        Escenarios
    ),

    Cambio < 0,
    Estado \= excedida,
    !.


% Existe una carta que conserva la puntuacion.

puede_mantener_puntuacion(Escenarios) :-
    member(
        escenario(_,_,_,_,0,_,Estado),
        Escenarios
    ),

    Estado \= excedida,
    !.


% Todas las cartas posibles mejoran la puntuacion
% sin provocar exceso.

todas_mejoran_puntuacion(Escenarios) :-
    Escenarios \= [],

    forall(
        member(
            escenario(_,_,_,_,Cambio,_,Estado),
            Escenarios
        ),
        (
            Cambio > 0,
            Estado \= excedida
        )
    ).


% Puntuaciones posibles, ordenadas y sin duplicados.
% Incluye puntuaciones superiores a 21.

puntuaciones_posibles(Escenarios, Puntuaciones) :-
    findall(
        Total,
        member(
            escenario(_,_,_,Total,_,_,_),
            Escenarios
        ),
        Totales
    ),

    sort(Totales, Puntuaciones).


% Puntuaciones alcanzables sin superar 21.

puntuaciones_seguras(Escenarios, Puntuaciones) :-
    findall(
        Total,
        (
            member(
                escenario(_,_,_,Total,_,_,Estado),
                Escenarios
            ),
            Estado \= excedida
        ),
        Totales
    ),

    sort(Totales, Puntuaciones).


% ============================================================
% 17. RESUMEN ESTRUCTURADO DE INFERENCIAS
% ============================================================

% Convierte el resultado logico de una consulta a true/false.

resultado_booleano(Consulta, Resultado) :-
    (
        call(Consulta)
    ->
        Resultado = true
    ;
        Resultado = false
    ).


resumen_escenarios(Escenarios, Resumen) :-
    is_list(Escenarios),
    ground(Escenarios),

    length(
        Escenarios,
        CantidadEscenarios
    ),

    resultado_booleano(
        comer_sin_riesgo(Escenarios),
        SinRiesgo
    ),

    resultado_booleano(
        existe_riesgo_exceso(Escenarios),
        RiesgoExceso
    ),

    resultado_booleano(
        exceso_inevitable(Escenarios),
        ExcesoInevitable
    ),

    resultado_booleano(
        puede_alcanzar_21(Escenarios),
        Alcanza21
    ),

    resultado_booleano(
        puede_mejorar_puntuacion(Escenarios),
        PuedeMejorar
    ),

    resultado_booleano(
        puede_disminuir_puntuacion(Escenarios),
        PuedeDisminuir
    ),

    resultado_booleano(
        puede_mantener_puntuacion(Escenarios),
        PuedeMantener
    ),

    resultado_booleano(
        todas_mejoran_puntuacion(Escenarios),
        TodasMejoran
    ),

    puntuaciones_posibles(
        Escenarios,
        Puntuaciones
    ),

    puntuaciones_seguras(
        Escenarios,
        PuntuacionesSeguras
    ),

    Resumen = resumen{
        cantidad_escenarios:CantidadEscenarios,
        sin_riesgo:SinRiesgo,
        riesgo_exceso:RiesgoExceso,
        exceso_inevitable:ExcesoInevitable,
        puede_alcanzar_21:Alcanza21,
        puede_mejorar:PuedeMejorar,
        puede_disminuir:PuedeDisminuir,
        puede_mantener:PuedeMantener,
        todas_mejoran:TodasMejoran,
        puntuaciones_posibles:Puntuaciones,
        puntuaciones_seguras:PuntuacionesSeguras
    }.


% ============================================================
% GAME-06.5.3
% 18. CONTEXTO PUBLICO DEL DEALER
% ============================================================

% Existe exactamente una carta oculta pendiente.
%
% La identidad de esta carta no se recibe como dato.
% Se infiere mediante posibilidades publicas.

contexto_dealer_valido(
    Visible,
    Disponibilidad,
    Restantes
) :-
    rango_valido(Visible),

    contexto_baraja_valido(
        Disponibilidad,
        Restantes,
        1
    ),

    disponibilidad_coherente(
        Disponibilidad,
        [Visible]
    ).


% ============================================================
% 19. ESCENARIOS HIPOTETICOS DEL DEALER
% ============================================================

% Estructura:
%
% escenario_dealer(
%     RangoOculto,
%     ValorNominal,
%     CantidadPublicamenteDesconocida,
%     PuntuacionInicial,
%     TipoMano,
%     EstadoMano,
%     Decision
% ).
%
% Revelar la carta oculta no reduce la cantidad fisica
% de cartas restantes.
%
% La decision supone que no todos los jugadores
% han superado 21.

escenario_dealer(
    Visible,
    Disponibilidad,
    Restantes,
    Oculta,
    Escenario
) :-
    contexto_dealer_valido(
        Visible,
        Disponibilidad,
        Restantes
    ),

    rango_disponible(
        Disponibilidad,
        Oculta,
        Cantidad
    ),

    Cantidad > 0,

    valor_carta(Oculta, Valor),

    Mano = [Visible, Oculta],

    mano_valida_para(dealer, Mano),

    puntuacion(Mano, Total),

    tipo_mano(Mano, Tipo),

    estado_mano(dealer, Mano, Estado),

    decision_dealer(
        Mano,
        Restantes,
        false,
        Decision
    ),

    Escenario = escenario_dealer(
        Oculta,
        Valor,
        Cantidad,
        Total,
        Tipo,
        Estado,
        Decision
    ).


% Genera los escenarios en el orden canonico de rangos.

escenarios_dealer(
    Visible,
    Disponibilidad,
    Restantes,
    Escenarios
) :-
    contexto_dealer_valido(
        Visible,
        Disponibilidad,
        Restantes
    ),

    rangos_posibles(
        Disponibilidad,
        Rangos
    ),

    findall(
        Escenario,
        (
            member(Oculta, Rangos),

            escenario_dealer(
                Visible,
                Disponibilidad,
                Restantes,
                Oculta,
                Escenario
            )
        ),
        Escenarios
    ),

    Escenarios \= [].


% ============================================================
% 20. INFERENCIAS DE BLACKJACK NATURAL
% ============================================================

dealer_blackjack_posible(Escenarios) :-
    memberchk(
        escenario_dealer(
            _,_,_,_,_,blackjack,_
        ),
        Escenarios
    ).


dealer_blackjack_imposible(Escenarios) :-
    is_list(Escenarios),
    ground(Escenarios),
    Escenarios \= [],

    \+ dealer_blackjack_posible(Escenarios).


dealer_blackjack_inevitable(Escenarios) :-
    is_list(Escenarios),
    ground(Escenarios),
    Escenarios \= [],

    forall(
        member(
            escenario_dealer(
                _,_,_,_,_,Estado,_
            ),
            Escenarios
        ),
        Estado == blackjack
    ).


% Clasificacion mutuamente excluyente.

situacion_blackjack_dealer(
    Escenarios,
    Situacion
) :-
    is_list(Escenarios),
    ground(Escenarios),
    Escenarios \= [],

    (
        dealer_blackjack_inevitable(Escenarios)
    ->
        Situacion = inevitable

    ;
        dealer_blackjack_posible(Escenarios)
    ->
        Situacion = posible

    ;
        Situacion = imposible
    ).


% ============================================================
% 21. INFERENCIAS DE COMPORTAMIENTO
% ============================================================

dealer_puede_comer(Escenarios) :-
    memberchk(
        escenario_dealer(
            _,_,_,_,_,_,pedir
        ),
        Escenarios
    ).


dealer_puede_plantarse(Escenarios) :-
    memberchk(
        escenario_dealer(
            _,_,_,_,_,_,plantarse
        ),
        Escenarios
    ).


dealer_puede_finalizar(Escenarios) :-
    memberchk(
        escenario_dealer(
            _,_,_,_,_,_,finalizar(_)
        ),
        Escenarios
    ).


dealer_puede_agotar_baraja(Escenarios) :-
    memberchk(
        escenario_dealer(
            _,_,_,_,_,_,error(baraja_agotada)
        ),
        Escenarios
    ).


% ============================================================
% 22. PUNTUACIONES INICIALES POSIBLES
% ============================================================

puntuaciones_posibles_dealer(
    Escenarios,
    Puntuaciones
) :-
    findall(
        Total,
        member(
            escenario_dealer(
                _,_,_,Total,_,_,_
            ),
            Escenarios
        ),
        Totales
    ),

    sort(Totales, Puntuaciones).


limites_puntuacion_dealer(
    Escenarios,
    Minimo,
    Maximo
) :-
    puntuaciones_posibles_dealer(
        Escenarios,
        Puntuaciones
    ),

    Puntuaciones \= [],

    min_list(Puntuaciones, Minimo),
    max_list(Puntuaciones, Maximo).


% ============================================================
% 23. COMPARACION CON LA PUNTUACION DEL JUGADOR
% ============================================================

% Estas comparaciones son numericas e iniciales.
% No representan el resultado definitivo de la ronda.

puntuacion_jugador_valida(Puntos) :-
    integer(Puntos),
    puntuacion_objetivo(Objetivo),
    between(0, Objetivo, Puntos).


dealer_puede_superar(Escenarios, PuntosJugador) :-
    puntuacion_jugador_valida(PuntosJugador),

    member(
        escenario_dealer(
            _,_,_,Total,_,_,_
        ),
        Escenarios
    ),

    Total > PuntosJugador,
    !.


dealer_puede_igualar(Escenarios, PuntosJugador) :-
    puntuacion_jugador_valida(PuntosJugador),

    memberchk(
        escenario_dealer(
            _,_,_,PuntosJugador,_,_,_
        ),
        Escenarios
    ).


dealer_puede_quedar_debajo(
    Escenarios,
    PuntosJugador
) :-
    puntuacion_jugador_valida(PuntosJugador),

    member(
        escenario_dealer(
            _,_,_,Total,_,_,_
        ),
        Escenarios
    ),

    Total < PuntosJugador,
    !.


% ============================================================
% 24. RESUMEN ESTRUCTURADO DEL DEALER
% ============================================================

resumen_escenarios_dealer(
    Escenarios,
    Resumen
) :-
    is_list(Escenarios),
    ground(Escenarios),
    Escenarios \= [],

    length(Escenarios, CantidadEscenarios),

    situacion_blackjack_dealer(
        Escenarios,
        SituacionBlackjack
    ),

    resultado_booleano(
        dealer_blackjack_posible(Escenarios),
        BlackjackPosible
    ),

    resultado_booleano(
        dealer_blackjack_imposible(Escenarios),
        BlackjackImposible
    ),

    resultado_booleano(
        dealer_blackjack_inevitable(Escenarios),
        BlackjackInevitable
    ),

    resultado_booleano(
        dealer_puede_comer(Escenarios),
        PuedeComer
    ),

    resultado_booleano(
        dealer_puede_plantarse(Escenarios),
        PuedePlantarse
    ),

    resultado_booleano(
        dealer_puede_finalizar(Escenarios),
        PuedeFinalizar
    ),

    resultado_booleano(
        dealer_puede_agotar_baraja(Escenarios),
        PuedeAgotar
    ),

    puntuaciones_posibles_dealer(
        Escenarios,
        Puntuaciones
    ),

    limites_puntuacion_dealer(
        Escenarios,
        Minimo,
        Maximo
    ),

    Resumen = resumen_dealer{
        cantidad_escenarios:CantidadEscenarios,
        situacion_blackjack:SituacionBlackjack,
        blackjack_posible:BlackjackPosible,
        blackjack_imposible:BlackjackImposible,
        blackjack_inevitable:BlackjackInevitable,
        puede_comer:PuedeComer,
        puede_plantarse:PuedePlantarse,
        puede_finalizar:PuedeFinalizar,
        puede_agotar_baraja:PuedeAgotar,
        puntuaciones_posibles:Puntuaciones,
        puntuacion_minima:Minimo,
        puntuacion_maxima:Maximo
    }.


% Comparacion estructurada con el jugador.

resumen_comparacion_dealer(
    Escenarios,
    PuntosJugador,
    Resumen
) :-
    is_list(Escenarios),
    ground(Escenarios),
    Escenarios \= [],

    puntuacion_jugador_valida(PuntosJugador),

    resultado_booleano(
        dealer_puede_superar(
            Escenarios,
            PuntosJugador
        ),
        PuedeSuperar
    ),

    resultado_booleano(
        dealer_puede_igualar(
            Escenarios,
            PuntosJugador
        ),
        PuedeIgualar
    ),

    resultado_booleano(
        dealer_puede_quedar_debajo(
            Escenarios,
            PuntosJugador
        ),
        PuedeQuedarDebajo
    ),

    Resumen = comparacion_dealer{
        puntuacion_jugador:PuntosJugador,
        puede_superar:PuedeSuperar,
        puede_igualar:PuedeIgualar,
        puede_quedar_debajo:PuedeQuedarDebajo
    }.


% ============================================================
% GAME-06.5.4
% 25. VALIDACION CONJUNTA DEL CONOCIMIENTO
% ============================================================

% Valida la mano del jugador y la carta visible
% del dealer utilizando una misma disponibilidad.
%
% No recibe la identidad privada de la carta oculta.

contexto_conjunto_valido(
    Cartas,
    Visible,
    Disponibilidad,
    Restantes,
    TurnoActivo
) :-
    contexto_comer_valido(
        Cartas,
        Disponibilidad,
        Restantes,
        TurnoActivo
    ),

    contexto_dealer_valido(
        Visible,
        Disponibilidad,
        Restantes
    ),

    cartas_iniciales(Minimo),
    length(Cartas, Cantidad),
    Cantidad >= Minimo,

    append(
        Cartas,
        [Visible],
        CartasPublicas
    ),

    disponibilidad_coherente(
        Disponibilidad,
        CartasPublicas
    ).


% ============================================================
% 26. COMPATIBILIDAD SIN REEMPLAZO
% ============================================================

% Dos rangos diferentes necesitan al menos una carta
% desconocida de cada rango.
%
% Dos rangos iguales necesitan dos cartas desconocidas.

rangos_compatibles(
    Disponibilidad,
    RangoJugador,
    RangoDealer
) :-
    rango_valido(RangoJugador),
    rango_valido(RangoDealer),

    rango_disponible(
        Disponibilidad,
        RangoJugador,
        CantidadJugador
    ),

    rango_disponible(
        Disponibilidad,
        RangoDealer,
        CantidadDealer
    ),

    (
        RangoJugador == RangoDealer
    ->
        CantidadJugador >= 2
    ;
        CantidadJugador > 0,
        CantidadDealer > 0
    ).


% Relaciona dos escenarios generados previamente.
%
% El peso combinatorio representa la cantidad de pares
% ordenados de identidades fisicas compatibles.
%
% No representa todavia una probabilidad.

escenario_conjunto(
    Disponibilidad,
    EscenarioJugador,
    EscenarioDealer,
    Conjunto
) :-
    ground(EscenarioJugador),
    ground(EscenarioDealer),

    EscenarioJugador = escenario(
        RangoJugador,_,CantidadJugador,_,_,_,_
    ),

    EscenarioDealer = escenario_dealer(
        RangoDealer,_,CantidadDealer,_,_,_,_
    ),

    rangos_compatibles(
        Disponibilidad,
        RangoJugador,
        RangoDealer
    ),

    rango_disponible(
        Disponibilidad,
        RangoJugador,
        CantidadJugador
    ),

    rango_disponible(
        Disponibilidad,
        RangoDealer,
        CantidadDealer
    ),

    (
        RangoJugador == RangoDealer
    ->
        Peso is CantidadJugador * (CantidadJugador - 1)
    ;
        Peso is CantidadJugador * CantidadDealer
    ),

    Conjunto = conjunto(
        EscenarioJugador,
        EscenarioDealer,
        Peso
    ).


% ============================================================
% 27. COMBINACIONES COMPATIBLES
% ============================================================

escenarios_conjuntos(
    Disponibilidad,
    EscenariosJugador,
    EscenariosDealer,
    Conjuntos
) :-
    disponibilidad_valida(Disponibilidad),

    is_list(EscenariosJugador),
    is_list(EscenariosDealer),

    ground(EscenariosJugador),
    ground(EscenariosDealer),

    findall(
        Conjunto,
        (
            member(
                EscenarioJugador,
                EscenariosJugador
            ),

            member(
                EscenarioDealer,
                EscenariosDealer
            ),

            escenario_conjunto(
                Disponibilidad,
                EscenarioJugador,
                EscenarioDealer,
                Conjunto
            )
        ),
        Conjuntos
    ).


total_pares_fisicos(Conjuntos, Total) :-
    findall(
        Peso,
        member(
            conjunto(_,_,Peso),
            Conjuntos
        ),
        Pesos
    ),

    sum_list(Pesos, Total).


% ============================================================
% 28. CONSULTA PRINCIPAL DEL SISTEMA EXPERTO
% ============================================================

% Consolida las inferencias de ambos participantes.
%
% No modifica la partida.
% No calcula probabilidades.
% No establece una recomendacion definitiva.

analisis_conjunto(
    Cartas,
    Visible,
    Disponibilidad,
    Restantes,
    TurnoActivo,
    Analisis
) :-
    contexto_conjunto_valido(
        Cartas,
        Visible,
        Disponibilidad,
        Restantes,
        TurnoActivo
    ),

    puntuacion(Cartas, Total),

    puntuacion_dura(Cartas, TotalDuro),

    tipo_mano(Cartas, Tipo),

    estado_mano(jugador, Cartas, Estado),

    length(Cartas, CantidadCartas),

    acciones_legales(
        Cartas,
        Restantes,
        TurnoActivo,
        Acciones
    ),

    valor_carta(Visible, ValorDealer),

    estrategia_referencia(
        Cartas,
        ValorDealer,
        Restantes,
        TurnoActivo,
        Estrategia
    ),

    escenarios_comer(
        Cartas,
        Disponibilidad,
        Restantes,
        TurnoActivo,
        EscenariosJugador
    ),

    resumen_escenarios(
        EscenariosJugador,
        ResumenJugador
    ),

    escenarios_dealer(
        Visible,
        Disponibilidad,
        Restantes,
        EscenariosDealer
    ),

    resumen_escenarios_dealer(
        EscenariosDealer,
        ResumenDealer
    ),

    (
        puntuacion_jugador_valida(Total)
    ->
        resumen_comparacion_dealer(
            EscenariosDealer,
            Total,
            Comparacion
        )
    ;
        Comparacion = no_aplica
    ),

    escenarios_conjuntos(
        Disponibilidad,
        EscenariosJugador,
        EscenariosDealer,
        Conjuntos
    ),

    length(Conjuntos, CantidadConjuntos),

    total_pares_fisicos(
        Conjuntos,
        ParesFisicos
    ),

    total_desconocidas(
        Disponibilidad,
        Desconocidas
    ),

    Analisis = analisis{
        jugador:jugador{
            cartas:Cartas,
            puntuacion:Total,
            puntuacion_dura:TotalDuro,
            cantidad_cartas:CantidadCartas,
            tipo:Tipo,
            estado:Estado,
            acciones_legales:Acciones,
            estrategia_referencia:Estrategia,
            escenarios:EscenariosJugador,
            resumen:ResumenJugador
        },
        dealer:dealer{
            visible:Visible,
            valor_visible:ValorDealer,
            escenarios:EscenariosDealer,
            resumen:ResumenDealer,
            comparacion:Comparacion
        },
        baraja:baraja{
            restantes:Restantes,
            desconocidas:Desconocidas,
            ocultas:1
        },
        conjunto:conjunto{
            cantidad_escenarios:CantidadConjuntos,
            pares_fisicos:ParesFisicos
        }
    }.
