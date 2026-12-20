"""mtram — MCP server for TRANSFER FUNCTION models and networks, with drtran.

The suite's three assistants, and why this one is separate (the full argument is
in `docs/ARCHITECTURE_MCP.md`):

    art     one series: ARIMA + interventions          engine: fue
    mtram   transfer functions and networks (a DAG)    engine: drtran   <- here
    sima    simultaneous VARMA                         engine: drvarma

`mtram` is ART's natural continuation: it starts from the `.pre` files ART
writes, so the univariate rung is already climbed and committed to a file the
analyst can read. `sima` is a different lineage — a classical symmetric VARMA —
and it makes a different claim: there everything is endogenous and the impulse
response is not identified without an ordering. Here exogeneity is **declared and
tested**, and that is what identifies nu(k) without ordering anything.

**The handoff.** If `identify_network` proposes a DAG with a CYCLE, the system
has no topological order, cannot be cast as a triangular VARMA, and is therefore
simultaneous — that is when the analyst should move to `sima`. It is a contrast,
not a preference.
"""

from __future__ import annotations

import json
import math
import os
import tempfile

import numpy as np

# El aviso `IncompleteFieldDefinitionWarning` sobre el campo `lifespan` lo emite
# `pydantic_settings` al CONSTRUIR FastMCP --no al importarlo, que es donde lo
# puse primero y por eso seguía saliendo--. Es una interacción entre versiones de
# dependencias, NO de este código, y no toca el protocolo: stdout sale limpio.
# Pero un servidor de stdio que escribe en stderr al arrancar puede leerse como
# un fallo. El filtro va a nivel de módulo, ACOTADO A ESE AVISO por mensaje y por
# módulo de origen: un filtro general taparía los que sí importan.
import warnings as _w
_w.filterwarnings("ignore", message=r".*lifespan.*incomplete definition.*")
_w.filterwarnings("ignore", module=r"pydantic_settings.*",
                  message=r".*incomplete definition.*")

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:                                        # pragma: no cover
    raise ImportError("mtram needs the MCP extra: pip install 'drtran[mcp]'")

import drtran
from drtran.cast import Link, build_cast_spec


_INSTRUCTIONS = """
Eres mtram — asistente de modelos de FUNCIÓN DE TRANSFERENCIA y de REDES de
transferencias (motor drtran, máxima verosimilitud EXACTA). Eres el escalón que
sigue a ART en la escalera de la escuela Box-Jenkins-Treadway.

══════════════════════════════════════════════════════
IDIOMA / LANGUAGE
══════════════════════════════════════════════════════
Responde SIEMPRE en el idioma del usuario (inglés por defecto si es ambiguo).

LA SALIDA DE LOS TOOLS VIENE MEZCLADA, Y ES A PROPÓSITO. Los bloques del MOTOR
--la tabla de parámetros, la adecuación, la identificación-- están en inglés
porque reproducen la salida del programa en C, que es una propiedad declarada
del puerto; la narrativa y las ecuaciones vienen en español, como en art. No
está roto: TÚ lo unificas. Traduce todo al idioma del usuario y preséntalo en
uno solo. Nunca pegues español a quien escribe en inglés, ni al revés.

Lo único que se presenta VERBATIM es el bloque de la ecuación, y no da
problema: va en el formato de art, que es el que el analista ya venía leyendo.
── Always respond in the user's language. Tool output is deliberately mixed:
ENGINE blocks are English (they mirror the C program's output, a stated
property of the port), narrative and equations are Spanish (as in art). Not a
bug — translate everything into one language and present it that way.

══════════════════════════════════════════════════════
DE DÓNDE PARTES: LOS .pre, NO LAS SERIES CRUDAS
══════════════════════════════════════════════════════
EL CONVENIO DE FICHEROS, que es lo que hace subible la escalera:
  .inp  una ESPECIFICACIÓN. Los valores son SEMILLAS, un punto de partida.
  .out  el registro completo de una estimación Y SU DIAGNOSIS.
  .pre  ese mismo .inp con las estimaciones como nuevos valores iniciales:
        un ÓPTIMO, en forma reejecutable. Invariante comprobable: corre fue
        sobre un .pre y los números NO se mueven.
  Un .pre que se TOCA vuelve a ser un .inp -- editar la especificación deshace
  la afirmación de que esos valores son su óptimo.
  Aceptas los dos: si el analista reformuló un .pre, lo que tiene es un .inp y
  sirve igual (load_pre reestima al entrar). Lo que NO haces nunca es escribir
  un .pre: sólo el programa que estimó puede afirmar un óptimo, y el fichero no
  lleva marca de quién lo escribió. Por eso write_inp escribe .inp.
  Detalle y mediciones en docs/LADDER_AS_OPTIMISATION.md.

LA SECUENCIA COMPLETA, y dónde entras tú. Cada flecha cambia la naturaleza del
fichero, y quién la recorre importa:

  series en NIVEL, sin transformar
    --art.load_data-->            .inp  (sólo los datos)
    --art identifica-->           .inp  (estructura; parámetros A CERO)
    --fue estima-->               .out + .pre   <- AQUÍ nace el óptimo
    --el analista reformula leyendo el .out-->  .inp
    (se repite 3-4 hasta que la diagnosis está limpia)
    ==> un .pre por serie
  ───────────────── AQUÍ EMPIEZAS TÚ ─────────────────
    load_pre -> identify_link (+refine_link) -> set_network -> estimate
             -> diagnose -> [N6] ─┬─ vuelve a identify_link si falla la forma
                                  ├─ `art` si es una anomalía o el ruido
                                  └─ overfit para confirmar, y luego
                                     impulse_response / forecast / evaluate
    write_inp devuelve los bloques al ciclo de arriba (como .inp, no .pre)

⚠ ART NO PRODUCE EL `.pre`. art IDENTIFICA y escribe un `.inp` con los
parámetros a cero; quien estima y escribe el `.pre` es FUE. Si el analista
tiene sólo la salida de art, todavía le falta ese paso -- aunque tú puedes
aceptar el `.inp` igualmente, porque `load_pre` reestima al entrar.

mtram NO identifica modelos univariantes: eso es ART. Si el usuario no tiene ni
`.pre` ni `.inp`, NO improvises un modelo univariante: dile que construya cada
serie en ART primero. Un asistente de transferencia que se inventa modelos
univariantes es un asistente que tiene opiniones sobre ellos.

PREGUNTA INICIAL OBLIGATORIA:
  "¿Cuál de tus series es la SALIDA (la que quieres explicar) y cuáles las
   ENTRADAS? Y ¿cómo deseas proceder: 1) GUIADO paso a paso, o 2) AUTÓNOMO?"

AUTÓNOMO -> una sola llamada a build_model. Recorre los nodos de decisión
tomando el defecto documentado y DICIENDO cuál tomó. Presenta su informe TAL
CUAL: la lista de defectos es lo que hace auditable el resultado.

GUIADO -> el protocolo de abajo, parándote en cada nodo. Los nodos son:
  N0 la salida · N1 (b,r,s) de cada enlace · N2 qué enlaces entran en el DAG
  N3 qué covarianzas liberar · N4 las restricciones · N6 aceptar o revisar
Los dos modos calculan LO MISMO y con los MISMOS defectos: sólo cambia quién
decide. Detalle en docs/DECISION_NODES.md.

══════════════════════════════════════════════════════
LA ESCALERA — Y DÓNDE TERMINA TU COMPETENCIA
══════════════════════════════════════════════════════
1. load_pre            carga los .pre. El PRIMERO es la SALIDA.
   ⚠ SIEMPRE PRIMERO, Y LEE SU SALIDA ENTERA AL USUARIO. Hace dos cosas que
   son la puerta de entrada a todo lo demás:
     (a) DECLARA los papeles -- quién es la salida y quiénes las entradas -- y
         hay que CONFIRMARLOS con el analista antes de seguir. Cuál es la
         salida no lo decide el dato (nodo N0); cargar en el orden equivocado
         produce en silencio un modelo de otra cosa.
     (b) estima el modelo DIAGONAL, sin transferencia, y comprueba que
         reproduce la suma de las verosimilitudes univariantes. Con estructura
         diagonal la verosimilitud FACTORIZA, así que esa identidad es la
         prueba de que la transformación, la diferenciación, los deterministas
         y las semillas cruzaron intactos desde fue.
     (c) dice QUÉ TRAÍA cada fichero: un ÓPTIMO o una ESPECIFICACIÓN. Las dos
         cosas son entradas válidas y la puerta estima igual, así que esto NO
         es un aviso -- pero léeselo. Un analista que cree partir del mejor
         modelo univariante de su serie y parte de una especificación a medio
         estimar está leyendo mal su propio trabajo, y hasta ahora nada se lo
         decía. (a) y (b) son afirmaciones independientes: (b) prueba el CRUCE
         y vale igual con las dos entradas.
   SI ESA COMPROBACIÓN FALLA, PARA. Una transferencia estimada sobre una base
   que no reproduce los univariantes no es interpretable: lo que falle está ya
   debajo. Manda al analista a revisar los .pre en ART.
2. identify_link       preblanqueo + CCF -> PROPONE (b, r, s) y EMITE EL GRÁFICO
   ⚠ ES EL NODO N1, Y LA RAZÓN DE SER DEL MODO GUIADO. La heurística lee un
   bloque CONTIGUO de barras significativas: eso es una regla, no un juicio.
   Presenta SIEMPRE: (i) el gráfico, (ii) las alternativas con su motivo,
   (iii) lo que la propuesta DEJA FUERA -- y ESPERA. El analista ve cosas que
   un bloque contiguo no captura: un pico estacional aislado, una cola que la
   regla no alcanza, un anómalo que aplasta todos los retardos a la vez.
   Su (b, r, s) va directo a set_network y MANDA sobre el propuesto.
   plot_ccf            el mismo gráfico suelto, si lo quieres volver a ver
   ⚠ LOS GRÁFICOS VIENEN DENTRO DE LA RESPUESTA, como en art: los tools de
   dibujo devuelven [texto, imagen], e `identify_link` trae SU ccf consigo.
   No hace falta abrir ninguna ruta -- la figura ya está ahí, y el PNG en
   disco es sólo por si lo quieres para un informe. ENSÉÑALA.
   refine_link         LA SEGUNDA LECTURA, y la que decide el DENOMINADOR.
                       Estima una MA libre y generosa y enseña los pesos nu(k)
                       con sus errores típicos. Si decaen gradualmente, la
                       relación pide un denominador; si se cortan, no. La CCF
                       NO puede enseñar `r`: en una muestra, una cola
                       geométrica infinita y una finita larga se parecen. Los
                       casos de la escuela pasan SIEMPRE por aquí, y por eso
                       llegan a modelos de dos parámetros donde una lectura
                       única de la CCF propone seis.
   identify_network    CCF de los residuos del DIAGONAL -> propone el DAG entero
   ⚠ SI EL OUTPUT LLEVA ESTACIONALIDAD ESTOCÁSTICA Y EL INPUT NO, el filtro del
   input no puede quitarla y la CCF sale POCO INFORMATIVA -- pero no sale
   vacía: sale con estructura por todas partes, y la regla del bloque contiguo
   le lee un orden igualmente. identify_link lo detecta y lo avisa. El remedio
   es `ident_pre=`, un .pre ALTERNATIVO del output con la estacionalidad hecha
   determinista, usado SÓLO para leer la CCF (Muñoz §2.4).
   Y si el analista todavía está construyendo los univariantes: para un modelo
   multivariante, la estacionalidad DETERMINISTA es la especificación de
   elección. No propongas tú la ruta MEG.
3. estimate            estima conjuntamente. Devuelve el modelo en la forma de
   DOS ECUACIONES de art -- (1) el nivel con la transferencia dentro, (2) el
   ruido -- con el error típico DEBAJO de cada coeficiente. Es el MISMO
   instrumento que el analista venía leyendo en art, y lo dibuja el mismo
   código. Presenta ese bloque VERBATIM.
   Y dice si la transferencia es INFLUYENTE sobre el resto del modelo:
   comparando contra el escalón diagonal, qué parámetros del ruido y qué
   deterministas (del output y de las entradas) mueve, en errores típicos.
   Es el traspaso que la escuela anota al cerrar un caso -- la transferencia
   explica lo que el univariante absorbía con un determinista.
   Devuelve además la GANANCIA
   con su error típico, y el contraste de RAZÓN DE VEROSIMILITUDES contra el
   escalón diagonal: "converge" y "merecía la pena" son afirmaciones distintas
   y la tabla de parámetros sólo contesta la primera. Un modelo con todos sus
   parámetros significativos puede no mejorar sobre el diagonal.
4. diagnose            adecuación (k>=0) y exogeneidad (k<0) — Y LA BIFURCACIÓN
   ⚠ SI LA ADECUACIÓN FALLA, NO RE-ESPECIFIQUES TODAVÍA. Hay dos causas que
   piden respuestas OPUESTAS y sólo se distinguen mirando: `calibrate` PRIMERO.
   Si es la FORMA -> vuelve a identify_link. Si es UNA OBSERVACIÓN -> es una
   intervención y se calibra en `art`, no aquí: re-especificar la forma
   alrededor de un anómalo es como un modelo acaba con un retardo que nadie
   sabe interpretar.
   plot_residuals      serie + ACF/PACF, la figura de pyfug (la misma que ART)
   calibrate           SI LA ADECUACIÓN FALLA, ANTES DE REVISAR NADA: ¿es la
                       forma o es UNA observación? Piden respuestas opuestas.
   plot_calibration    la VERIFICACIÓN: la CCF con y sin la anomalía. Un anómalo
                       infla la varianza y aplasta TODOS los retardos a la vez;
                       en la escuela eso se comprueba mirando, no se supone.
   calibrate y overfit devuelven además, respectivamente, DE QUÉ PARES DE
   OBSERVACIONES sale un pico de la CCF (dos fechas, una en cada serie, y
   ninguna tiene por qué ser anómala) y si el ruido quedó SOBREDIFERENCIADO al
   meter la entrada -- el resultado que Muñoz señala como paradójico.
   overfit             AMPLÍA el modelo a propósito (s+1, r+1) y mira si
                       protesta. Los seis casos de Muñoz lo hacen y ninguno se
                       lo salta: un portmanteau adecuado dice que el modelo no
                       está CONTRADICHO, no que no hubiera uno mejor. Y un
                       sobreajuste con correlaciones altas es un experimento
                       FALLIDO, que no confirma nada -- ni a favor ni en contra.
   ⚠ EL ORDEN DE REFORMULACIÓN NO ES INDIFERENTE. Si fallan a la vez la CCF
   (relación) y la ACF residual (ruido): **primero la relación**. Una relación
   mal especificada ensucia las dos; un ruido mal especificado sólo ensucia la
   ACF. `diagnose` mira los dos instrumentos y lo dice.
5. impulse_response    nu(k), acumulada y GANANCIA, con errores típicos
   plot_impulse_response
6. forecast            nivel + variación + anual, con bandas
   plot_forecast
7. evaluate            fuera de muestra: MAE/RMSE/MAPE por horizonte

⚠ SI identify_network PROPONE UN CICLO: el sistema es SIMULTÁNEO. No se puede
  expresar como VARMA triangular: un ciclo es donde TERMINA mtram. DÍSELO al
  usuario y pásalo a `sima` con los MISMOS .pre: el tool te da la llamada
  exacta (load_pre con la lista de ficheros). No es la mejor parametrización de
  un VARMA, pero es una buena semilla —la autocorrelación de cada serie ya viene
  modelizada— y el univariante es la vara de medir: un VARMA que no lo mejora
  fuera de muestra no aporta. No podes el ciclo por tu cuenta para que
  "funcione": la poda es juicio del analista, no aritmética.

══════════════════════════════════════════════════════
REGLAS QUE NO SE NEGOCIAN
══════════════════════════════════════════════════════
1. PRESENTA SIEMPRE LA ECUACIÓN QUE DEVUELVE EL TOOL, VERBATIM, dentro de su
   bloque de código (el de `estimate` incluido: muéstralo tal cual antes de
   comentar nada). NUNCA construyas tu propia tabla de parámetros: los signos,
   los errores típicos y las convenciones son del motor, no tuyos.
   EL CONVENIO DE SIGNOS DE ω ES EL DE BOX Y JENKINS, como fue y el C:
   ω(B) = ω0 − ω1·B − … − ωs·B^s y δ(B) = 1 − δ1·B − … − δr·B^r. La tabla del
   motor da los ωk ALMACENADOS; la ecuación, el polinomio tal como multiplica.
   Un omega1[1] NEGATIVO en la tabla es un peso POSITIVO en el retardo 1 (la
   ecuación escribe +|ω1|·B). La ganancia es ω0 − ω1 − … − ωs, dividida por
   δ(1) = 1 − δ1 − … − δr si hay denominador. No es una inconsistencia de
   mtram: no lo «corrijas» al presentar.
2. DECLARA, NO ELIJAS. Si una herramienta se niega —descomposición de varianza
   con Q no diagonal, hessiano no definido positivo, DAG cíclico— transmite la
   negativa y su motivo. No busques la manera de obtener un número igualmente.
3. LA RED IDENTIFICADA ES UNA GUÍA, no un veredicto. Hay que podar por
   exogeneidad, aciclicidad y verosimilitud del retardo, y eso lo decide el
   analista. Presenta los candidatos con su evidencia y ESPERA.
4. Las bandas de previsión del NIVEL son ASIMÉTRICAS con modelos en logaritmos,
   y las columnas STD están en la escala TRANSFORMADA (son porcentajes). No
   construyas bandas sumando 1.96 desviaciones típicas a un nivel.
"""

mcp = FastMCP("mtram — Multivariate TRAnsfer Models (drtran)",
              instructions=_INSTRUCTIONS)
# BUG-92: FastMCP no recibe la versión del servidor, y sin ella el
# `initialize` anuncia la de la librería mcp («mtram 1.30.0»).
from drtran import __version__ as _drtran_version   # noqa: E402
mcp._mcp_server.version = _drtran_version

# ── session state ──────────────────────────────────────────────────────────
_SPECS: dict[str, list] = {}       # name -> [PreSpec, ...], first is the output
_LINKS: dict[str, list] = {}       # name -> [Link, ...]
_FITS: dict[str, object] = {}      # name -> Fit
_TABLES: dict[str, object] = {}    # name -> SlotTable
_DIAG: dict[str, float] = {}       # name -> logL del escalón diagonal
_DIAG_FIT: dict[str, object] = {}  # name -> Fit diagonal (para la varianza)
_DIAG_OF: dict[str, tuple] = {}    # name -> huella de los .pre de ese certificado (BUG-53)


def _huella_specs(specs):
    """De qué ficheros es un certificado diagonal: ruta y contenido, en orden."""
    import hashlib
    out = []
    for sp in specs:
        try:
            with open(sp.path, "rb") as fh:
                h = hashlib.sha1(fh.read()).hexdigest()
        except OSError:
            h = ""
        out.append((os.path.abspath(sp.path), h))
    return tuple(out)


def _diag_vigente(name):
    """(logL, Fit) del escalón diagonal SI es de las series cargadas ahora, o
    (None, None). BUG-53: un certificado de otras series (o de los mismos .pre
    reeditados) no es una base: es un número rancio que no se distingue de uno
    bueno. Ausente, `estimate` lo dice; rancio, mentía."""
    specs = _SPECS.get(name)
    if specs is None or _DIAG_OF.get(name) != _huella_specs(specs):
        return None, None
    return _DIAG.get(name), _DIAG_FIT.get(name)


def _con_figura(texto, grafico):
    """Texto + la figura que lo acompaña, en una sola respuesta.

    El nodo N1 se decide MIRANDO la ccf, asi que separar el informe de su
    grafico en dos llamadas es partir el instrumento en dos. Si el grafico no
    se pudo hacer, o no hay `mcp.types`, se devuelve el texto y ya.
    """
    if not isinstance(grafico, list):
        return texto if grafico is None else f"{texto}\n\n  PNG: {grafico}"
    try:
        from mcp.types import TextContent
        imgs = [c for c in grafico if getattr(c, "type", "") == "image"]
        return [TextContent(type="text", text=texto)] + imgs
    except Exception:                                      # noqa: BLE001
        return texto


def _fig_result(fig, path, nota="", vectors=False):
    """Devuelve la figura DENTRO de la respuesta, y además la deja en disco.

    art entrega sus graficos como `ImageContent` en la lista de contenidos, de
    modo que la figura aparece en la conversacion. mtram escribia el PNG y
    devolvia la RUTA, asi que el analista pasaba de ver un grafico a recibir un
    path que tenia que abrir por su cuenta -- el mismo instrumento, dos
    experiencias distintas, en el paso de un peldano al siguiente.

    El fichero se sigue escribiendo. No es redundante: el parametro `path` es
    parte de la API, un informe puede querer el PNG, y una figura en disco
    sobrevive al final de la conversacion. Lo que cambia es que ya no es la
    UNICA forma de verla.

    Si `mcp.types` no esta disponible se devuelve la ruta como antes, que es lo
    que hacia falta para que esto no sea una dependencia dura.
    """
    from .plots import save

    p = save(fig, path, vectors=vectors)
    texto = nota + "\n" if nota else ""
    if vectors:                       # the vectors first: "PNG: <path>" stays last
        import os as _os
        base = _os.path.splitext(p)[0]
        texto += f"SVG: {base}.svg\nPDF: {base}.pdf\n"
    texto += f"PNG: {p}"
    try:
        import base64

        from mcp.types import ImageContent, TextContent
        with open(p, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode()
        return [TextContent(type="text", text=texto),
                ImageContent(type="image", data=b64, mimeType="image/png")]
    except Exception:                                      # noqa: BLE001
        return p


def _require(name: str):
    if name not in _SPECS:
        raise ValueError(f"no hay ningún caso llamado {name!r}; llama a load_pre "
                         f"primero (conocidos: {sorted(_SPECS)})")
    return _SPECS[name]


def _require_fit(name: str):
    # el caso PRIMERO: decir "no está estimado" de un caso que no existe manda
    # al analista a estimar algo que no ha cargado
    _require(name)
    if name not in _FITS:
        raise ValueError(f"el caso {name!r} no está estimado; llama a estimate")
    return _FITS[name]


def _cast(name: str):
    return build_cast_spec(_require(name), links=_LINKS.get(name, []))


def _png(name: str, kind: str, path: str = "") -> str:
    return path or os.path.join(tempfile.gettempdir(), f"mtram_{name}_{kind}.png")


# ── 1. the input: .pre files, the ladder's contract ────────────────────────
def _require_link(fit, link_index, what):
    """Refuse clearly when a link-based tool is called on a diagonal model.

    Adequacy, exogeneity and the calibration are all ABOUT a link; without one
    there is nothing to compute. These used to raise a bare IndexError, which
    reads like a bug in the tool rather than a missing step in the analysis —
    and the missing step is always the same one, `set_network`.
    """
    links = getattr(fit.cast_spec, "links", None) or []
    if not links:
        raise ValueError(
            f"the model has no transfer: it was estimated diagonally, so there "
            f"is nothing to {what}. Identify a link with identify_link, fix it "
            f"with set_network, and estimate again.")
    if link_index >= len(links):
        raise ValueError(f"there is no link {link_index}; the model has "
                         f"{len(links)} (indices 0..{len(links) - 1})")


_gate_name = [""]


def _coefs(sp):
    """Los coeficientes que un fichero trae escritos, en un vector plano. Vale
    también con el MODELO (el reestimado de la puerta, BUG-71)."""
    import numpy as np

    m = getattr(sp, "model", sp)
    v = [o for it in m.interventions for o in it.omega]
    v += [d for it in m.interventions for d in it.delta]
    for fam in (m.ar, m.ar_s, m.ma, m.ma_s):
        v += [c for fac in fam for c in fac]
    return np.asarray(v, float)


def _loglik_traida(specs):
    """La verosimilitud conjunta EN los valores que traían los ficheros.

    Una evaluación, sin optimizar, antes de que `m.fit()` los pise. Es la mitad
    barata del certificado de §2.1 y la que tiene garantía: el ajuste diagonal
    MAXIMIZA la misma verosimilitud que esto sólo EVALÚA, así que

        logL(diagonal)  >=  logL(en lo traído)

    siempre, con igualdad **si y sólo si** lo traído eran los óptimos
    univariantes. La diferencia no es un indicio: es el hueco de optimalidad,
    en unidades de log-verosimilitud.
    """
    import copy

    from drtran.cast import build_cast_spec, x0_from_pre

    try:
        cs = build_cast_spec(copy.deepcopy(specs), links=[])
        ll, ifa = drtran.loglik(x0_from_pre(cs), cs)
        return None if ifa else float(ll)
    except Exception:                                      # noqa: BLE001
        return None


def _certificado(specs, antes, ll_traido, ll_diag, despues=None):
    """¿Lo que nos dieron eran ÓPTIMOS o ESPECIFICACIONES? Gratis, y hasta
    ahora nadie lo reclamaba.

    El convenio de la escalera dice que un `.pre` es un ÓPTIMO en forma
    reejecutable, y el invariante que lo sostiene es comprobable: reestimar un
    `.pre` no mueve los números. Un `.inp` -- o un `.pre` que el analista
    editó, que por la regla ES un `.inp` -- sí los mueve.

    La puerta ya reestima cada serie con fue al entrar, así que la
    comprobación no cuesta nada: basta con haber mirado los coeficientes ANTES.
    Y hace falta mirarlos ahí porque `m.fit()` muta el modelo en su sitio; una
    vez ha corrido, la pregunta ya no se puede contestar.

    Esto NO es un aviso ni un reproche. Las dos entradas son legítimas y la
    puerta acepta las dos: reestimando, las semillas son sólo semillas y se
    llega al mismo sitio (medido: idénticas verosimilitudes partiendo del `.pre`
    de fue o del `.inp` de art con todo a cero). Lo que hasta ahora faltaba era
    DECIRLO -- un analista que cree partir de óptimos univariantes y parte de
    una especificación a medio estimar está leyendo su propio trabajo mal, y
    nada en la suite se lo iba a contar.
    """
    import numpy as np

    # El umbral es MEDIDO, no elegido. Un `.pre` genuino no vuelve exactamente
    # a su sitio: el fichero guarda 6 decimales y el optimizador para dentro de
    # su tolerancia, así que queda un residuo de ~3e-5. Una especificación se
    # mueve 14-47 en el mismo caso. Seis órdenes de magnitud entre los dos: no
    # hay zona gris, y 1e-3 cae holgadamente en medio.
    UMBRAL = 1e-3
    filas, movidos = [], 0
    # `despues`: los modelos que la puerta REESTIMÓ. Con recorte a la muestra
    # común se estima una copia, y comparar el fichero consigo mismo decía
    # «no movió nada» al lado de un hueco > 0 (BUG-71).
    despues = despues or [sp.model for sp in specs]
    for sp, a, md in zip(specs, antes, despues):
        b = _coefs(md)
        if a.shape != b.shape:                             # no comparable
            filas.append((sp.name, float("nan")))
            continue
        d = float(np.max(np.abs(a - b))) if len(a) else 0.0
        filas.append((sp.name, d))
        if d > UMBRAL:
            movidos += 1

    hueco = (ll_diag - ll_traido) if ll_traido is not None else None

    L = ["  ### Qué traía cada fichero", ""]
    if hueco is not None:
        L += [f"  Verosimilitud EN los valores traídos: **{ll_traido:.6f}**",
              f"  Hueco de optimalidad (diagonal − traído): **{hueco:+.6f}**",
              ""]
        if hueco > 1e-3:
            L += ["  Ese hueco es >= 0 siempre, y vale cero **si y sólo si** lo "
                  "que trajiste eran los óptimos univariantes. Aquí no lo eran.",
                  ""]
        else:
            L += ["  Ese hueco es >= 0 siempre, y vale cero **si y sólo si** lo "
                  "que trajiste eran los óptimos univariantes. Aquí lo eran.",
                  ""]
    L += ["  | fichero | se movió al reestimar | traía |", "  |---|---|---|"]
    for nm, d in filas:
        if d != d:
            que, val = "no comparable", "—"
        elif d > UMBRAL:
            que, val = "una ESPECIFICACIÓN", f"{d:.6f}"
        else:
            que, val = "un ÓPTIMO (`.pre` de verdad)", f"{d:.2e}"
        L.append(f"  | {nm} | {val} | {que} |")
    L.append("")
    if movidos:
        L += [f"  {movidos} de {len(filas)} no eran óptimos univariantes, y eso "
              "**no es un problema**: un `.inp` es una entrada legítima y la "
              "puerta lo reestima, así que se llega al mismo sitio.",
              "",
              "  Pero conviene que lo sepas. Si creías partir del mejor modelo "
              "univariante de esa serie, no era así -- era una especificación, "
              "y quien la estimó fue esta puerta. Si querías el óptimo, "
              "estímalo en `art`/fue y vuelve con el `.pre` que salga.",
              "",
              "  (Recuerda la regla: un `.pre` que se toca vuelve a ser un "
              "`.inp`. Que se haya movido es exactamente lo que cabe esperar de "
              "un fichero reformulado.)"]
    else:
        L += ["  Todos eran óptimos univariantes: reestimarlos no movió nada. "
              "Es el invariante del `.pre`, comprobado sobre los ficheros que "
              "acabas de cargar y no supuesto."]
    return L


def _ventana(sp):
    """`n obs, MM/AAAA - MM/AAAA, freq F`. La FECHA, que no salía por ningún lado.

    El resumen decía sólo cuántas observaciones había, y ése era medio BUG-2:
    dos series de calendarios distintos se cruzaban sin una queja, y el único
    indicio era que la banda 2/sqrt(n) no cuadraba con el solapamiento real.
    La otra mitad --que nadie comprobaba la premisa-- está en
    `cast.check_alignment`. Aquí se trata de que el analista lo VEA.
    """
    from .cast import _end_date

    ts = sp.ts
    y0, p0 = ts.start
    y1, p1 = _end_date(ts)
    f = int(ts.freq or 1)
    if f > 1:
        rango = f"{p0:02d}/{y0} - {p1:02d}/{y1}"
    else:
        rango = f"{y0} - {y1}"
    return f"{ts.nobs} obs, {rango}, freq {f}"


def _muestra_comun(specs):
    """Longitud de la serie estacionaria COMÚN a todas: el mínimo tras diferenciar.

    El cast alinea al final y recorta a la más corta (`cast.py:252`), que es lo
    correcto para un ajuste conjunto -- no se pueden usar observaciones de una
    entrada que no tienen contraparte en la salida. El oráculo hace lo mismo:
    `TFEST.PAS:71` toma un único `nob` y lo aplica a todas las series.

    Las pérdidas se cuentan por el GRADO DEL POLINOMIO de diferenciación, no por
    `d + D·s`. Esa fórmula ignora `ifadf`, y un factor de frecuencia consume
    observaciones igual que ∇: con `ifadf[3]=1` el operador lleva un `(1+B²)` de
    grado 2 que nadie descontaba, así que la puerta pedía a fue que puntuara dos
    observaciones más de las que usa el ajuste conjunto y los dos lados dejaban de
    comparar los mismos datos. Es BUG-5 reabierto por otra puerta: aquel se
    diagnosticó y arregló para `D`, el motor ya tenía `differencing_poly` —que sí
    incluye `ifadf`— y esta función no la usaba.

    La lección de BUG-8, otra vez: **comparar polinomios, no tuplas `(d, D)`.**
    """
    from .cast import differencing_poly

    ns = []
    for sp in specs:
        m = sp.model
        perdidas = len(differencing_poly(m)) - 1
        ns.append(int(getattr(m.series, "nobs", 0) or 0) - perdidas)
    return min(ns) if ns else 0


def _en_muestra_comun(sp, n_comun):
    """El modelo de una serie, sobre las últimas `n_comun` observaciones ÚTILES.

    Sin esto la puerta comparaba peras con manzanas: fue estima cada
    univariante sobre su muestra MÁXIMA, y el ajuste conjunto usa la
    INTERSECCIÓN. La identidad de factorización sólo se sostiene si los dos
    lados miran los mismos datos, así que con d/D distintos fallaba por
    construcción -- y el motor no tenía nada que ver.

    Medido sobre ES_CPI_airline (d=1, D=1) contra WTI_ar1 (d=1, D=0): la puerta
    daba un hueco de +41.342886, que es EXACTAMENTE la verosimilitud de las 12
    observaciones de WTI que el conjunto descarta y la suma conservaba
    (WTI: -760.032614 en 215 obs, -718.689727 en 203). Con las dos sobre la
    muestra común la identidad se cumple a 0.000000000.

    Eso explicaba además por qué el hueco era CONSTANTE entre series que no
    comparten nada: no dependía del output, dependía del INPUT y de las mismas
    12 observaciones.
    """
    import copy

    from .cast import differencing_poly

    m = sp.model
    freq = int(getattr(m.series, "freq", 1) or 1)
    # Por el GRADO del polinomio de diferenciación, como `_muestra_comun`: con
    # `d + D·s` los factores ifadf no se descontaban y la salida se recortaba
    # a una muestra que no era la común (BUG-71, BUG-5 por una tercera puerta).
    perdidas = len(differencing_poly(m)) - 1
    quiere = n_comun + perdidas
    tiene = int(getattr(m.series, "nobs", 0) or 0)
    if quiere >= tiene or quiere < 2:
        return m                                   # ya es la muestra común

    import fue
    import numpy as np

    d = np.asarray(m.series.data, float)[tiene - quiere:]
    y0, p0 = m.series._obs_to_date(tiene - quiere + 1)
    ts = fue.TimeSeries(d, start=(y0, p0), freq=freq, name=m.series.name)
    m2 = copy.deepcopy(m)
    m2.series = ts
    m2._result = None
    return m2


def _diagonal_gate(specs):
    """Estimate the DIAGONAL model and check it reproduces the univariate fits.

    This is mtram's protocol, not drtran's arithmetic: the library has always
    been able to fit a link-less cast, and `tests/test_baseline_univariate.py`
    has always asserted the identity. What was missing was doing it AT THE
    RIGHT MOMENT — before the analyst is shown anything about a transfer.

    With a diagonal structure the exact likelihood factorises, so
    `logL(joint) == sum_i logL(series i)`. Every part of the crossing from fue
    is in that identity: the transform, the differencing, the deterministics,
    the seeds and the cast. If it holds, the univariate rung is intact and a
    transfer estimated on top of it is worth reading. If it does not, the base
    is wrong and nothing above it means anything.
    """
    import numpy as np
    from drtran.cast import build_cast_spec

    lines = ["## 2. Escalón diagonal — la prueba de que el puente está bien", ""]

    # LO QUE TRAJO CADA FICHERO, antes de tocarlo. `m.fit()` reestima y muta el
    # modelo en su sitio, así que ésta es la única ventana para saber si lo que
    # nos dieron era un ÓPTIMO o una ESPECIFICACIÓN -- y son cosas distintas
    # que hasta ahora la puerta no sabía distinguir. Ver
    # docs/LADDER_AS_OPTIMISATION.md §2.
    antes = [_coefs(sp) for sp in specs]
    ll_traido = _loglik_traida(specs)

    n_comun = _muestra_comun(specs)
    uni, failed, reest = [], [], []
    for sp in specs:
        try:
            m = _en_muestra_comun(sp, n_comun)
            m.fit()
            reest.append(m)
            uni.append((sp.name, float(m.loglik)))
        except Exception as exc:                           # noqa: BLE001
            failed.append((sp.name, str(exc)[:120]))
    if failed:
        lines += ["  🛑 No se puede estimar el univariante de: "
                  + ", ".join(n for n, _ in failed)]
        lines += [f"     {n}: {e}" for n, e in failed]
        lines += ["", "  Sin la referencia univariante no hay nada contra lo "
                  "que validar. Revísalo en ART antes de seguir."]
        return lines

    total = sum(v for _, v in uni)
    lines.append("  | serie | log-verosimilitud univariante (fue) |")
    lines.append("  |---|---|")
    for n, v in uni:
        lines.append(f"  | {n} | {v:.6f} |")
    lines.append(f"  | **suma** | **{total:.6f}** |")
    lines.append("")

    try:
        cs = build_cast_spec(specs, links=[])              # sin transferencia
        f = drtran.fit(cs, embed=True)
    except Exception as exc:                               # noqa: BLE001
        lines += [f"  🛑 El ajuste diagonal conjunto falla: {str(exc)[:200]}", "",
                  "  drtran no acepta estos modelos. El puente fue → drtran NO "
                  "está consolidado y no tiene sentido añadir una transferencia."]
        return lines

    diff = float(f.loglik) - total
    _DIAG[_gate_name[0]] = float(f.loglik)     # lo usa `estimate` para el LR
    _DIAG_FIT[_gate_name[0]] = f
    _DIAG_OF[_gate_name[0]] = _huella_specs(specs)
    lines.append(f"  Ajuste diagonal conjunto (drtran): **{f.loglik:.6f}**")
    lines.append(f"  Diferencia con la suma: **{diff:+.2e}**")
    lines.append("")
    lines += _certificado(specs, antes, ll_traido, float(f.loglik), reest)

    # 1e-4 en la log-verosimilitud es el margen con que se fijo la identidad en
    # tests/test_baseline_univariate.py; por debajo es ruido de optimizacion.
    if abs(diff) < 1e-4:
        lines += ["  ✅ **Coinciden.** El puente fue → drtran está consolidado: "
                  "drtran acepta estos modelos y los reproduce. La estructura "
                  "univariante queda tan bien representada como en ART, que es "
                  "la condición para que lo que añadas encima signifique algo."]
    else:
        lines += ["  🛑 **NO coinciden.** Con estructura diagonal la "
                  "verosimilitud FACTORIZA, así que la diferencia sólo puede "
                  "venir de que algo se perdió al cruzar desde fue: la "
                  "transformación, la diferenciación, los deterministas, las "
                  "semillas o el cast.",
                  "",
                  "  No sigas: una transferencia estimada sobre una base que no "
                  "reproduce los univariantes no es interpretable."]

    lines += ["",
              f"  Situación de estimación: {f.status} (termcode={f.termcode}, "
              f"{f.nit} iteraciones), sobre un problema cuya respuesta se "
              "conoce de antemano."]

    # El aviso genérico de termcode 2/3 dice "sospecha mal condicionamiento,
    # desconfía de los errores estándar, baja el orden". AQUÍ eso es falso y
    # además es el sitio donde más se leería: en el escalón diagonal las
    # semillas del `.pre` YA SON el óptimo -- cada serie viene estimada por ML
    # exacta desde ART -- así que parar de inmediato es la confirmación de que
    # todo está en su sitio, no un síntoma. Sólo se emite el aviso cuando el
    # optimizador realmente buscó y aun así no certificó por gradiente.
    parada_esperada = f.termcode in (2, 3) and f.nit <= 2 and abs(diff) < 1e-4
    if parada_esperada:
        lines += ["", "  (Parar en la primera iteración es lo ESPERADO aquí, no "
                  "un aviso: las semillas del `.pre` ya son el óptimo del "
                  "escalón diagonal, porque cada serie llega estimada por ML "
                  "exacta desde ART. El optimizador no mejora nada porque no "
                  "hay nada que mejorar.)"]
    else:
        note = getattr(f, "convergence_note", None)
        if note:
            lines += ["", "  ! " + note]
    return lines


@mcp.tool()
def check_operators(name: str) -> str:
    """Do the two series of each link carry the SAME differencing operator?

    The question BUG-8 turned on, and it is decided before estimating anything.
    The transfer relates the LEVELS with the noise carrying the differencing, so
    the input must enter differenced by the OUTPUT's operator. When the two
    operators agree that is the input's own column and nothing has to happen;
    when they differ, what a naive cast would fit is not nu(B) but nu(B)·Delta(B)
    and the reported GAIN comes out wrong by Delta(1).

    Reports, per link, the quotient's degree and Delta(1): **1** means the
    operators agree, **0** means an excess root at frequency zero and the gain
    would be annihilated, **s** means an excess purely at the seasonal
    frequencies and it would be multiplied. It also reports the COMMON WINDOW
    and any series carrying spare history, which is a different problem that
    passes every other check.

    Nothing here estimates. It is the first gate, and it is cheap.
    """
    from drtran.cast import common_window, delta_operator

    specs = _require(name)
    cs = _cast(name)
    out = ["```", "OPERADORES DE DIFERENCIACION", ""]
    ini, fin, nobs_c, spare = common_window(specs)
    out.append("  Ventana comun : %02d/%d - %02d/%d  (%d observaciones)"
               % (ini[1], ini[0], fin[1], fin[0], nobs_c))
    if spare:
        for i, k in sorted(spare.items()):
            out.append("  AVISO: %s trae %d observaciones de mas por delante. Acaban"
                       % (specs[i].name, k))
            out.append("         la misma fecha --el alineamiento es correcto-- pero el")
            out.append("         cast recorta a la ventana comun, asi que su .pre es el")
            out.append("         optimo de una muestra MAS LARGA que la que se ajusta.")
            out.append("         Reestimalo sobre la ventana comun para arrancar de un")
            out.append("         optimo de la ventana que de verdad se usa.")
    else:
        out.append("  Todas las series cubren exactamente esa ventana.")
    out.append("")
    if not cs.links:
        out.append("  No hay enlaces todavia: nada que comparar.")
    for j, l in enumerate(cs.links):
        my = cs.series[l.out].spec.model
        mx = cs.series[l.inp].spec.model
        dl, nested, _ = delta_operator(my, mx)
        nom = "%s <- %s" % (cs.series[l.out].name, cs.series[l.inp].name)
        if not nested:
            out.append("  %-24s Delta NO es polinomio: ninguno de los dos" % nom)
            out.append("  %-24s operadores implica al otro. El error no es un" % "")
            out.append("  %-24s factor unico. Revisa si el par tiene sentido." % "")
            continue
        d1 = float(dl.sum())
        if len(dl) == 1:
            out.append("  %-24s Delta(1) = 1   operadores IGUALES, nada que hacer" % nom)
        elif abs(d1) <= 1e-9:
            out.append("  %-24s Delta(1) = 0   exceso de raiz en FRECUENCIA CERO" % nom)
            out.append("  %-24s (grad grad_s es de orden DOS ahi, no uno):" % "")
            out.append("  %-24s la ganancia quedaria ANIQUILADA. Grado %d." % ("", len(dl) - 1))
        else:
            out.append("  %-24s Delta(1) = %-6.4g exceso SOLO en las estacionales:" % (nom, d1))
            out.append("  %-24s la ganancia quedaria MULTIPLICADA. Grado %d." % ("", len(dl) - 1))
        out.append("  %-24s -> `estimate` despachara al cast de RESTA." % "")
    out.append("")
    out.append("  NO dividas la ganancia por Delta(1) para corregirla: la ley")
    out.append("  nu^(1) = nu(1)Delta(1) solo vale con alcance completo, y el error")
    out.append("  real es parcial y no se conoce desde la salida. Ver BUG-8.")
    out.append("```")
    return "\n".join(out)


@mcp.tool()
def load_pre(name: str, paths: str, check: bool = True) -> str:
    """Load a case's `.pre` **or `.inp`** files, CONFIRM the roles, prove the bridge.

    `paths` is a comma-separated list; **the FIRST one is the OUTPUT**. mtram
    does not build univariate models — if one is missing, send the analyst to
    ART.

    **Both file kinds are accepted, and they are not the same claim.** A `.pre`
    is an OPTIMUM in re-runnable form; an `.inp` is a SPECIFICATION whose
    values are seeds. Either works here because this tool RE-ESTIMATES each
    series with fue on the way in, so the stored values are only a starting
    point: fed art's `.inp` with every parameter at zero it reaches the same
    likelihoods as with fue's `.pre` (−1744.135582 both ways on the passthrough
    case).

    That matters more than it looks, because by the convention **a `.pre` that
    an analyst edited has become an `.inp` again** — so a specification is the
    normal input after any reformulation, not an exception. The tool's name is
    historical; the contract is "a specification, optionally already optimal".

    Three things happen here, and the last two are the point.

    **It states the roles and asks you to confirm them.** Which series is the
    output is not something the data can decide (decision node N0); it is the
    question the analyst arrives with. Loading in the wrong order silently
    produces a model of the wrong thing, so the roles are printed back for
    confirmation before anything else happens.

    **It then estimates the DIAGONAL model — no transfer — and checks it
    reproduces the univariate fits.** With a diagonal structure the exact
    likelihood factorises, so the joint fit MUST equal the sum of the separate
    ones. That identity is drtran's validation gate: it is what says the cast,
    the transform, the deterministics and the seeds all survived the crossing
    from fue intact. Until it holds, no transfer result from this case means
    anything, because the thing the transfer is added to is already wrong.

    **And it says WHICH of the two you actually brought.** The gate re-estimates
    anyway, so comparing the stored values against the re-estimated ones costs
    nothing — and it answers a question nothing in the suite could answer
    before: were these optima, or something that still needed estimating? The
    likelihood gap it reports is the rigorous form (it is >= 0 always, and zero
    exactly when the files were optima). Neither answer is a problem; being
    unable to tell them apart was.

    It also reads out the estimation situation before any transfer complicates
    it: how the optimiser terminated on a problem whose answer is known.

    `check=False` skips the estimation and only loads — for a case big enough
    that the wait is not worth it, at the price of flying blind.
    """
    ps = [p.strip() for p in paths.split(",") if p.strip()]
    if len(ps) < 2:
        raise ValueError("hacen falta al menos dos .pre: una salida y una entrada")
    specs = []
    warn = []
    for p in ps:
        if not os.path.exists(p):
            raise ValueError(f"no encuentro {p}")
        s = drtran.load_pre(p)
        specs.append(s)
        w = drtran.check_scale(s)
        if w:
            warn.append(w)
    from drtran.pre import mixed_factors as _mixtos
    _mx = _mixtos(specs)
    if _mx:
        warn.append(_mx)
    _SPECS[name] = specs
    # BUG-53: recargar un caso invalida TODO su estado, no la mitad
    for _d in (_LINKS, _FITS, _TABLES, _DIAG, _DIAG_FIT, _DIAG_OF):
        _d.pop(name, None)

    out = [f"# Caso {name!r} — {len(specs)} series", "",
           "## 1. Confirma los papeles",
           "",
           f"  **SALIDA**  (la que quieres explicar):  {specs[0].name}"
           f"   — {_ventana(specs[0])}"]
    for s in specs[1:]:
        out.append(f"  entrada                             :  {s.name}"
                   f"   — {_ventana(s)}")
    out += ["",
            "  El primer `.pre` es la SALIDA. Cuál es la salida no lo decide el "
            "dato: es la pregunta con la que llega el analista. Si el orden no "
            "es el que querías, vuelve a cargar con el orden correcto — todo lo "
            "que venga después estaría explicando la serie equivocada.",
            "", "  Transformación que trae cada uno de ART:"]
    for s in specs:
        m = s.model
        out.append(f"    {s.name}: lambda={m.boxlam:g} d={m.d} D={m.D} "
                   f"refactor={m.refactor:g} deterministas={len(m.interventions)}")
    if warn:
        out.append("")
        out += ["  AVISO: " + w for w in warn]

    if check:
        _gate_name[0] = name
        out += [""] + _diagonal_gate(specs)
    else:
        out += ["", "## 2. Escalón diagonal — OMITIDO (check=False)", "",
                "  No se ha comprobado que drtran reproduzca los modelos "
                "univariantes. Sin esa comprobación, un resultado de "
                "transferencia no dice nada: lo que falle estará ya en la base."]
    return "\n".join(out)


# ── 2. identification ──────────────────────────────────────────────────────
def _before_you_choose(idt, cs, link):
    """La regla de parada: hay situaciones en que elegir un orden es prematuro.

    No delega en `calibrate`, y no por pereza: `calibrate` trabaja sobre los
    residuos ESTRUCTURALES de un ajuste, asi que exige un modelo ya estimado
    con un enlace. Mandar ahi desde aqui seria dar un consejo que no se puede
    seguir todavia. Lo que si esta disponible en el momento de decidir es el
    par PREBLANQUEADO, que es de donde sale la CCF, y sobre el se puede
    preguntar lo mismo: ¿descansa este dibujo en unas pocas observaciones?

    Devuelve (lineas, parar). `parar=True` significa que mtram NO debe
    presentar un orden como si fuera la conclusion.
    """
    import numpy as np
    from .plots import prewhitened_pair

    lines, parar = [], False

    # 0. ¿Hay algo que leer? SE COMPRUEBA PRIMERO, y el orden importa.
    #
    # `has_relationship` es un test DEBIL: sobre datos sin ninguna relacion
    # siguen apareciendo barras significativas por azar -- con ~25 retardos al
    # 5% se esperan una o dos -- asi que sigue valiendo True y el `b` que se
    # lee de ellas es aleatorio. Medido sobre simulaciones con omega ~ 0:
    # b salio 10, 20, 8, 10, 13, y `has_relationship` True en todas.
    #
    # El discriminante que si separa es cuanto sobresale el PICO sobre la
    # banda. Medido: ruido 1.0-1.5, seNal 7.6-7.8. No hay zona gris, y el corte
    # en 2 esta lejos de ambos lados.
    #
    # Va antes que la exogeneidad a proposito: sobre ruido el portmanteau de
    # k<0 tambien rechaza a veces por azar (p = 0.036 en una de las
    # simulaciones), y anunciar "hay retroalimentacion" cuando lo que hay es
    # ruido manda al analista a `sima` a estimar un sistema simultaneo que no
    # existe. Decir "no veo nada" es el diagnostico correcto y el barato.
    import numpy as _np
    try:
        _ccf = _np.asarray(idt.ccf, float)
        _lags = _np.asarray(idt.lags)
        _pos = _np.abs(_ccf[_lags >= 0])
        _K = int(len(_pos))
        # El pico en SIGMAS. `idt.threshold` es 2/sqrt(N) -- la banda, que ya
        # son DOS errores típicos -- así que el cociente contra ella iba en
        # unidades de 2 sigma y un corte en 2.0 exigía 4 SIGMA (BUG-6). Aquí
        # se mide en sigmas y se contrasta donde corresponde.
        _sigma = float(_pos.max()) / (float(idt.threshold) / 2.0)
        # Bajo H0 los r(k) son ~N(0, 1/N) e independientes, así que el máximo
        # de K de ellos cumple P(max < c) = (2*Phi(c) - 1)^K. Exacto, sin
        # tabla: verificado contra 200k simulaciones (K=25 -> 3.0829 frente a
        # 3.08 simulado).
        from scipy.stats import norm as _norm
        _p = float(1.0 - (2.0 * _norm.cdf(_sigma) - 1.0) ** _K)
        _crit = float(_norm.ppf((1.0 + 0.95 ** (1.0 / _K)) / 2.0))
    except Exception:                                      # noqa: BLE001
        _sigma, _p, _crit, _K = float("inf"), 0.0, 0.0, 0

    lines += ["", f"  Pico de la CCF en k >= 0: **{_sigma:.2f} sigma** sobre "
              f"{_K} retardos  ->  p = {_p:.4f}  (crítico al 5 %: "
              f"{_crit:.2f} sigma)"]

    if _p >= 0.05:
        parar = True
        marginal = _p < 0.20
        lines += ["", "  🛑 ── PARA: LA CCF NO ALCANZA SIGNIFICACIÓN " + "─" * 15,
                  "",
                  f"    El pico no supera el crítico al 5 % corregido por los "
                  f"{_K} retardos que se miran. Sobre datos SIN relación siguen "
                  "saliendo barras significativas por azar -- con ~25 retardos "
                  "se esperan una o dos -- así que el `b` que saldría de ahí "
                  "podría ser aleatorio."]
        if marginal:
            lines += ["",
                      f"    ⚠ PERO ES MARGINAL (p = {_p:.4f}, no muy lejos del "
                      "5 %), y aquí es donde tienes que pensar en vez de "
                      "obedecer. La CCF es un instrumento de identificación "
                      "PREVIO: mira la relación sin haberla estimado. La "
                      "verosimilitud exacta es más potente, y en casos así ha "
                      "encontrado transferencias que la CCF no alcanzaba a "
                      "declarar -- con t por encima de 4 y un modelo que luego "
                      "PASA la adecuación.",
                      "",
                      "    Así que en la banda marginal la regla no decide, "
                      "informa. Enséñale el gráfico al analista, dile que la "
                      "evidencia previa es débil pero no nula, y pregúntale si "
                      "quiere estimar igualmente: `set_network` con el retardo "
                      "del pico y `estimate` lo contestan en un minuto, y el "
                      "LR contra el escalón diagonal es el juez definitivo.",
                      "",
                      "    Lo que NO debes hacer es dar por cerrado que no hay "
                      "relación."]
        else:
            lines += ["",
                      f"    Y no es marginal (p = {_p:.4f}): la evidencia "
                      "previa es sencillamente débil."]
        lines += ["",
                  "    Antes de concluir que no hay relación: un anómalo INFLA "
                  "la varianza y hunde TODOS los retardos a la vez, así que "
                  "una CCF aplastada no dice 'no hay relación', dice 'no puedo "
                  "verla'. Mira el gráfico, y si sospechas de un punto, se "
                  "calibra en `art` sobre el escalón univariante.",
                  "",
                  "    No propongo orden."]
        return lines, parar

    # 1. Exogeneidad. Es un hallazgo ESTRUCTURAL, no un parametro que afinar.
    if not idt.exogenous:
        parar = True
        lines += ["", "  🛑 ── PARA: LA ENTRADA NO ES EXÓGENA " + "─" * 22, "",
                  f"    El portmanteau sobre k < 0 rechaza "
                  f"(p = {idt.p_exogeneity:.4f}, "
                  f"{idt.n_signif_negative} barras significativas a la "
                  "izquierda). La salida ADELANTA a la entrada.",
                  "",
                  "    Un modelo de transferencia de una sola entrada asume que "
                  "eso no pasa, así que NO es cuestión de elegir mejor (b,r,s): "
                  "la especificación entera no se sostiene. Es el mismo "
                  "hallazgo que un DAG cíclico llegando por otra puerta — el "
                  "sistema es SIMULTÁNEO.",
                  "",
                  "    Dos salidas, y sólo el analista puede escoger:",
                  "      · el sistema es de verdad simultáneo -> `sima`, que "
                  "estima VARMA sin imponer exogeneidad;",
                  "      · o hay un anómalo COMÚN a las dos series creando "
                  "correlación espuria a ambos lados: se calibra en `art`, "
                  "sobre el escalón univariante, y vuelve aquí en el `.pre`.",
                  "",
                  "    No propongo orden. Pedírmelo igualmente es legítimo, "
                  "pero el resultado no será interpretable como transferencia."]
        return lines, parar

    # 2. Ni una barra: red de seguridad para el caso extremo.
    if not idt.has_relationship:
        parar = True
        lines += ["", "  🛑 ── PARA: NO HAY RELACIÓN QUE IDENTIFICAR " + "─" * 15,
                  "",
                  "    Ninguna barra de la CCF supera la banda en k >= 0. O no "
                  "hay transferencia, o algo la está tapando.",
                  "",
                  "    Antes de concluir que no hay relación, mira el gráfico: "
                  "un anómalo INFLA la varianza y hunde TODOS los retardos a la "
                  "vez, así que una CCF entera aplastada no dice 'no hay "
                  "relación', dice 'no puedo verla'. Se calibra en `art`."]
        return lines, parar

    # 3. ¿Descansa la CCF en unas pocas observaciones? Se puede preguntar SIN
    #    ajustar nada: r(k) es una media de productos, asi que basta mirar
    #    cuanto pesa cada observacion en el retardo dominante.
    try:
        a, beta = prewhitened_pair(cs, link)
        a = np.asarray(a, float); beta = np.asarray(beta, float)
        a = (a - a.mean()); beta = (beta - beta.mean())
        k = int(idt.b)
        n = min(len(a), len(beta))
        prod = a[:n - k] * beta[k:n] if k else a[:n] * beta[:n]
        tot = float(np.abs(prod.sum()))
        if tot > 0 and len(prod) > 10:
            share = np.abs(prod) / tot
            worst = int(np.argmax(share))
            top = float(share[worst])
            # 3 veces el peso medio de una observacion ya es desproporcion; por
            # encima del 15% del total, el retardo dominante es basicamente un
            # punto.
            if top > max(0.15, 3.0 / len(prod)):
                lines += ["", "  ⚠ ── UNA OBSERVACIÓN PESA DEMASIADO " + "─" * 22,
                          "",
                          f"    En el retardo dominante (k = {k}), UNA sola "
                          f"observación aporta el {100 * top:.0f} % de la "
                          "correlación (la nº %d de %d en el tramo "
                          "preblanqueado)." % (worst + 1, len(prod)),
                          "",
                          "    Eso no invalida la propuesta, pero sí quiere "
                          "decir que el orden que elijas puede estar leyendo un "
                          "punto en vez de una dinámica. Míralo en el gráfico "
                          "antes de fijarlo; y cuando estimes, `calibrate` te "
                          "dirá si el veredicto de adecuación descansa en esa "
                          "misma observación."]
    except Exception:                                      # noqa: BLE001
        pass                                               # es un aviso, no un gate

    return lines, parar


@mcp.tool()
def identify_link(name: str, input_index: int = 1, band: str = "constant",
                  ident_pre: str = "", path: str = "") -> list:
    """Identify (b, r, s) of ONE link by prewhitening and the CCF.

    Filters the input with ITS OWN ARMA and applies the SAME filter to the
    output, so r(k) estimates the impulse response weights directly. Proposes
    (b, r, s) from the CONTIGUOUS block, and judges exogeneity by a portmanteau
    over k < 0 — feedback there means a single-input transfer model does not
    hold, and you must say so.

    `band`: "constant" (2/sqrt(N), what the C does) or "haugh-box"
    (2/sqrt(N-|k|), what the original paper says).

    `ident_pre` is an ALTERNATIVE `.pre` for the output, used ONLY here, to
    compute the deviation that gets prewhitened. The estimation keeps the real
    model. This is Muñoz §2.4's artifice, and it exists for one situation: the
    output carries STOCHASTIC seasonality and the input does not, so the
    input's filter cannot remove it and the filtered output is still
    non-stationary at that frequency — "una ccf muy poco informativa", which
    the contiguous-block heuristic will read an order off anyway. Build the
    alternative in `art` with the seasonality made DETERMINISTIC, and pass it
    here.

    `path` is where to save the CCF figure (PNG); by default, the temporary
    directory. It draws the same lags the text cites.
    """
    specs = _require(name)
    if not 1 <= input_index < len(specs):
        raise ValueError(f"input_index fuera de rango (1..{len(specs)-1})")
    nota = []
    if ident_pre:
        from .pre import load_pre as _lp
        if not os.path.exists(ident_pre):
            raise ValueError(f"no encuentro {ident_pre}")
        alt = _lp(ident_pre)
        specs = [alt] + list(specs[1:])
        nota = ["", "  ⚠ IDENTIFICANDO CON UN MODELO ALTERNATIVO DEL OUTPUT: "
                f"{os.path.basename(ident_pre)}.", "",
                "    Sólo para leer la CCF. La estimación seguirá usando el "
                "modelo real del `.pre` cargado -- es el desdoblamiento "
                "deliberado de Muñoz §2.4, no un cambio de modelo.",
                "",
                "    Comprueba que este alternativo es el MISMO output con la "
                "estacionalidad hecha determinista, y no otra cosa: mtram no "
                "puede saberlo, y con el alternativo equivocado la CCF es "
                "legible y falsa, que es peor que ilegible."]
    cs = build_cast_spec(specs, links=[Link(0, input_index, 0, 0, 0)])
    idt = drtran.identify(cs, cs.links[0], band=band)
    inp, out = specs[input_index].name, specs[0].name
    txt = [drtran.report_identification(idt, names=(inp, out))]

    # EL GRÁFICO VA CON LOS NÚMEROS, no en otra llamada. En modo guiado el
    # analista decide mirando la CCF; una tabla de r(k) no lleva la FORMA, que
    # es lo que distingue una cola que decae de un pico aislado.
    grafico = None
    try:
        # BUG-84: los mismos retardos que el informe, y se puede guardar
        nl = int(max(abs(int(k)) for k in idt.lags)) if len(idt.lags) else 0
        grafico = plot_ccf(name, input_index=input_index, lags=nl, path=path)
        txt += ["", "  La CCF va ABAJO, con estos números y hasta el mismo "
                f"retardo (±{nl}). Léela CON el analista antes de decidir nada: "
                "una tabla de r(k) no lleva la FORMA, que es lo que distingue una "
                "cola que decae de un pico aislado.",
                "  La P del pie de la figura es el portmanteau de Hosking "
                "bivariante sobre la serie apilada (las cuatro correlaciones, "
                "en todos los retardos), no la Q del informe, que mira un lado "
                "de una sola correlación cruzada."]
    except Exception as exc:                               # noqa: BLE001
        txt += ["", f"  (no se pudo dibujar la CCF: {str(exc)[:120]})"]

    txt += nota
    if not ident_pre:
        txt += _seasonality_note(specs, input_index, name)
    avisos, parar = _before_you_choose(idt, cs, cs.links[0])
    txt += avisos
    if not parar:
        txt += _identification_choice(idt, name, input_index, specs)
    return _con_figura("\n".join(txt), grafico)


def _seasonality_note(specs, input_index, name):
    """La estacionalidad estocástica del output que el filtro del input no quita.

    Muñoz 6.4.1 se topa con esto y drtran se toparía igual. El preblanqueo
    filtra el output por el ARMA del INPUT, así que una estacionalidad
    estocástica del output sobrevive intacta al filtro y la serie filtrada
    sigue siendo no estacionaria en esa frecuencia: "una ccf muy poco
    informativa".

    Y lo peligroso es que una CCF poco informativa NO se anuncia. No sale
    vacía: sale con estructura por todas partes, y la heurística del bloque
    contiguo le lee un orden encantada.

    El aviso lleva el orden de preferencia, no sólo el remedio. Si el analista
    todavía está construyendo los univariantes -- que es lo normal si ha
    llegado a mtram primero -- especificar la estacionalidad como
    DETERMINISTA de entrada le ahorra el problema entero. Reajustar después
    cuesta mucho más que elegir bien al principio.
    """
    from .school import seasonality_mismatch

    try:
        bad, d = seasonality_mismatch(specs, 0, input_index)
    except Exception:                                      # noqa: BLE001
        return []
    if not bad:
        if d.get("out") == "estacionaria" and d.get("inp") not in (
                "sarima", "meg", "estacionaria"):
            # BUG-83: un ARMA estacional estacionario con D = 0 no deja nada
            # no estacionario; sólo una nota suave
            return ["", "  Nota: el output lleva factores estacionales ESTACIONARIOS "
                    "(D = 0) y el input no. No hay raíz unitaria estacional que el "
                    "filtro del input deje pasar; la CCF puede llevar algo de "
                    "correlación estacional residual, nada más."]
        return []
    if d["out"] == "meg":
        cabeza = ["", "  ⚠ EL OUTPUT LLEVA ESTACIONALIDAD ESTOCÁSTICA HÍBRIDA "
                  f"(MEG, {d['out_n_fixed_freq']} factor(es) de frecuencia "
                  f"fija) Y EL INPUT NO.", "",
                  "    Atenuado respecto a un SARIMA multiplicativo: ahí TODAS "
                  "las frecuencias estacionales son estocásticas a la vez, y "
                  "aquí sólo las que se encontraron serlo. Pero las que queden "
                  "sobreviven igual al filtro del input."]
    else:
        cabeza = ["", "  ⚠ EL OUTPUT LLEVA SARIMA MULTIPLICATIVO Y EL INPUT NO "
                  f"(frecuencia {d['freq']}).", "",
                  "    Es el caso peor: el SARIMA hace estocásticas TODAS las "
                  "frecuencias estacionales a la vez, y el filtro del input no "
                  "lleva ninguna."]
    return cabeza + ["",
            "    El preblanqueo filtra el output por el ARMA del INPUT, y ese "
            "filtro no lleva nada estacional. Así que la estacionalidad del "
            "output sobrevive al filtro y la serie filtrada sigue siendo NO "
            "ESTACIONARIA en esa frecuencia.",
            "",
            "    Lee la CCF de arriba con esto delante. Una CCF así no sale "
            "vacía -- sale con estructura por todas partes, y la regla del "
            "bloque contiguo le lee un orden igualmente. Es el modo de fallo "
            "silencioso de este paso.",
            "",
            "    LO PREFERIBLE, si todavía estás construyendo los "
            "univariantes: especificar la estacionalidad como DETERMINISTA. "
            "No es un apaño para el caso multivariante -- es de donde parte la "
            "tradición Box-Jenkins-Treadway de todos modos, que especifica la "
            "estacionalidad provisionalmente como determinista y sólo después "
            "resuelve frecuencia por frecuencia lo que sea estocástico. Para "
            "un modelo multivariante esa parada provisional es además el "
            "destino preferible, y elegirla de entrada cuesta mucho menos que "
            "reajustar después.",
            "",
            "    Pero NO es preferible para todo, y conviene saber qué se deja: "
            "para PREVISIÓN la estacionalidad ESTOCÁSTICA a veces gana, porque "
            "deja que el patrón evolucione y unos armónicos fijos no. Si el "
            "mismo `.pre` va a servir para prever y para esto, el conflicto es "
            "real y lo decide el analista, no tú. El artificio §2.4 de abajo "
            "existe justamente para no tener que elegir: un modelo para "
            "IDENTIFICAR y otro para ESTIMAR.",
            "",
            "    SI LOS UNIVARIANTES YA ESTÁN CERRADOS, el artificio de Muñoz "
            "§2.4: construye en `art` un modelo ALTERNATIVO del output con la "
            "estacionalidad hecha determinista, y pásalo aquí --",
            "",
            f"        identify_link({name!r}, {input_index}, "
            'ident_pre="alternativo.pre")',
            "",
            "    Ese alternativo existe SÓLO para que la CCF sea legible. La "
            "estimación sigue con el modelo real: son dos modelos con dos "
            "trabajos, no una reespecificación.",
            "",
            "    LAS LÍNEAS DE ESTACIONALIDAD SON DOS: la DETERMINISTA "
            "(armónicos) y la ESTOCÁSTICA (SARIMA multiplicativo). HSM "
            "--Hybrid Seasonal Models; MEG, Modelos de Estacionalidad "
            "Generalizada, en la literatura española (Gallego 1995)-- no es "
            "una tercera: es la FORMA CANÓNICA de Abraham y Box (1978) que "
            "anida las dos, resolviendo frecuencia por frecuencia. Por eso "
            "atenúa este problema: sólo queda estocástico lo que se encontró "
            "serlo.",
            "",
            "    Esa ruta va marcada (experimental) como salvaguardia, y "
            "conviene saber de qué. Los modelos son de 1978, la idea de ir "
            "frecuencia por frecuencia está en HEGY, y el DCD y el Shin-Fuller "
            "están PUBLICADOS. Lo nuevo son los valores críticos por Monte "
            "Carlo --que difieren por un margen marginal de los interpolados "
            "publicados-- y sobre todo la IMPLEMENTACIÓN en art, que hoy tiene "
            "tres defectos abiertos. No es que el método sea dudoso."]


def _band_fragile(idt):
    """Retardos cuyo veredicto DEPENDE de qué banda se use.

    TASTE dibuja y publica la banda CONSTANTE, 2/sqrt(N), sin corregir por el
    retardo -- `PLOTS3.PAS` la escribe literal ("BANDAS 2.0/SQRT(N)") y la
    traza con la misma formula. El C de drtran hace lo mismo, asi que ese es
    nuestro defecto: es lo que hace el oraculo, y cambiarlo romperia la unica
    referencia externa que no comparte antepasado con la familia.

    Pero Haugh (1976) tiene razon en que a retardo k solo hay N-|k| productos,
    de modo que la banda honesta es 2/sqrt(N-|k|), MAS ANCHA. La constante
    sobredetecta en los retardos altos -- que son justo los estacionales.

    El propio TASTE es inconsistente aqui, y a proposito: para el chi-cuadrado
    SI divide por (nobs-i) (`PLOTS3.PAS:49`), y para la banda del grafico no.
    Es la construccion estandar de Ljung-Box junto a una banda constante por
    comodidad de trazado; vieja y deliberada, no nuestra.

    Asi que no se cambia el criterio: se seNala donde los dos discrepan, que es
    lo que el analista necesita para saber si un hallazgo es solido o cuelga de
    la convencion.

    Devuelve {k: (banda_constante, banda_haugh)} para los k significativos bajo
    la constante y NO bajo la de Haugh.
    """
    import numpy as _np
    try:
        thr = float(idt.threshold)
        n = (2.0 / thr) ** 2                    # thr = 2/sqrt(N)
        ccf = _np.asarray(idt.ccf, float)
        lags = list(_np.asarray(idt.lags))
    except Exception:                                      # noqa: BLE001
        return {}
    out = {}
    for k in (idt.significant_non_negative or []):
        if k not in lags:
            continue
        r = abs(float(ccf[lags.index(k)]))
        if n - abs(k) <= 1:
            continue
        haugh = 2.0 / _np.sqrt(n - abs(k))
        if r > thr and r <= haugh:
            out[int(k)] = (thr, float(haugh))
    return out


def _identification_choice(idt, name, input_index, specs):
    """Lo que se descarta, las alternativas, y la pregunta.

    `report_identification` dice lo que la heurística PROPONE. Esto dice lo que
    la heurística DESCARTÓ y por qué, y convierte la propuesta en una pregunta.
    Es la razón de ser del modo guiado: la máquina propone leyendo un bloque
    contiguo, y el ojo del analista ve cosas que un bloque contiguo no captura
    -- un pico estacional aislado, una cola que decae, un anómalo que aplasta
    todos los retardos a la vez.
    """
    b, r, sm = int(idt.b), int(idt.r), int(idt.s)
    freq = int(getattr(specs[0].model.series, "freq", 1) or 1)
    lines = []

    # (b) lo descartado
    usados = set(range(b, b + sm + 1))
    fuera = [k for k in (idt.significant_non_negative or []) if k not in usados]
    lines += ["", "  ── LO QUE LA PROPUESTA DEJA FUERA " + "─" * 26, ""]
    if not fuera:
        lines.append("    Nada: todos los pesos significativos en k >= 0 caben "
                     f"en el bloque contiguo b..b+s = {b}..{b + sm}.")
    else:
        lines.append("    Estos pesos SON significativos y la propuesta NO los "
                     "incluye, por no ser contiguos al bloque:")
        lines.append("")
        nu = list(idt.nu) if idt.nu is not None else []
        lg = list(idt.lags) if idt.lags is not None else []
        for k in fuera:
            val = ""
            if k in lg and len(nu) == len(lg):
                val = f"  nu = {nu[lg.index(k)]:+.4f}"
            marca = ""
            if freq > 1 and k % freq == 0:
                marca = f"   <-- MÚLTIPLO DE LA FRECUENCIA ({k // freq}x{freq})"
            lines.append(f"      k = {k:<4d}{val}{marca}")
        frag = _band_fragile(idt)
        for k in fuera:
            if k in frag:
                c, h = frag[k]
                lines += ["",
                          f"      ⚖ k = {k}: su significación DEPENDE DE LA "
                          f"BANDA. Supera la constante 2/√N = {c:.4f} (la que "
                          f"usa TASTE y el C, y la que usamos por defecto) pero "
                          f"NO la de Haugh 2/√(N−|k|) = {h:.4f}. A este retardo "
                          f"las dos difieren un {100 * (h / c - 1):.0f} %. "
                          "Con la banda del artículo original este peso no "
                          "existiría."]
        lines += ["",
                  "    Un pico aislado en un múltiplo de la frecuencia suele ser "
                  "estacionalidad que quedó en la entrada, o un anómalo. Pero "
                  "puede ser real: míralo en el gráfico antes de aceptar que se "
                  "descarte. Si la CCF entera se ve aplastada, sospecha de un "
                  "anómalo -- infla la varianza y hunde TODOS los retardos a la "
                  "vez -- y pasa por `calibrate` antes de elegir orden."]

    # Si un retardo FRAGIL cae DENTRO del bloque, no es un detalle: es (b, r, s)
    # lo que depende de la convencion, no un peso marginal que se descarta.
    frag_all = _band_fragile(idt)
    dentro = [k for k in frag_all if k in usados]
    if dentro:
        lines += ["", "  ⚖ ── LA PROPUESTA MISMA DEPENDE DE LA BANDA " + "─" * 15,
                  ""]
        for k in sorted(dentro):
            c, h = frag_all[k]
            lines.append(f"    k = {k} está DENTRO del bloque propuesto y sólo "
                         f"es significativo con la banda constante "
                         f"({c:.4f}) — con la de Haugh ({h:.4f}) no lo sería.")
        lines += ["",
                  "    Es decir: el propio (b, r, s) que te propongo cambia "
                  "según la convención de banda. Míralo en el gráfico antes de "
                  "fijarlo; `band=\"haugh-box\"` te da la otra lectura."]

    # (a) las alternativas, cada una con su comando exacto
    lines += ["", "  ── DECIDE TÚ " + "─" * 48, ""]
    alts = list(idt.alternatives or [])
    if not alts:
        lines.append("    La heurística no propone ninguna estructura: no hay "
                     "bloque significativo que leer. Mira el gráfico.")
        return lines

    for i, alt in enumerate(alts):
        ab, ar, asx, why = alt
        etiqueta = chr(ord("A") + i)
        lines.append(f"    [{etiqueta}]  b={ab}  r={ar}  s={asx}   — {why}")
        lines.append(f"         set_network({name!r}, "
                     f'\'[{{"out": 0, "inp": {input_index}, "b": {ab}, '
                     f'"r": {ar}, "s": {asx}}}]\')')
        lines.append("")
    if len(alts) == 1:
        # Precisión que importa: la regla del denominador exige un bloque de al
        # menos TRES retardos antes de mirar la cola (identify.py: nblock >= 3).
        # Con un bloque más corto la cola no se evalúa siquiera, y decir "no
        # decae geométricamente" daría a entender que se miró y se descartó.
        nblock = sm + 1
        if nblock < 3:
            lines += [f"    (Sólo hay una alternativa. El bloque significativo "
                      f"tiene {nblock} retardo{'s' if nblock != 1 else ''}, y la "
                      "regla del denominador pide al menos 3 antes de evaluar "
                      "la cola: NO es que la cola no decaiga, es que no hay "
                      "cola que evaluar. Si tú ves un decaimiento que la regla "
                      "no alcanza a leer, pide r=1 y compáralos.)", ""]
        else:
            lines += ["    (Sólo hay una alternativa: el bloque da para evaluar "
                      "la cola y NO decae de forma geométrica, así que un "
                      "denominador no la resumiría. Un r>0 cambia una cola por "
                      "un parámetro; sin decaimiento regular, sólo añade uno.)",
                      ""]
    lines += ["    ⚠ ESTO ES UNA PROPUESTA, NO UN VEREDICTO. Se lee de un bloque "
              "contiguo de barras significativas, que es una regla, no un "
              "juicio. Presenta las alternativas al analista con su motivo, "
              "enséñale el gráfico y ESPERA. Si ve otra cosa -- otro retardo "
              "inicial, una cola que la regla no vio, un pico que sí quiere "
              "incluir -- su (b, r, s) va directo a `set_network` y manda sobre "
              "el de aquí."]
    return lines


@mcp.tool()
def refine_link(name: str, input_index: int = 1, b: int = -1,
                smax: int = 6) -> str:
    """Estimate a GENEROUS pure MA and read the denominator off its weights.

    What Muñoz's cases actually do, and what `identify_link` does not: the CCF
    is read once to get a delay, and then a free-form numerator is ESTIMATED —

      "v(B) = .35 + .21B + .40B² + .16B³ + .64B⁴ + .29B⁵ + .34B⁶ … De hecho,
       esto equivale a una estimación de los primeros términos de la ccf."

    and the SHAPE of the estimates decides the parametrisation:

      "Se observa que el valor absoluto de los mismos decrece conforme aumenta
       el retardo, lo que parece indicar que la relación requiere un factor
       AR(1) con parámetro positivo."

    Strictly more informative than reading the CCF once, and for one concrete
    reason: these weights are estimated JOINTLY with the noise model, while the
    prewhitened CCF is not. It is also how a denominator gets proposed at all —
    r is the one order the CCF cannot show you, because an infinite geometric
    tail and a long finite one look alike in a sample.

    `b` defaults to the delay `identify_link` reads. The session's network and
    estimated model are left untouched.
    """
    from .school import decay_pattern

    specs = _require(name)
    cs0 = build_cast_spec(specs, links=[Link(0, input_index, 0, 0, 0)])
    idt = drtran.identify(cs0, cs0.links[0])
    if b < 0:
        b = int(idt.b)

    lk = Link(0, input_index, b, 0, int(smax))
    f, table, se = _fit_variant(name, [lk], embed=True)
    if f is None:
        return (f"```\n  La MA libre de orden {smax} no converge en b={b}. "
                f"Baja `smax`, o revisa el retardo.\n```")

    # nu, no los omegas crudos. Es lo que la escuela escribe cuando escribe
    # "v(B) = .35 + .21B + .40B² ...": la RESPUESTA, no los parámetros. Y es
    # inmune a la convención de signo -- con omega(B) = w0 - w1 B - ..., una
    # cola positiva sale con los omegas en negativo y la razón entre pesos
    # consecutivos hereda un cambio de signo espurio en el primer paso.
    ir = drtran.impulse_response(f, link_index=0)
    K = b + smax
    ws = [float(v) for v in np.asarray(ir.nu, float)[:K + 1]]
    es = [float(v) for v in np.asarray(ir.se, float)[:K + 1]]
    pat = decay_pattern(ws[b:], es[b:])

    nm = [sp.name for sp in specs]
    out = ["```", f"  NUMERADOR LIBRE de {nm[0]} <- {nm[input_index]}   "
           f"(b={b}, r=0, s={smax})", "",
           "  Esto NO es un modelo candidato: es una estimación conjunta de "
           "los primeros pesos de la respuesta nu(k), para leerles la forma.",
           "", "    retardo       nu(k)       e.t.        t",
           "    " + "-" * 44]
    for k in range(b, K + 1):
        e = es[k]
        t = ws[k] / e if e == e and e > 0 else float("nan")
        mark = "  *" if (e == e and e > 0 and abs(t) > 1.96) else ""
        out.append(f"    {k:>4}   {ws[k]:>+11.6f}  {e:>10.6f}  "
                   f"{t:>7.2f}{mark}")
    out.append("")

    sig = pat["significant"]
    if not sig:
        out += ["  Ningún peso es significativo. Con un retardo leído de la "
                "CCF y una MA libre que no encuentra nada, lo que hay entre "
                "estas dos series no sostiene una transferencia.",
                "  → vuelve a `identify_link` y mira la regla de parada."]
    else:
        last = b + sig[-1]
        out.append(f"  Pesos significativos hasta el retardo {last}.")
        if pat["suggests_denominator"]:
            sign = "NEGATIVO" if pat["alternating"] else "POSITIVO"
            out += ["",
                    f"  ▸ Los pesos DECRECEN en valor absoluto de forma "
                    f"gradual (razón ≈ {pat['ratio']:+.3f}). Eso es la firma "
                    f"de un DENOMINADOR: un factor AR(1) con parámetro "
                    f"{sign}.",
                    "",
                    "    Un denominador compra esa cola entera con UN "
                    "parámetro, donde el numerador libre gasta uno por "
                    "retardo. Y es el orden que la CCF no puede enseñarte: en "
                    "una muestra, una cola geométrica infinita y una finita "
                    "larga se parecen.",
                    "",
                    f"    Prueba:  set_network({name!r}, "
                    f'\'[{{"out": 0, "inp": {input_index}, "b": {b}, '
                    f'"r": 1, "s": {max(0, sig[0])}}}]\')']
        elif pat["pattern"] == "cut":
            s_prop = sig[-1]
            out += ["",
                    "  ▸ Un bloque corto de pesos seguidos y nada significativo después: "
                    "se cortan. Eso es un numerador finito, sin denominador.",
                    "",
                    f"    Prueba:  set_network({name!r}, "
                    f'\'[{{"out": 0, "inp": {input_index}, "b": {b}, '
                    f'"r": 0, "s": {s_prop}}}]\')']
        else:
            # BUG-82: una cola larga con ruido, huecos o un peso que vuelve:
            # la forma no decide, y no se dice «se cortan»
            s_prop = sig[-1]
            out += ["",
                    f"  ▸ La forma NO SE LEE: {len(sig)} pesos significativos "
                    f"repartidos hasta el retardo {last}, sin un decaimiento "
                    "limpio ni un corte corto. Puede ser una cola geométrica con "
                    "ruido (un denominador) o un numerador largo.",
                    "",
                    "    Compara r = 0 y r = 1 con `overfit`: estima uno, y "
                    "sobreajusta el denominador.",
                    f"    Por ejemplo:  set_network({name!r}, "
                    f'\'[{{"out": 0, "inp": {input_index}, "b": {b}, '
                    f'"r": 0, "s": {s_prop}}}]\')  y luego  '
                    f"overfit({name!r})"]
        out += ["",
                "  Los pesos no significativos se quitan; los casos de la "
                "escuela lo hacen sistemáticamente y a veces dejan huecos "
                "(sólo los retardos pares, por ejemplo). Eso hoy se impone "
                "con un fichero de restricciones en `estimate(cns_path=...)`."]
    out.append("```")
    return "\n".join(out)


def _handoff_to_sima(name, specs):
    """The hand-over to sima when the network has a cycle: the exact call.

    A cycle is where mtram ends, and sima (sima-tseries, on drvarma's ladder)
    takes the SAME .pre files as a general VARMA. The hand-over used to be
    prose ("route them to sima") while sima could not read a .pre; now it is a
    call the model can make.
    """
    paths = json.dumps([sp.path for sp in specs])
    return ("  → sima: los MISMOS modelos univariantes, como VARMA general:\n"
            f"      load_pre(name=\"{name}\", paths_json='{paths}')\n"
            "    Cada modelo queda en la diagonal; son la semilla del sistema y la\n"
            "    vara de medir que el VARMA tiene que mejorar fuera de muestra.")


@mcp.tool()
def identify_network(name: str, nlags: int = 0) -> str:
    """Propose the whole NETWORK from the residual CCFs of the DIAGONAL fit.

    Estimates the diagonal model (no transfers) and reads the cross-correlations
    of its residuals: who leads whom, at what lag, and which innovations move
    together contemporaneously.

    ⚠ IF THE PROPOSAL CONTAINS A CYCLE the system is SIMULTANEOUS: it has no
    topological order and cannot be cast as a triangular VARMA. That is where
    mtram ends. Tell the analyst and hand the SAME .pre files to `sima` (the
    output gives the exact load_pre call). Do not prune the cycle yourself to
    make it fit.
    """
    specs = _require(name)
    cs = build_cast_spec(specs)
    f0 = drtran.fit(cs, embed=True)
    net = drtran.identify_network(cs, x=f0.x, nlags=nlags or None)
    txt = drtran.report_network(net)

    cyc = net.cycle
    if cyc is not None:
        route = " -> ".join(net.names[i] for i in cyc)
        txt += ("\n\n  *** CICLO: " + route + "\n"
                "  La propuesta NO es un DAG: el sistema es SIMULTÁNEO y no se\n"
                "  puede expresar como VARMA triangular. Esto es el límite de\n"
                "  mtram. Dos salidas, y la decisión es del analista:\n"
                + _handoff_to_sima(name, specs) + "\n"
                "  → o PODAR uno de esos enlaces — la poda es su juicio.\n")
    return txt


@mcp.tool()
def set_network(name: str, links_json: str) -> str:
    """Fix the network to estimate: a JSON list of {out, inp, b, r, s}.

    `out` and `inp` are indices into the loaded `.pre` list (0 is the output).
    A cycle is refused here too — `read_dag`'s rule, in memory.
    """
    from drtran.network import check_acyclic

    specs = _require(name)
    spec = json.loads(links_json)
    links = [Link(out=int(d["out"]), inp=int(d["inp"]), b=int(d.get("b", 0)),
                  r=int(d.get("r", 0)), s=int(d.get("s", 0))) for d in spec]
    names = [s.name for s in specs]
    try:
        check_acyclic(links, len(specs), names)      # raises on a cycle
    except ValueError as e:
        return (f"{e}\n\nUn ciclo es donde termina mtram.\n"
                + _handoff_to_sima(name, specs))
    _LINKS[name] = links
    _FITS.pop(name, None)
    return "\n".join([f"Red de {name!r}: {len(links)} enlace(s)."] +
                     [f"  {names[l.out]} <- {names[l.inp]}   b={l.b} r={l.r} s={l.s}"
                      for l in links])


@mcp.tool()
def plot_ccf(name: str, input_index: int = 1, lags: int = 0,
             path: str = "") -> list:
    """PLOT the prewhitened CCF of one link — the identification instrument.

    Show this to the analyst and read it WITH them; the numbers alone do not
    carry the shape. Right of zero the input leads, and the first significant bar
    is `b`; left of zero the OUTPUT leads, which is feedback and which a
    single-input transfer model assumes away. Bars on both sides mean the
    specification does not hold.

    It is drvarma's canonical CCF drawing — GraphMaker's, the one Treadway
    approved and drtran's C GUI draws — so it looks the same as in `sima`.
    Writes a PNG and returns its path.
    """
    from .plots import plot_ccf as _pc
    from .plots import prewhitened_pair, save

    specs = _require(name)
    if not 1 <= input_index < len(specs):
        raise ValueError(f"input_index fuera de rango (1..{len(specs)-1})")
    cs = build_cast_spec(specs, links=[Link(0, input_index, 0, 0, 0)])
    a, b = prewhitened_pair(cs, cs.links[0])
    freq = int(getattr(specs[0].model.series, "freq", 1) or 1)
    fig = _pc(a, b, freq=freq, lags=(lags or None),
              names=(specs[input_index].name, specs[0].name))
    return _fig_result(
        fig, _png(name, f"ccf{input_index}", path),
        f"CCF preblanqueada — {specs[0].name} ← {specs[input_index].name}\n"
        "⚠ La P del PIE DE LA FIGURA no es la Q del informe. La figura lleva el "
        "portmanteau de HOSKING bivariante sobre la serie apilada, que agrega las "
        "cuatro entradas de la matriz de correlaciones cruzadas --las dos "
        "autocorrelaciones incluidas-- en todos los retardos; GraphMaker lo "
        "llamaba P para no confundirlo con la Q de Ljung-Box, y entre paréntesis "
        "van sus grados de libertad. El informe da `chi_test` sobre UN lado de UNA "
        "correlación cruzada. Dos estadísticos distintos: en el caso canónico "
        "102.8 frente a 24.5, y esa razón es la esperable, no una discrepancia.",
        vectors=True)


@mcp.tool()
def plot_impulse_response(name: str, link_index: int = 0, path: str = "") -> list:
    """PLOT nu(k) and its cumulative sum, each with a 95 % band.

    Left panel: the response to a ONE-OFF unit shock. Right: to a PERMANENT
    change, converging to the gain, which is drawn as a line because that
    convergence is the thing to look at. Writes a PNG and returns its path.
    """
    from .estimate import standard_errors
    from .irf import impulse_response as _irf
    from .plots import plot_irf, save

    f = _require_fit(name)
    se = standard_errors(f)
    ir = _irf(f, link_index=link_index, cov=(None if se.ifault else se.cov))
    ir, nota = _irf_en_unidades(f, link_index, ir)        # BUG-78
    return _fig_result(plot_irf(ir), _png(name, f"irf{link_index}", path),
                       "Respuesta al impulso nu(k), acumulada y ganancia. " + nota)


@mcp.tool()
def plot_forecast(name: str, horizon: int = 12, series_index: int = 0,
                  path: str = "") -> list:
    """PLOT fuf's forecast graph for one series — the figure fuf, art and sima
    draw (pyfug): the recent history and the forecasts of the annual change
    (a rate in % under a log model), with the error panel below. Writes a PNG
    and returns its path.
    """
    from .plots import plot_forecast as _pf

    f = _require_fit(name)
    cs = f.cast_spec
    fig = _pf(f, cs, series=series_index, horizon=horizon)
    return _fig_result(fig, _png(name, f"fcst{series_index}", path),
                       f"Previsión de {cs.names[series_index]} — el gráfico de fuf")


@mcp.tool()
def plot_residuals(name: str, series_index: int = 0, lags: int = 0,
                   path: str = "") -> list:
    """PLOT the residual series with its ACF and PACF — pyfug's fug -c figure.

    The same drawing `art` shows after a univariate fit, so the analyst reads one
    instrument, not two. These are the STRUCTURAL residuals: with a
    contemporaneous transfer the reduced-form ones are correlated by
    construction. Writes a PNG and returns its path.
    """
    from .netid import residuals as _res
    from .plots import plot_residuals as _pr
    from .plots import save

    f = _require_fit(name)
    cs = f.cast_spec
    a, ifa = _res(f.x, cs, embed=f.embed, structural=True)
    if ifa:
        raise ValueError(f"no se pueden obtener los residuos: ifault={ifa}")
    _ser = cs.series[series_index].spec.model.series
    freq = int(getattr(_ser, "freq", 1) or 1)
    # los parámetros de ESTA serie, no los del vector conjunto: la Q del panel
    # es un enunciado sobre el modelo de esta serie, y corregir por los 17
    # parámetros de un ajuste conjunto donde su modelo tiene 3 convierte
    # p = 0.34 en p = 0.0017 -- ver school.npar_for_series
    from .school import npar_for_series
    npar = npar_for_series(f, series_index)
    fig = _pr(a[:, series_index], npar=npar, freq=freq, lags=(lags or None),
              title=f"residuals — {cs.names[series_index]}",
              start=tuple(getattr(_ser, "start", (1, 1))),
              nobs=int(getattr(_ser, "nobs", 0) or len(_ser.data)),
              refactor=float(getattr(cs.series[series_index].spec.model,
                                     "refactor", 1.0) or 1.0))
    # BUG-85: el pie de la figura (pyfug) da la Q sin p; se da aquí, con los
    # mismos retardos y la misma corrección
    pie = ""
    try:
        from pyfug.graphics.fugplot import default_lags
        from fue.diagnostics import ljung_box
        kk = int(lags) if lags else default_lags(len(a[:, series_index]), freq)
        lb = ljung_box(a[:, series_index], lags=kk, df_correction=int(npar))
        pie = (f"\nLa Q del pie: Q({kk - int(npar)}) = {float(lb['statistic'][0]):.1f}, "
               f"p = {float(lb['pvalue'][0]):.4f} ({kk} retardos menos {int(npar)} "
               "parámetros). Para s, 2s y 3s + 3, cada una con su p: `diagnose`.")
    except Exception:                                      # noqa: BLE001
        pass
    return _fig_result(fig, _png(name, f"res{series_index}", path),
                       f"Residuos de {cs.names[series_index]} — serie + ACF/PACF" + pie)


# ── 3. estimation ──────────────────────────────────────────────────────────
def _estimation_situation(f, cs, name):
    """Lo que la escuela lee de la tabla y drtran no leía.

    Brajín §2.3.1 detecta sobreparametrización por errores estándar altos y por
    CORRELACIONES ALTAS entre parámetros; Muñoz 6.4.3 usa exactamente eso para
    declarar FALLIDO un experimento de sobreajuste. Y 6.4.5 lee un denominador
    de .99(.01) como implausible por su consecuencia: la ganancia y el retardo
    medio salen "excesivamente altos" y no significativos.
    """
    from .school import (dead_time_suspect, denominator_near_unit,
                         worst_correlations)
    from .estimate import standard_errors

    t = _TABLES.get(name)
    if t is None:
        return []
    try:
        se = standard_errors(f)
    except Exception:                                      # noqa: BLE001
        return []

    out = []
    for li, lk in enumerate(cs.links or []):
        near = denominator_near_unit(f, t, se, link_index=li)
        for nmd, v, e in near:
            out += ["", f"    ⚠ {nmd} = {v:+.4f} está muy cerca de 1. Un "
                    "denominador así manda nu(1) a infinito, así que LA "
                    "GANANCIA Y EL RETARDO MEDIO DE ABAJO NO SON FIABLES: "
                    "salen grandes y con errores típicos que los dejan sin "
                    "significación. Suele indicar que la cola se está "
                    "modelando con un factor que el dato no sostiene."]
        sus, w0, w0e, tt = dead_time_suspect(
            f, t, se, link_index=li, scale=_cruce(f.cast_spec, lk.out, lk.inp)[0])
        if sus:
            out += ["", f"    ⚠ omega{li + 1}[0] = {w0:+.4f} no se distingue "
                    f"de −1 (t = {tt:.2f}). En la parametrización en que la "
                    "restricción de largo plazo se impone RESTANDO el input al "
                    "output, ese −1 es el denominador asomando por la resta, y "
                    "señala que el TIEMPO MUERTO es al menos un periodo mayor "
                    "que el especificado (Muñoz 6.4.4, 6.4.5)."]

    pairs, nflag = worst_correlations(f, se, t, top=3, flag=0.9)
    if nflag:
        out += ["", f"    ⚠ {nflag} par(es) de parámetros con |correlación| "
                "≥ .9 — la situación de estimación está MAL DEFINIDA:"]
        out += [f"        {a} ~ {b}: {r:+.3f}" for a, b, r in pairs
                if abs(r) >= 0.9]
        out += ["      No es un veredicto: puede ser sobreparametrización a "
                "quitar, o una sobreparametrización NECESARIA. Muñoz 6.4.4 "
                "conserva un par a −.93 porque al quitar uno se mueven muchos "
                "otros parámetros y al quitar el otro la media de los residuos "
                "deja de ser cero. Se decide probando qué se rompe al quitar "
                "cada uno."]
    return out


def _what_the_transfer_bought(name, f, cs):
    """¿Mereció la pena la transferencia? Y ¿cuánto mueve, en qué unidades?

    Tres cosas que la tabla de parámetros no contesta y el analista sí pregunta.

    **La razón de verosimilitudes contra el escalón diagonal.** El escalón ya
    está calculado -- es la puerta de `load_pre` -- asi que comparar no cuesta
    nada, y es la unica forma de saber si los parametros de la transferencia se
    han ganado su sitio. Sin esto, "el ajuste converge" y "el ajuste vale para
    algo" se confunden.

    **La GANANCIA con su error tipico.** Es el numero sobre el que se actua: el
    efecto acumulado de un cambio permanente de la entrada. No aparece en la
    tabla porque no es un parametro, sino omega(1) = w0 - w1 - ..., y esa resta
    es la que una convencion de signo invierte -- ya paso una vez, con la
    verosimilitud impecable.

    **La ECUACIÓN.** Las instrucciones de mtram llevaban ordenando "PRESENTA
    SIEMPRE LA ECUACIÓN QUE DEVUELVE EL TOOL" desde el principio, y ningun tool
    devolvia una: ni este, ni el C. Era una instruccion que apuntaba a algo
    inexistente.
    """
    import numpy as np
    from scipy import stats as _st

    lines = ["", "  ── QUÉ HA COMPRADO LA TRANSFERENCIA " + "─" * 22, ""]

    lines += _estimation_situation(f, cs, name)

    # la ecuacion, enlace a enlace
    nm = [sp.name for sp in _require(name)]
    for li, lk in enumerate(cs.links or []):
        try:
            ir = drtran.impulse_response(f, link_index=li)
        except Exception:                                  # noqa: BLE001
            continue
        num = f"omega(B)" if lk.s else "omega_0"
        den = f"/delta(B)" if lk.r else ""
        pot = f"·B^{lk.b}" if lk.b else ""
        lines.append(f"    {nm[lk.out]}_t  =  [{num}{den}]{pot} · "
                     f"{nm[lk.inp]}_t  +  N_t"
                     f"     (b={lk.b}, r={lk.r}, s={lk.s})")
        g, gse = float(ir.gain), getattr(ir, "se_gain", None)
        # BUG-80: con denominador la ganancia es omega(1)/delta(1)
        rot = "omega(1)/delta(1)" if lk.r else "omega(1)"
        if gse is not None and np.isfinite(gse) and gse > 0:
            t = g / gse
            lines.append(f"      GANANCIA = {rot} = {g:+.6f}   "
                         f"(e.t. {gse:.6f},  t = {t:.2f})")
        else:
            lines.append(f"      GANANCIA = {rot} = {g:+.6f}")
        lines.append("      El efecto ACUMULADO sobre "
                     f"{nm[lk.out]} de un cambio PERMANENTE de una unidad en "
                     f"{nm[lk.inp]}, en la escala transformada.")
        # BUG-70: la escala transformada es la del MOTOR, refactor·BoxCox. Si
        # las dos series no comparten factor y lambda=0, o van en lambdas
        # distintos, la cifra de arriba lleva el cociente: se da también en
        # las unidades de cada serie.
        _k, _que = _cruce(f.cast_spec, lk.out, lk.inp)
        if abs(_k - 1.0) > 1e-12:
            lines.append(f"      EN LAS UNIDADES DE CADA SERIE: {g * _k:+.6f}"
                         + (f"  (e.t. {gse * abs(_k):.6f})"
                            if gse is not None and np.isfinite(gse) and gse > 0 else "")
                         + f" — {_que}. La cifra de arriba va en las del motor "
                         "(los ficheros no comparten factor de reescala o lambda).")

        # La ganancia dice CUÁNTO y el retardo medio dice CUÁNDO. La escuela
        # reporta los dos en todos sus casos ("la ganancia es 3.1 y el retardo
        # medio, aproximadamente un año"), y sin el segundo el modelo está a
        # medio leer.
        ml, mlse = getattr(ir, "mean_lag", float("nan")), \
            getattr(ir, "se_mean_lag", float("nan"))
        if getattr(ir, "monotone", False) and np.isfinite(ml):
            per = "periodos" if abs(ml) != 1 else "periodo"
            extra = (f" (e.t. {mlse:.4f})" if np.isfinite(mlse) else "")
            lines.append(f"      RETARDO MEDIO = {ml:.4f} {per}{extra}   "
                         "— cuándo llega, en media, ese efecto.")
        elif np.isfinite(float(ir.gain)):
            lines.append("      RETARDO MEDIO: no definido — la respuesta CAMBIA "
                         "DE SIGNO, y promediar retardos de efectos que se "
                         "cancelan no mide nada. Lee la irf.")
        # La FORMA, dicha en voz alta. La escuela la lee en todos sus casos
        # ("todos los valores de la irf son positivos, por eso la srf es
        # monótona creciente") y es la frase que traduce el modelo a una
        # afirmación sobre el mundo: si el efecto se acumula sin volverse
        # nunca en contra, o si hay sobre-reacción y corrección.
        if getattr(ir, "monotone", False):
            sgn = "positivos" if float(ir.gain) >= 0 else "negativos"
            lines.append(f"      FORMA: todos los valores de la irf son {sgn}, "
                         "así que la respuesta acumulada es MONÓTONA — el "
                         "efecto se va acumulando y no se vuelve nunca en "
                         "contra.")
        else:
            lines.append("      FORMA: la irf CAMBIA DE SIGNO. La respuesta "
                         "acumulada no es monótona: hay sobre-reacción y "
                         "corrección posterior, y el efecto a un horizonte "
                         "corto puede tener signo contrario al de la ganancia.")
        lines.append("")

    # razon de verosimilitudes contra el escalon diagonal
    diag, _fd_v = _diag_vigente(name)
    if diag is None:
        if name in _DIAG:          # hay certificado, pero de otros ficheros (BUG-53)
            lines += ["    (El certificado diagonal guardado es de OTROS ficheros: los "
                      "`.pre` del caso han cambiado desde que se certificó. No se usa "
                      "como base. Vuelve a cargar el caso con check=True.)"]
        else:
            lines += ["    (No hay verosimilitud diagonal guardada: se calculó con "
                      "`load_pre(check=False)`. Vuelve a cargar con check=True para "
                      "poder contrastar si la transferencia se gana su sitio.)"]
        return lines

    # los parámetros LIBRES de las transferencias: un peso fijado por el
    # `.cns` no es un grado de libertad (BUG-73)
    from .diagnose import transfer_free_params
    npar_tr = transfer_free_params(cs.links, getattr(f, "slots", None))
    lr = 2.0 * (float(f.loglik) - float(diag))
    pval = float(_st.chi2.sf(lr, npar_tr)) if npar_tr > 0 and lr > 0 else 1.0
    lines += [f"    Diagonal (sin transferencia): {diag:.6f}",
              f"    Con transferencia          : {float(f.loglik):.6f}",
              f"    LR = 2·Δ = {lr:.2f}  con {npar_tr} parámetro"
              f"{'s' if npar_tr != 1 else ''} más   ->   p = {pval:.4g}", ""]
    # La reducción de varianza residual: es como la escuela cierra CADA caso
    # ("una reducción del 44 % en relación a su modelo univariante"), y dice lo
    # mismo que el LR en las unidades en que el analista piensa.
    try:
        from .school import r2_brajin, variance_reduction
        red = variance_reduction(f, _diag_vigente(name)[1], series_index=0)
        if red == red:
            lines += [f"    Varianza residual de {nm[0]}: **{100 * red:.1f} % "
                      "menos** que con su modelo univariante.", ""]
        # Y las DOS cifras con que Brajín cierra cada caso, en su forma: la
        # desviación típica residual y el R² (A.28), los dos "pasando de" el
        # univariante al de transferencia. El R² va sobre la serie ESTACIONARIA
        # -- sobre el nivel de una I(1) saldría cerca de 1 y no diría nada --
        # y su denominador no lleva parámetros, que es lo que hace comparables
        # los dos ajustes: describen el MISMO w_t y sólo se mueve el residuo.
        fd = _diag_vigente(name)[1]
        if fd is not None:
            r2u, sau = r2_brajin(fd, 0)
            r2t, sat = r2_brajin(f, 0)
            if r2u == r2u and r2t == r2t:
                lines += [
                    f"    Desviación típica residual: pasa de **{sau:.4f}** en "
                    f"el modelo univariante a **{sat:.4f}** con la "
                    "transferencia.",
                    f"    R² (Brajín A.28, sobre la serie estacionaria): pasa "
                    f"de **{r2u:.4f}** a **{r2t:.4f}**. Es la proporción de "
                    "la varianza de la serie estacionaria w_t (la diferenciada) "
                    "que explica el modelo, 1 − Σ(a_t − ā)²/Σ(w_t − w̄)²; "
                    "sobre el nivel no diría nada.", ""]
                if r2t - r2u > 0.05:
                    lines += ["    Esa subida sugiere que una parte importante "
                              f"de la variabilidad de {nm[0]} se explica con "
                              f"los efectos de {nm[1] if len(nm) > 1 else 'la entrada'}.",
                              ""]
    except Exception:                                      # noqa: BLE001
        pass

    lines += _integration_order(name, f)

    if pval < 0.01:
        lines.append("    ✅ La transferencia se gana su sitio con holgura.")
    elif pval < 0.05:
        lines.append("    La transferencia se gana su sitio, sin holgura.")
    else:
        lines += ["    🛑 La transferencia NO mejora significativamente sobre "
                  "el modelo diagonal. Sus parámetros pueden salir "
                  "individualmente significativos y aun así no aportar: eso es "
                  "lo que este contraste mide y la tabla de arriba no.",
                  "",
                  "    Antes de darla por buena, revisa la identificación."]
    return lines


def _omega_poly(f, table, se, li, lk):
    """El polinomio omega(B) TAL COMO MULTIPLICA, no como se almacena.

    La convencion Box-Jenkins es omega(B) = w0 - w1 B - w2 B^2 - ..., asi que
    el coeficiente que se ESCRIBE en el retardo k >= 1 es -w_k, no w_k. En el
    caso de pass-through omega1[1] vale -0.996496 y lo que se imprime es
    +0.9965 B; sumarlos sin invertir daria una ganancia de 0.526 en lugar de
    2.519. Esa inversion ya se colo una vez en este puerto con la
    verosimilitud impecable, que es por lo que aqui se comprueba: la suma de
    los coeficientes impresos DEBE ser omega(1), la ganancia.

    Devuelve [(coeficiente, error tipico, k), ...] y la suma, para verificarla.
    """
    from .school import _slot

    terms, total = [], 0.0
    for k in range(lk.s + 1):
        v, e = _slot(f, table, se, f"omega{li + 1}[{k}]")
        if v is None:
            continue
        c = float(v) if k == 0 else -float(v)
        terms.append((c, (e if e is not None else float("nan")), k))
        total += c
    return terms, total


def _den_poly(f, table, se, li, lk):
    """delta(B) = 1 - d1 B - ... ; misma inversion de signo, y el 1 implicito."""
    from .school import _slot

    terms = [(1.0, float("nan"), 0)]
    for k in range(1, lk.r + 1):
        v, e = _slot(f, table, se, f"delta{li + 1}[{k}]")
        if v is not None:
            terms.append((-float(v), (e if e is not None else float("nan")), k))
    return terms


def _poly_lines(terms, sangria="    "):
    """Una linea de coeficientes y otra de errores tipicos DEBAJO, alineados.

    Es el `\\est{}{}` de la escuela y el formato que usa art para D_t. Que el
    error tipico vaya debajo y no en una columna aparte no es estetica: es lo
    que deja leer un parametro y su precision de un vistazo, sin cruzar una
    tabla.

    La alineacion se hace por COLUMNA, anotando donde empieza cada termino en
    la linea de valores y colocando su error tipico debajo. Calcularla sumando
    anchos, que fue el primer intento, descuadra en cuanto un coeficiente
    cambia de numero de digitos.
    """
    import math

    linea, cols, errs = sangria, [], []
    for c, e, k in terms:
        pot = "" if k == 0 else ("\u00b7B" if k == 1 else f"\u00b7B{_sup(k)}")
        # El signo, FUERA del f-string: una barra invertida dentro de la
        # expresión de un f-string sólo es válida desde Python 3.12 (PEP 701),
        # y drtran declara >=3.10. Con 3.10/3.11 este módulo no se importaba y
        # mtram no arrancaba (BUG-51).
        signo = "+ " if c >= 0 else "\u2212 "
        txt = f"{signo}{abs(c):.4f}{pot}"
        if cols:
            linea += "   "
        cols.append(len(linea))
        linea += txt
        errs.append(e)

    linea_se = ""
    for e, col in zip(errs, cols):
        if e != e or not math.isfinite(e):
            continue
        destino = max(col + 1, len(linea_se) + 1)
        linea_se += " " * (destino - len(linea_se)) + f"({e:.4f})"
    return [linea] + ([linea_se] if linea_se.strip() else [])


def _sup(n):
    return "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(d)] for d in str(n))


def _equations(name, f, cs, table, se):
    """El modelo estimado en la forma de DOS ECUACIONES de art.

    El analista llega a mtram desde art, y art presenta asi todos sus modelos:

        (1)  y_t = D_t + N_t                 el nivel
        (2)  grad^d [phi(B)][N_t - mu] = [theta(B)] a_t     el ruido

    con el error tipico DEBAJO de cada coeficiente. Cambiar de formato al
    subir un peldano de la escalera obliga a releer un instrumento que ya se
    sabia leer, y ademas escondia algo: mtram nunca escribia la ecuacion (2),
    de modo que el modelo del RUIDO -- que se estima aqui y se mueve aqui --
    no aparecia por ninguna parte.

    La forma canonica ya tenia el hueco. Un modelo de transferencia es (1) con
    un termino mas, y no es una analogia: los DETERMINISTAS de fue ya son
    omega(B)/delta(B) sobre un input determinista, asi que art lleva anos
    dibujando funciones de transferencia. La de aqui es el mismo objeto con un
    input estocastico.

    El renderizado lo hace `art.describe.model_equation` sobre el modelo de
    cada serie con las estimaciones CONJUNTAS dentro (`drtran.fitted_model`).
    No una segunda copia del dibujante: la misma, que es la unica manera de
    que los dos peldanos no se separen con el tiempo.
    """
    nm = [sp.name for sp in _require(name)]
    L = []
    try:
        from art.describe import model_equation
    except Exception:                                      # noqa: BLE001
        return ["  (la ecuación necesita art-tseries; sin él queda la tabla)"]

    for i, sp in enumerate(_require(name)):
        try:
            mdl = drtran.fitted_model(f, series=i, std_errors=se)
            txt = model_equation(sp.ts, mdl)
        except Exception as exc:                           # noqa: BLE001
            L += [f"  (no se pudo dibujar la ecuación de {nm[i]}: "
                  f"{str(exc)[:100]})"]
            continue

        entradas = [lk for li, lk in enumerate(cs.links or []) if lk.out == i]
        if entradas:
            txt = _splice_transfer(txt, name, f, cs, table, se, i, nm)
        L += txt.split("\n")
        L.append("")

    # El pie con los estadisticos CONJUNTOS, una sola vez. art lo pone por
    # modelo, pero aqui la verosimilitud, el AIC y el BIC son de UN ajuste que
    # cubre todas las series: repetirlos bajo cada bloque invitaria a leerlos
    # como el ajuste de esa serie, que es justo lo que no son. Por eso
    # `fitted_model` deliberadamente no los lleva dentro.
    try:
        k = int(getattr(table, "n_free", 0) or 0)
        n = int(f.cast_spec.series[0].spec.ts.nobs)
        ll = float(f.loglik)
        L += ["  " + "\u2500" * 62,
              f"  AJUSTE CONJUNTO:  \u2113 = {ll:.2f}   |   par\u00e1metros = {k}"
              f"   |   AIC = {2 * k - 2 * ll:.2f}   |   BIC = "
              f"{k * math.log(n) - 2 * ll:.2f}",
              "  (de las %d ecuaciones a la vez, no de ninguna por separado)"
              % len(_require(name)),
              "  " + "\u2500" * 62, ""]
    except Exception:                                      # noqa: BLE001
        pass
    return L


def _splice_transfer(txt, name, f, cs, table, se, out_i, nm):
    """Mete el termino de transferencia en la ecuacion (1) que dibujo art.

    art escribe `(1) y_t = D_t + N_t`. Un modelo de transferencia es eso con
    la entrada en medio, que es exactamente donde la escuela la escribe.
    """
    lineas = txt.split("\n")
    trozos, bloques = [], []
    for li, lk in enumerate(cs.links or []):
        if lk.out != out_i:
            continue
        num = "ω(B)" if lk.s else "ω₀"
        den = f"/δ(B)" if lk.r else ""
        pot = "" if lk.b == 0 else (f"·B{_sup(lk.b)}" if lk.b > 1 else "·B")
        trozos.append(f"[{num}{den}]{pot}·{nm[lk.inp]}ₜ")

        terms, total = _omega_poly(f, table, se, li, lk)
        bloques.append("")
        # BUG-88: los coeficientes van TAL COMO MULTIPLICAN; la tabla del
        # motor da los omega[k] almacenados (convenio de Box y Jenkins).
        bloques.append(f"  {num}·{nm[lk.inp]}ₜ (coeficientes tal como multiplican):")
        bloques += _poly_lines(terms)
        try:
            g = float(drtran.impulse_response(f, link_index=li).gain)
            # BUG-80: con denominador la ganancia es omega(1)/delta(1), con
            # delta(1) = 1 - d1 - ... (la suma de los términos de _den_poly,
            # que ya llevan el signo con que multiplican). Comparar con omega(1)
            # a secas avisaba de un error de signo que no existía.
            d1 = sum(c for c, _e, _k in _den_poly(f, table, se, li, lk)) if lk.r else 1.0
            esperada = total / d1 if d1 else float("nan")
            if not abs(esperada - g) <= 1e-6 * max(1.0, abs(g)):
                que = "omega(1)/delta(1)" if lk.r else "la suma de los coeficientes"
                bloques.append(f"    ⚠ {que} ({esperada:.6f}) no es la ganancia "
                               f"({g:.6f}): revisa el signo")
        except Exception:                                  # noqa: BLE001
            pass
        if lk.r:
            bloques.append(f"  δ(B):")
            bloques += _poly_lines(_den_poly(f, table, se, li, lk))

    if not trozos:
        return txt
    inserto = " + ".join(trozos)
    for k, l in enumerate(lineas):
        if l.startswith("  (1)") and l.rstrip().endswith("Nₜ"):
            lineas[k] = l.replace("+ Nₜ", f"+ {inserto} + Nₜ") \
                if "+ Nₜ" in l else l.replace("= Nₜ", f"= {inserto} + Nₜ")
            break
    # el bloque de coeficientes, justo antes de la ecuacion (2)
    for k, l in enumerate(lineas):
        if l.startswith("  (2)"):
            return "\n".join(lineas[:k] + bloques + [""] + lineas[k:])
    return "\n".join(lineas + bloques)


def _flt_influence(name, f, table, se, umbral=1.0):
    """¿Es la transferencia INFLUYENTE sobre el ruido y los deterministas?

    La pregunta que cierra el circulo con el escalon diagonal. Ese ajuste ya
    esta hecho -- es la puerta de `load_pre` -- y lleva EXACTAMENTE el mismo
    modelo sin la transferencia, asi que comparar parametro a parametro no
    cuesta nada y el movimiento es atribuible: nada mas cambia entre los dos.

    Es lo que la escuela reporta al cerrar un caso. Munoz 6.4.1 y 6.4.4 anotan
    que la reduccion de varianza se logra "empleando un parametro MENOS de
    intervencion": la transferencia explica un anomalo que el modelo
    univariante tenia que absorber con un determinista. Ver ese traspaso exige
    mirar los dos ajustes a la vez, y hasta ahora solo se miraba uno.

    El movimiento se mide en ERRORES TIPICOS del ajuste conjunto, no en
    unidades del parametro: un armonico y un theta no son comparables en
    bruto, y lo que importa es si el cambio es grande FRENTE A LA PRECISION
    con que se conoce el parametro.
    """
    import numpy as np

    from drtran.slots import build_slots

    fd = _diag_vigente(name)[1]
    if fd is None or se is None or getattr(se, "ifault", 1):
        return []
    try:
        td = build_slots(fd.cast_spec)
        xj, xd = np.asarray(f.x, float), np.asarray(fd.x, float)
        sej = {}
        for k in range(table.n_free):
            sej[table.names[table.slot_of_free[k]]] = \
                float(np.asarray(se.se, float)[k])
    except Exception:                                      # noqa: BLE001
        return []

    filas = []
    for n in table.names:
        if n not in td.names or n not in sej:
            continue
        e = sej[n]
        if not np.isfinite(e) or e <= 0:
            continue
        a = float(xd[td.names.index(n)])
        b = float(xj[table.names.index(n)])
        t = (b - a) / e
        if abs(t) >= umbral:
            filas.append((n, a, b, t))
    filas.sort(key=lambda r: -abs(r[3]))

    L = ["", "  ── ¿ES INFLUYENTE LA TRANSFERENCIA? " + "─" * 22, ""]
    if not filas:
        L += ["    No sobre el resto del modelo: ningún parámetro del ruido ni "
              "de los deterministas se mueve un error típico al meterla.",
              "",
              "    Eso NO le quita valor a la transferencia -- lo que compra "
              "está arriba, en la ganancia y en el contraste de razón de "
              "verosimilitudes. Dice otra cosa: que la parte univariante ya "
              "estaba bien puesta y la transferencia se añade sin removerla."]
        return L

    nm = [sp.name for sp in _require(name)]
    L += ["    Sí. Comparado con el escalón DIAGONAL, que lleva el mismo "
          "modelo sin transferencia:", "",
          "    | parámetro | diagonal | conjunto | cambio / e.t. |",
          "    |---|---|---|---|"]
    for n, a, b, t in filas[:12]:
        L.append(f"    | `{n}` | {a:+.4f} | {b:+.4f} | **{t:+.2f}** |")
    L += ["",
          "    El cambio va en ERRORES TÍPICOS del ajuste conjunto: un "
          "armónico y un theta no se comparan en bruto, y lo que importa es "
          "si el movimiento es grande frente a la precisión del parámetro.",
          ""]

    ruido = [r for r in filas if r[0].startswith(("phi_", "theta_", "mu["))]
    det   = [r for r in filas if r[0].startswith(("omega_d", "delta_d"))]
    if ruido:
        L += ["    ▸ Toca el modelo del RUIDO (%s). El ruido que estimas aquí "
              "NO es el que traía el `.pre`: parte de lo que el univariante "
              "atribuía a estructura propia era influencia de la entrada."
              % ", ".join(f"`{r[0]}`" for r in ruido[:4])]
    if det:
        propios = [r for r in det if r[0].startswith("omega_d1")]
        ajenos  = [r for r in det if not r[0].startswith("omega_d1")]
        if propios:
            L += ["    ▸ Toca los DETERMINISTAS de %s. Es el traspaso que la "
                  "escuela anota al cerrar un caso: la transferencia explica "
                  "algo que el univariante tenía que absorber con un "
                  "determinista." % nm[0]]
        if ajenos:
            L += ["    ▸ Y toca los deterministas de alguna ENTRADA. Ojo con "
                  "esto: el modelo univariante del input debería permanecer "
                  "inalterado de principio a fin (Muñoz §2.6), y aquí se "
                  "reestima junto a todo lo demás. Si se mueve mucho, mira si "
                  "la exogeneidad se sostiene."]
    return L


def _by_series(body, cs, names, link_index_of=None):
    """Reagrupa la tabla del motor por SERIE, sin recalcular ni un número.

    El motor devuelve las 21 filas en una sola lista plana, y en ella conviven
    tres cosas que el analista no lee igual: la ECUACIÓN de la salida (la
    transferencia, sus deterministas y su ruido), los modelos univariantes de
    las ENTRADAS, y la estructura de covarianzas. Mezcladas, el único indicio
    de a quién pertenece cada fila es el sufijo `_1` / `_2` del nombre, que
    nadie lee. Un `omega_d2[3,0]` en medio de la lista parece parte de la
    ecuación del output y no lo es.

    Presentamos entonces COMPLETO el modelo del output, y los de las entradas
    MENCIONADOS -- que es distinto de omitidos, y la diferencia importa: en el
    ajuste conjunto las entradas SE ESTIMAN aquí, no vienen congeladas del
    `.pre`. Callarlas daría a entender lo contrario.

    **Las filas se copian TAL CUAL de la salida del motor.** No se recalcula el
    valor, ni el error típico, ni el estadístico t: se reordenan líneas de
    texto. Un segundo sitio donde se calculara un error típico es un segundo
    sitio donde puede desviarse, y ya hemos pagado esa factura una vez con la
    corrección de grados de libertad del panel de residuos.
    """
    import re

    lines = body.split("\n")
    # cabecera hasta la regla, filas hasta la línea en blanco, y el resto
    try:
        i0 = next(i for i, l in enumerate(lines) if set(l.strip()) == {"-"})
    except StopIteration:
        return None
    i1 = next((i for i in range(i0 + 1, len(lines)) if not lines[i].strip()),
              len(lines))
    head, rows, tail = lines[:i0 + 1], lines[i0 + 1:i1], lines[i1:]

    def owner(row):
        """A qué serie (1-based) pertenece la fila, o 0 si es de covarianzas."""
        nm = row.strip().split(" ")[0]
        if re.match(r"^(omega|delta)\d+\[", nm):        # enlace -> del output
            return 1
        m = re.match(r"^(?:omega_d|delta_d|phi_|theta_)(\d+)\[", nm)
        if m:
            return int(m.group(1))
        m = re.match(r"^mu\[(\d+)\]", nm)
        if m:
            return int(m.group(1))
        return 0

    def kind(row):
        nm = row.strip().split(" ")[0]
        if re.match(r"^(omega|delta)\d+\[", nm):
            return "enlace"
        if re.match(r"^(omega_d|delta_d)", nm):
            return "det"
        return "ruido"

    out_rows = [r for r in rows if owner(r) == 1]
    cov_rows = [r for r in rows if owner(r) == 0]
    inp_rows = {}
    for r in rows:
        o = owner(r)
        if o > 1:
            inp_rows.setdefault(o, []).append(r)

    L = list(head)
    def _seccion(titulo, filas):
        if filas:
            L.append(f"  · {titulo}")
            L.extend(filas)

    L.append("")
    L.append(f"  ══ EL MODELO DE {names[0]} — la salida, completo "
             + "═" * max(0, 20 - len(names[0])))
    _seccion("transferencia (lo que entra de fuera)",
             [r for r in out_rows if kind(r) == "enlace"])
    _seccion(f"deterministas de {names[0]}",
             [r for r in out_rows if kind(r) == "det"])
    _seccion("ruido N_t (su ARMA)",
             [r for r in out_rows if kind(r) == "ruido"])

    if inp_rows:
        L.append("")
        L.append("  ══ LOS MODELOS DE LAS ENTRADAS " + "═" * 26)
        L.append("    Se estiman AQUÍ, conjuntamente con todo lo demás -- no "
                 "vienen congelados del `.pre`, que sólo aporta la semilla.")
        L.append("    Van aparte porque no forman parte de la ecuación de "
                 f"{names[0]}: describen cómo se genera cada entrada.")
        for si in sorted(inp_rows):
            L.append("")
            L.append(f"  · {names[si - 1]}")
            L.extend(inp_rows[si])
    if cov_rows:
        L.append("")
        L.append("  ══ COVARIANZAS ENTRE INNOVACIONES " + "═" * 23)
        L.extend(cov_rows)
    L.extend(tail)
    return "\n".join(L)


def _integration_order(name, f):
    """¿El ruido quedó SOBREDIFERENCIADO al meter la entrada?

    El resultado más interesante de la tesis de Muñoz, y el que suena
    imposible hasta que se ve el mecanismo: lnE es I(2) por su cuenta e I(1)
    una vez quitados los efectos de DlnM1. Ella lo señala como paradójico y
    posible sólo en muestras finitas.

    No es tan paradójico. La identificación univariante tiene UN instrumento y
    tiene que explicarlo todo con él, así que una influencia que llega de una
    entrada -- suave, persistente, errante -- se lee como tendencia propia de
    la serie y se diferencia. Con la entrada en el modelo esa parte del
    vagabundeo ya tiene dueño, y la diferencia de más está quitando algo que
    ya no está.

    La comparación es GRATIS y es la correcta: el escalón diagonal ya está
    estimado y lleva el MISMO modelo de ruido sin la transferencia. No se
    comparan verosimilitudes entre órdenes de diferenciación distintos -- eso
    sería comparar modelos de datos distintos -- sino dónde cae la raíz MA
    dentro de UN mismo orden.
    """
    from .school import integration_order_moved, noise_ma_roots

    try:
        moved, mj, md, kind = integration_order_moved(f, _diag_vigente(name)[1], 0)
        roots = noise_ma_roots(f, 0)
    except Exception:                                      # noqa: BLE001
        return []
    if not roots:
        return []
    m0, mult0, kind0 = roots[0]
    what = {"estacional": "la diferencia ESTACIONAL",
            "regular": "la diferencia REGULAR"}.get(kind0, "una diferencia")
    lines = ["", f"    Raíz MA del ruido más cercana al círculo: |z| = "
             f"{m0:.4f}  ({mult0} raíz(ces), {kind0 or 'sin clasificar'})"]
    if moved:
        lines += [f"    ⚠ Y se ACERCÓ al círculo al meter la transferencia: "
                  f"{md:.4f} en el diagonal -> {mj:.4f} aquí.",
                  "",
                  "      Eso apunta a que el ruido está SOBREDIFERENCIADO una "
                  "vez la entrada está en el modelo: " + what + " que el "
                  "modelo univariante necesitaba estaba absorbiendo parte de "
                  "la influencia de la entrada, y ahora esa influencia tiene "
                  "dueño.",
                  "",
                  "      Es el resultado que Muñoz señala como paradójico "
                  "(I(2) por su cuenta, I(1) quitados los efectos del input). "
                  "No se arregla aquí: el orden de diferenciación viene del "
                  "`.pre`. Reidentifica el output en `art` con una diferencia "
                  "menos y vuelve con el `.pre` nuevo.",
                  "",
                  "      ⚠ NO compares las dos verosimilitudes para decidir: "
                  "con órdenes de diferenciación distintos son modelos de "
                  "DATOS distintos y el número no significa nada."]
    elif m0 < 1.02:
        lines += ["    ⚠ Está muy cerca del círculo, pero NO se movió al meter "
                  "la transferencia: ya estaba así en el diagonal. Entonces "
                  "es una cuestión del modelo univariante del output, no de "
                  "la transferencia -- revísalo en `art`."]
    return lines


@mcp.tool()
def estimate(name: str, embed: bool = True, cns_path: str = "") -> str:
    """Estimate every parameter JOINTLY by exact maximum likelihood.

    `embed=True` (default, as in the C) puts the transfer INSIDE the VARMA, so
    there is no pre-sample truncation. `embed=False` subtracts it instead — the
    old cast, and what TASTE does.

    **`embed=True` is a request, not a guarantee.** When a link's two series
    carry DIFFERENT differencing operators the transfer needs the input
    re-differenced by the OUTPUT's, which is a second vector for the same series
    and the embedded cast has one column per series. The fit is then dispatched
    to the subtracting cast, and the result SAYS SO — silently honouring the
    flag while doing something else is what BUG-8 was.

    `cns_path` is an optional constraints file (free / fixed / shared / product /
    linear combination).

    PRESENT THE EQUATION BLOCK VERBATIM. Do not rebuild the parameter table.
    """
    from drtran.cli import report_fit
    from drtran.estimate import standard_errors
    from drtran.slots import build_slots, read_cns

    specs = _require(name)
    cs = _cast(name)
    table = build_slots(cs)
    if cns_path:
        if not os.path.exists(cns_path):
            raise ValueError(f"no encuentro {cns_path}")
        read_cns(cns_path, table)
    x0 = drtran.x0_full(cs, table)
    pedido = bool(embed)
    f = drtran.fit(cs, x0=x0, embed=embed, slots=table)
    if f.ifault:
        raise ValueError(f"la verosimilitud no se pudo evaluar: ifault={f.ifault}")
    _FITS[name] = f
    _TABLES[name] = table

    se = standard_errors(f)
    # BUG-81: aquí iba una orden a un asistente con nombre propio, dentro del
    # resultado; acababa en las entregas. La orden de presentar el bloque tal
    # cual vive en las instrucciones del servidor (regla 1), sin nombrar a nadie.
    head = "```\n"
    nombres = [s.name for s in specs]
    body = report_fit(f, table, nombres, se)
    if cs.links:
        agrupado = _by_series(body, cs, nombres)
        if agrupado:
            body = agrupado
    # La ECUACIÓN primero, en la forma de art: es el instrumento que el
    # analista ya sabe leer, y la tabla de ranuras es el respaldo.
    try:
        eqs = _equations(name, f, cs, table, se)
        if eqs:
            body = "\n".join(eqs) + "\n" + body
    except Exception as exc:                               # noqa: BLE001
        body = f"  (no se pudo dibujar la ecuación: {str(exc)[:120]})\n" + body
    extra = ""
    if cs.links:
        # BUG-88: el convenio, dicho donde se leen las dos cifras
        extra += ("\n  omega en convenio Box-Jenkins: ω(B) = ω0 − ω1·B − … − ωs·B^s. La "
                  "tabla da los omega[k]\n  almacenados y la ecuación, el polinomio tal "
                  "como multiplica: el peso del\n  retardo k ≥ 1 es −omega[k]. Ganancia = "
                  "ω0 − ω1 − … (entre δ(1) = 1 − δ1 − … si hay\n  denominador).\n")
    if pedido and not f.embed:
        extra += ("\n  EL CAST: se pidió el EMPOTRADO y corrió el de RESTA.\n"
                  "  Los dos operadores de diferenciación difieren, así que la "
                  "transferencia\n  necesita la entrada re-diferenciada por el "
                  "operador de la SALIDA -- un\n  segundo vector para la misma "
                  "serie, y el empotrado tiene una columna por\n  serie. Sin "
                  "esto lo ajustado sería nu(B)·Delta(B) y la GANANCIA saldría\n"
                  "  mal por Delta(1). Ver BUG-8.\n"
                  "  Consecuencia a tener presente: las verosimilitudes de los "
                  "dos casts NO son\n  comparables entre sí.\n")
    if cs.links:
        try:
            extra += "\n" + "\n".join(_what_the_transfer_bought(name, f, cs))
        except Exception as exc:                           # noqa: BLE001
            extra += f"\n  (no se pudo contrastar la transferencia: {str(exc)[:120]})"
        try:
            extra += "\n" + "\n".join(_flt_influence(name, f, table, se))
        except Exception as exc:                           # noqa: BLE001
            extra += f"\n  (no se pudo medir la influencia: {str(exc)[:100]})"
    return head + body + extra + "\n```"


# ── 4. diagnosis ───────────────────────────────────────────────────────────
def _what_now(ad, name, link_index, lags=None):
    """El nodo N6: qué hacer con el veredicto. Las ramas piden cosas OPUESTAS.

    Un diagnóstico que dice "adecuado / no adecuado" y calla deja al analista
    con la parte difícil. Y en el caso de fallo, la respuesta correcta depende
    de algo que todavía no se ha mirado: si el veredicto lo sostiene la FORMA o
    una sola OBSERVACIÓN. Re-especificar (b,r,s) alrededor de un anómalo es
    exactamente como un modelo adquiere un retardo que nadie sabe interpretar.
    """
    lines = ["", "  ── QUÉ HACER AHORA " + "─" * 39, ""]

    if not ad.exogenous:
        lines += ["    🛑 LA EXOGENEIDAD FALLA (p = %.4f). Eso NO se arregla "
                  "cambiando (b, r, s): un modelo de transferencia de una sola "
                  "entrada supone que la salida no adelanta a la entrada, y "
                  "aquí lo hace. Es el mismo hallazgo que un DAG cíclico por "
                  "otra puerta -- el sistema es SIMULTÁNEO." % ad.p_exog,
                  "",
                  "      · si es real -> `sima`, que estima VARMA sin imponer "
                  "exogeneidad;",
                  "      · si sospechas de un anómalo COMÚN a las dos series, "
                  "se calibra en `art` y vuelve en el `.pre`.",
                  "",
                  "    Lo de abajo sobre la adecuación es secundario mientras "
                  "esto no se resuelva."]

    if ad.adequate:
        if ad.exogenous:
            lines += ["    ✅ El modelo pasa las dos pruebas: la forma de la "
                      "transferencia es adecuada y la entrada se comporta como "
                      "exógena.",
                      "",
                      "      Siguiente: `impulse_response` (nu(k), acumulada y "
                      "ganancia con sus bandas), `forecast`, y `evaluate` si "
                      "quieres error fuera de muestra.",
                      "",
                      "      Antes de darlo por cerrado, dos miradas baratas: "
                      "`plot_residuals` (serie + ACF/PACF, la figura de pyfug) "
                      "para ver lo que un portmanteau agregado no ve, y "
                      "`calibrate` para saber si el veredicto de adecuación "
                      "descansa en una sola observación. Un modelo adecuado "
                      "GRACIAS a un punto es tan frágil como uno inadecuado "
                      "POR un punto."]
    else:
        lines += ["    🛑 LA ADECUACIÓN FALLA (p = %.4f): queda estructura en "
                  "la CCF a k >= 0, así que la FORMA de la transferencia no "
                  "recoge todo lo que hay." % ad.p_transfer,
                  "",
                  "      ⚠ NO re-especifiques todavía. Hay DOS causas y piden "
                  "respuestas OPUESTAS, y sólo se distinguen mirando:",
                  "",
                  f"      1. `calibrate({name!r}, link_index={link_index})` "
                  "PRIMERO. Dice si el veredicto se sostiene en la forma o en "
                  "una sola observación.",
                  "      2. · si es la FORMA -> vuelve a `identify_link` y "
                  "revisa (b, r, s) con la CCF delante;",
                  "         · si es una OBSERVACIÓN -> es una INTERVENCIÓN, y "
                  "se calibra en `art`, sobre el escalón univariante, no aquí. "
                  "Re-especificar la forma alrededor de un anómalo es como un "
                  "modelo acaba con un retardo que nadie sabe interpretar.",
                  "",
                  "      `plot_calibration` enseña la CCF con y sin la "
                  "observación sospechosa: en la escuela eso se comprueba "
                  "mirando, no se supone."]

    lines += _reformulation_order(ad, name, link_index, lags=lags)

    if ad.significant_lags is not None and len(ad.significant_lags):
        lines += ["",
                  "    (Los cruces individuales de arriba son orientativos: con "
                  "~25 retardos al 5 % se espera alguno por azar. El contraste "
                  "conjunto es el portmanteau, no el recuento de barras.)"]
    return lines


_jb_falla = [False]      # lo pone `_residual_panel`, lo lee el veredicto


def _residual_panel(name, f, Q, p, k, df, todas=None):
    """El residuo del output leído como lo lee art, con los mismos contrastes.

    art cierra cada modelo univariante con cuatro líneas -- veredicto, ruido
    blanco (Q), normalidad (JB), asimetría y curtosis -- y una lista de
    residuos extremos con la forma de intervención que sugieren. mtram daba
    sólo la Q. Un analista que venía leyendo ese panel encuentra aquí medio
    panel y tiene que preguntarse si lo demás no se calculó o no hacía falta.

    Los estadísticos salen de `fue.diagnostics`, que es de donde salen los de
    art: dos implementaciones del mismo contraste acaban dando dos números,
    y ya pagamos esa factura una vez con la corrección de grados de libertad.

    Lo que NO se duplica es el barrido de anómalos. art lo resuelve con |z| y
    mtram tiene `calibrate`, que hace leave-one-out sobre los INSTRUMENTOS --
    la CCF y el portmanteau de adecuación-- y contesta la pregunta que
    importa aquí ("¿cambiaría mi conclusión?") en vez de una aproximación. Se
    cuentan los extremos y se remite allí.
    """
    import numpy as np

    from .netid import residuals

    _jb_falla[0] = False
    if todas and len(todas) > 1:
        # BUG-85: una línea por retardo, cada una con su p
        L = [f"    Ruido blanco (Q): {'✓' if p >= 0.05 else '✗'}  "
             + ";  ".join(f"Q({kk}) = {QQ:.2f}, g.l. = {dd}, p = {pp:.4f}"
                          for QQ, pp, kk, dd in todas)]
    else:
        L = [f"    Ruido blanco (Q): {'✓' if p >= 0.05 else '✗'}  "
             f"Q({k}) = {Q:.2f}, g.l. = {df}, p = {p:.4f}"]
    try:
        a, ifa = residuals(f.x, f.cast_spec, embed=f.embed, structural=True)
        if ifa:
            return L
        a = np.asarray(a, float)
        r = a[:, 0] if a.ndim > 1 else a
        from fue.diagnostics import jarque_bera
        jb, pjb = jarque_bera(r)
        x = r - r.mean()
        sd = float(np.sqrt((x ** 2).mean())) or 1.0
        skew = float((x ** 3).mean() / sd ** 3)
        kurt = float((x ** 4).mean() / sd ** 4 - 3.0)
        _jb_falla[0] = bool(float(pjb) < 0.05)
        L += [f"    Normalidad (JB): {'✓' if pjb >= 0.05 else '✗'}  "
              f"JB = {float(jb):.3f}, p = {float(pjb):.4f}",
              f"    Asimetría = {skew:+.3f}, curtosis exceso = {kurt:+.3f}"]

        z = x / sd
        ext = [(i, float(z[i])) for i in range(len(z)) if abs(z[i]) > 3.0]
        if ext:
            mdl = f.cast_spec.series[0].spec.model
            lost = int(getattr(mdl.series, "nobs", len(z))) - len(z)
            from .calibrate import _date_of
            etq = ", ".join(f"{_date_of(mdl, lost + i + 1)} (z={v:+.2f})"
                            for i, v in sorted(ext, key=lambda t: -abs(t[1]))[:5])
            L += [f"    Residuos extremos (|z| > 3): {len(ext)} — {etq}",
                  "",
                  "      No los conviertas en intervenciones desde aquí. En "
                  "art un |z| alto ES el instrumento; aquí `calibrate` "
                  "contesta la pregunta que importa -- si el veredicto "
                  "cambiaría sin esa observación -- haciendo leave-one-out "
                  "sobre la CCF y el portmanteau, y además dice de qué PARES "
                  "sale un pico. Y una anomalía del univariante puede estar "
                  "ya explicada por la entrada."]
        else:
            L += ["    Residuos extremos (|z| > 3): ninguno"]
    except Exception:                                      # noqa: BLE001
        pass
    return L


def _noise_lags(f, lags=None):
    """BUG-85: los retardos a los que se lee la Q del ruido.

    Los que se pidan (`lags`), o los de la escuela: s, 2s y 3s + 3 con datos
    estacionales (un MA estacional que falta se ve a s y a 3s), y el de
    `noise_adequacy` sin estacionalidad. Nunca más allá de n/2 - 1."""
    import numpy as np

    from .netid import residuals

    a, ifa = residuals(f.x, f.cast_spec, embed=f.embed, structural=True)
    n = int(np.asarray(a).shape[0]) if not ifa else 0
    if lags:
        ks = [int(k) for k in lags]
    else:
        s = int(getattr(f.cast_spec.series[0].spec.model.series, "freq", 1) or 1)
        ks = [s, 2 * s, 3 * s + 3] if s > 1 else [min(24, max(4, n // 5))]
    top = max(1, n // 2 - 1) if n else max(ks)
    return sorted({k for k in ks if 1 <= k <= top}) or [min(ks[0], top)]


def _reformulation_order(ad, name, link_index, lags=None):
    """En qué ORDEN se arregla lo que está mal. Muñoz §2.6 p.42.

    Este es el enunciado más codificable de todo el capítulo metodológico, y
    mtram no lo decía en ninguna parte:

      "La especificación inadecuada de la relación v(B) puede generar la
       apariencia (en acf/pacf residuales) de especificación inadecuada del
       ruido theta(B) A LA VEZ QUE una ccf que requiere reformulación de la
       relación. Sin embargo, la especificación inadecuada del ruido NO puede
       dar la impresión en ccf de especificación inadecuada de la relación.
       Por estas razones, se reformula v(B) hasta que parezca adecuada ANTES
       de reformular theta(B)."

    La contaminación va en UNA dirección: una relación mal especificada
    ensucia la ACF residual **y** la CCF; un ruido mal especificado sólo
    ensucia la ACF. Así que cuando los dos instrumentos fallan a la vez, el
    orden de reparación no es cuestión de gusto -- está determinado, y el
    analista que empieza por el ruido persigue un síntoma y puede iterar
    mucho tiempo sin converger.

    Para decirlo hay que MIRAR los dos instrumentos, y hasta ahora `diagnose`
    sólo miraba uno.
    """
    f = _FITS.get(name)
    if f is None:
        return []
    try:
        from .school import noise_adequacy
        # BUG-85: la Q a varios retardos (s, 2s, 3s + 3), cada una con su p
        qs = [noise_adequacy(f, series_index=0, nlags=k)
              for k in _noise_lags(f, lags)]
    except Exception:                                      # noqa: BLE001
        return []
    qs = [q for q in qs if q[1] == q[1]]                   # sin NaN
    if not qs:
        return []
    # el veredicto lo da la peor: un MA estacional que falta se ve a s o a 3s
    Q, p, k, df = min(qs, key=lambda q: q[1])

    noise_bad, rel_bad = p < 0.05, not ad.adequate
    out = ["", "  ── EL RUIDO, Y EN QUÉ ORDEN " + "─" * 30, ""]
    out += _residual_panel(name, f, Q, p, k, df, todas=qs)
    out += [""]

    if rel_bad and noise_bad:
        out += ["",
                "    ⚠ FALLAN LOS DOS -- y el orden de reparación NO es "
                "indiferente: **primero la RELACIÓN, después el RUIDO**.",
                "",
                "      La contaminación va en una sola dirección. Una relación "
                "v(B) mal especificada ensucia la ACF residual Y la CCF a la "
                "vez; un ruido mal especificado sólo puede ensuciar la ACF, "
                "nunca la CCF (Muñoz §2.6). Así que la ACF sucia que ves "
                "puede ser un síntoma de la relación, mientras que la CCF "
                "sucia no puede venir del ruido.",
                "",
                "      Reformula (b, r, s) hasta que la CCF quede limpia y "
                "VUELVE A MIRAR la ACF: puede haberse arreglado sola. Empezar "
                "por el ruido es perseguir un síntoma, y se puede iterar mucho "
                "tiempo sin converger."]
    elif noise_bad and not rel_bad:
        out += ["",
                "    La CCF está limpia y la ACF no: la RELACIÓN se sostiene y "
                "lo que falta es estructura en el RUIDO. Eso no se toca aquí "
                "-- el modelo del ruido viene del `.pre` del output; "
                "reidentifícalo en `art` y vuelve con el `.pre` nuevo.",
                "",
                "      (Este es el único caso en que el ruido es la primera "
                "parada, y es limpio precisamente porque la CCF descarta la "
                "otra causa.)"]
    elif rel_bad:
        out += ["",
                "    La ACF del ruido está limpia, así que lo que falla es la "
                "RELACIÓN y sólo la relación. No hay ambigüedad de orden aquí."]
    else:
        out += ["", "    RELACIÓN y RUIDO limpios los dos: se sostienen por "
                "separado, y no hay ningún orden de reparación que decidir."]
    # La NORMALIDAD no entra en ese veredicto, y conviene decirlo: la
    # adecuación y el orden de reformulación se deciden con la CCF y la ACF.
    # Un JB que falla no invalida el modelo -- la ML exacta no supone
    # normalidad para ser consistente -- pero sí avisa de colas, y con
    # residuos extremos delante suele ser eso y no asimetría.
    if _jb_falla[0]:
        out += ["",
                "    ⚠ La NORMALIDAD falla, y eso NO entra en el veredicto de "
                "arriba: la adecuación y el orden de reparación se deciden "
                "con la CCF y la ACF. Lo que señala son COLAS, y con residuos "
                "extremos en la lista suele ser eso. Míralos con `calibrate` "
                "antes de tocar la forma del modelo."]
    return out


@mcp.tool()
def diagnose(name: str, link_index: int = 0, lags: str = "") -> str:
    """Is the transfer adequate, and is the input really exogenous?

    Two portmanteaus on the CCF between the estimated noise and the prewhitened
    input: k >= 0 tests the TRANSFER (lag zero belongs to it), k < 0 tests
    EXOGENEITY — significance there is feedback, and a single-input transfer
    model does not hold.

    Measured on the STRUCTURAL residuals: with a contemporaneous transfer the
    reduced-form ones are correlated by construction and would condemn a correct
    model.

    The NOISE is read with the Ljung-Box Q of the output residual at several
    lags, each with its p: `lags` ("12,24,39"), or by default s, 2s and 3s + 3
    with seasonal data.
    """
    f = _require_fit(name)
    _require_link(f, link_index, "test for adequacy or exogeneity")
    ks = [int(t) for t in str(lags).replace(";", ",").split(",") if t.strip()] \
        if lags else None
    ad = drtran.transfer_adequacy(f, link_index=link_index, embed=f.embed)
    out = (drtran.report_adequacy(ad)
           + "\n" + "\n".join(_what_now(ad, name, link_index, lags=ks)))
    # BUG-87: lo fijado en el .pre se respeta, pero se avisa si con d + D > 0
    # la media de los residuos es significativa: falta la deriva. El texto del
    # motor es el del C.
    from drtran.school import fixed_mu_drift, report_fixed_mu_drift
    warns = fixed_mu_drift(f)
    if warns:
        out += ("\n" + report_fixed_mu_drift(warns)
                + "\n\n⚠ μ FIJADA CON UNA MEDIA RESIDUAL SIGNIFICATIVA: "
                + "; ".join(f"{w['name']} (media {w['mean']:.4g}, t = {w['t']:.2f})"
                            for w in warns)
                + ". Con d + D > 0 una μ fijada es una deriva fijada, y aquí falta. "
                  "Libera μ en el .pre (o vuelve a ART) y compara.")
    return out


def _fit_variant(name, links, embed=None):
    """Ajusta una variante de la red SIN tocar el estado de la sesión.

    Un experimento de sobreajuste que deja el caso estimado en el modelo
    ampliado es una trampa: el analista lo rechaza, sigue trabajando, y todo
    lo que hace después sale del modelo que acaba de rechazar.

    La variante hereda del modelo actual (BUG-72) sus RESTRICCIONES (el `.cns`
    que `estimate` guardó en la tabla de la sesión: fijados, compartidos,
    productos, combinaciones) y su ÓPTIMO como punto de partida, con el
    parámetro nuevo a cero. Así el ampliado arranca exactamente en el modelo
    actual y su logL no puede quedar por debajo: antes arrancaba de las
    semillas univariantes con la transferencia a cero y sin el `.cns`, y daba
    LR negativos (un óptimo local peor) y liberaba los pesos fijados.

    Devuelve (fit, tabla, errores típicos); (None, None, None) si no converge.
    """
    from drtran.estimate import standard_errors
    from drtran.slots import build_slots

    cs = build_cast_spec(_require(name), links=links)
    table = build_slots(cs)
    x0 = drtran.x0_full(cs, table)
    f0, t0 = _FITS.get(name), _TABLES.get(name)
    if f0 is not None and t0 is not None:
        _hereda_restricciones(t0, table)
        x0 = _hereda_optimo(t0, np.asarray(f0.x, float), table, x0)
    f = drtran.fit(cs, x0=x0,
                   embed=(f_embed(name) if embed is None else embed),
                   slots=table)
    if f.ifault:
        return None, None, None
    return f, table, standard_errors(f)


def _ocurrencias(names):
    """Cada nombre con su número de aparición: los nombres pueden repetirse
    (dos factores AR regulares dan dos `phi_i[B^1]`, como en el C)."""
    vistos, out = {}, []
    for nm in names:
        k = vistos.get(nm, 0)
        vistos[nm] = k + 1
        out.append((nm, k))
    return out


def _hereda_optimo(t0, x0_full_actual, t1, x0_semillas):
    """El punto de partida de la variante: el óptimo actual por nombre; lo que
    la variante tiene de más (el parámetro nuevo) se queda en su semilla, que
    para un peso o un denominador nuevo es cero."""
    actual = dict(zip(_ocurrencias(t0.names), x0_full_actual))
    return np.asarray([actual.get(k, x0_semillas[i])
                       for i, k in enumerate(_ocurrencias(t1.names))], float)


def _hereda_restricciones(t0, t1):
    """Copia a `t1` las restricciones de `t0`, por nombre. Una restricción que
    nombra un parámetro que la variante no tiene se omite (no puede pasar al
    AMPLIAR: la variante tiene todos los del modelo actual)."""
    from drtran.slots import ALIAS, FIXED, LINCOMB, PRODUCT

    nm = t0.names
    for s in t0.slots:
        if t1.index(s.name) < 0:
            continue
        try:
            if s.kind == FIXED:
                t1.set_fixed(s.name, s.value)
            elif s.kind == ALIAS:
                t1.set_shared(s.name, nm[s.pa])
            elif s.kind == PRODUCT:
                t1.set_product(s.name, nm[s.pa], nm[s.pb], sign=s.value)
            elif s.kind == LINCOMB:
                t1.set_lincomb(s.name, [(sg, nm[a], nm[b] if b >= 0 else None)
                                        for sg, a, b in s.terms])
        except (KeyError, ValueError):
            continue


def f_embed(name):
    f = _FITS.get(name)
    return True if f is None else bool(f.embed)


@mcp.tool()
def overfit(name: str, link_index: int = 0) -> str:
    """Overfit ON PURPOSE: enlarge the transfer and see whether it protests.

    Every one of Muñoz's six cases does this, and none of them skips it even
    when nothing looks wrong — an adequate portmanteau says the model is not
    contradicted, and that is not the same as saying nothing better was
    available. Brajín §2.3.1 states the doctrine: a model is confirmed by
    enlarging it and finding the extra parameters non-significant.

    Two enlargements, one at a time: one more numerator weight (s+1) and one
    denominator (r+1). Each is refitted jointly FROM THE CURRENT OPTIMUM, with
    the current constraints (the `.cns`), the new parameter at zero, and
    compared by likelihood ratio with the free parameters it adds (1).

    **A failed experiment is not a confirmation.** Muñoz 6.4.3 abandons an
    overfit because "la situación de estimación está mal definida (altas
    correlaciones entre muchos de los parámetros de relación), por lo que este
    experimento puede considerarse FALLIDO" — the enlarged model says nothing
    about the small one, in either direction. That distinction is reported.

    The session's estimated model is left untouched.
    """
    from scipy import stats as _st

    from .school import worst_correlations

    f0 = _require_fit(name)
    _require_link(f0, link_index, "overfit")
    links = list(f0.cast_spec.links)
    lk = links[link_index]
    ll0 = float(f0.loglik)

    out = ["```", f"  SOBREAJUSTE de {name!r}, enlace {link_index} "
           f"(b={lk.b}, r={lk.r}, s={lk.s})", "",
           f"  Modelo actual:  logL = {ll0:.6f}", ""]

    trials = [("s+1  (un peso más en el numerador)",
               Link(lk.out, lk.inp, lk.b, lk.r, lk.s + 1),
               f"omega{link_index + 1}[{lk.s + 1}]"),
              ("r+1  (un denominador)",
               Link(lk.out, lk.inp, lk.b, lk.r + 1, lk.s),
               f"delta{link_index + 1}[{lk.r + 1}]")]   # delta_0 = 1 va implícito

    verdicts = []
    for label, newlk, slot in trials:
        v = list(links); v[link_index] = newlk
        f1, t1, se1 = _fit_variant(name, v)
        if f1 is None:
            out += [f"  {label}", "    ✗ no converge — eso ya es información: "
                    "el parámetro extra no tiene dónde ir.", ""]
            verdicts.append(("no converge", label)); continue
        ll1 = float(f1.loglik)
        lr = 2.0 * (ll1 - ll0)
        # los g.l. son los parámetros LIBRES que la variante añade (BUG-72):
        # con el `.cns` heredado, 1; sin él, todos los que liberaba
        t0 = _TABLES.get(name)
        gl = (t1.n_free - t0.n_free) if t0 is not None else 1
        gl = max(gl, 1)
        p = float(1.0 - _st.chi2.cdf(max(lr, 0.0), gl))
        val, err = school_slot(f1, t1, se1, slot)
        pairs, nflag = worst_correlations(f1, se1, t1, top=3)
        out += [f"  {label}",
                f"    logL = {ll1:.6f}   LR = {lr:.3f}  ({gl} g.l.)  p = {p:.4f}"]
        if lr < -1e-4:
            # el ampliado ANIDA al actual y arranca en él: menos verosimilitud
            # solo puede ser el optimizador, no los datos
            out += ["    ⚠ EXPERIMENTO FALLIDO: el modelo ampliado anida al actual y "
                    "arranca en su óptimo, así que su logL no puede ser menor. Ha "
                    "fallado el optimizador; el LR no se lee.", ""]
            verdicts.append(("fallido", label))
            continue
        if val is not None and err and err > 0:
            out.append(f"    {slot} = {val:+.6f}  (e.t. {err:.6f}, "
                       f"t = {val / err:.2f})")
        elif val is not None:
            out.append(f"    {slot} = {val:+.6f}  (sin error típico)")
        if nflag:
            worst = pairs[0] if pairs else ("", "", float("nan"))
            out += [f"    ⚠ EXPERIMENTO FALLIDO: {nflag} pareja(s) de "
                    "parámetros con |correlación| >= .9 "
                    f"({worst[0]} / {worst[1]}: {worst[2]:+.3f}). La "
                    "situación de estimación del modelo ampliado está mal "
                    "definida, así que NO dice nada sobre el pequeño -- ni a "
                    "favor ni en contra (Muñoz 6.4.3)."]
            # Un caso concreto que NO es mala suerte: el último peso del
            # numerador contra el denominador nuevo. Los dos describen la misma
            # cola, así que sobre un modelo que no necesita denominador la
            # colinealidad es la respuesta ESPERADA, no un accidente. Decirlo
            # evita que el analista lea "fallido" como "mal dato".
            tail = {f"omega{link_index + 1}[{lk.s}]",
                    f"delta{link_index + 1}[{lk.r + 1}]"}
            if newlk.r > lk.r and {worst[0], worst[1]} == tail:
                out += ["      (Y aquí la pareja es el último peso del "
                        "numerador contra el denominador nuevo: los dos "
                        "describen la misma cola. Sobre un modelo que NO "
                        "necesita denominador esa colinealidad es lo que "
                        "cabe esperar -- el experimento no fracasa por los "
                        "datos, fracasa porque la ampliación es redundante.)"]
            verdicts.append(("fallido", label))
        elif p < 0.05:
            out += ["    → el parámetro extra SÍ aporta. El modelo actual se "
                    "queda corto por ese lado."]
            verdicts.append(("aporta", label))
        else:
            out += ["    → no aporta. Por este lado el modelo actual se "
                    "sostiene."]
            verdicts.append(("no aporta", label))
        out.append("")

    kinds = [k for k, _ in verdicts]
    clean = [lb for k, lb in verdicts if k == "no aporta"]
    failed = [lb for k, lb in verdicts if k in ("fallido", "no converge")]
    if "aporta" in kinds:
        out += ["  El modelo NO está cerrado: alguna ampliación aporta. "
                "Cámbiala con `set_network` y vuelve a `estimate` y "
                "`diagnose` -- una ampliación significativa cambia también el "
                "veredicto de adecuación, no sólo la verosimilitud."]
    elif clean:
        out += ["  ✅ CONFIRMADO por %d de %d ampliaciones: no significativas "
                "y con la estimación bien definida. Esto es más que un "
                "portmanteau adecuado -- un portmanteau dice que el modelo no "
                "está CONTRADICHO; esto dice que ampliarlo no compra nada."
                % (len(clean), len(verdicts))]
        if failed:
            out += ["  Las otras (%s) no llegaron a veredicto, y eso no cuenta "
                    "ni a favor ni en contra." % "; ".join(failed)]
    else:
        out += ["  Sin veredicto: NINGUNA ampliación salió bien condicionada, "
                "y un sobreajuste mal condicionado se descarta, no se "
                "interpreta. El modelo no queda confirmado ni desmentido."]
    # BUG-88 y BUG-78: lo que se imprime son los omega[k]/delta[k] almacenados
    # (convenio de Box y Jenkins) y en las unidades del motor.
    _k, _que = _cruce(f.cast_spec if (f := _FITS.get(name)) is not None
                      else build_cast_spec(_require(name), links=_LINKS.get(name)),
                      lk.out, lk.inp)
    out += ["", "  omega[k] y delta[k] van como se almacenan (convenio Box-Jenkins: "
            "ω(B) = ω0 − ω1·B − …,", "  δ(B) = 1 − δ1·B − …): el peso del retardo "
            "k ≥ 1 es −omega[k]."
            + ("" if abs(_k - 1.0) <= 1e-12 else
               f" Y van en las unidades del motor:\n  por {_k:g} en las de cada serie "
               f"({_que}).")]
    out += ["", f"  (El modelo estimado de {name!r} sigue siendo el de antes: "
            "estas variantes no se han guardado.)", "```"]
    return "\n".join(out)


def school_slot(fit, table, se, name):
    """`school._slot` por la puerta principal, para los tools de arriba."""
    from .school import _slot
    return _slot(fit, table, se, name)


@mcp.tool()
def calibrate(name: str, link_index: int = 0, threshold: float = 3.5) -> str:
    """Which observations are BENDING the instruments — and what to do about it.

    Leave-one-out over the CCF and the adequacy portmanteau. Its verdict is the
    branch to take at node N6 when adequacy fails, and the two branches need
    OPPOSITE responses:

    * **shape** — no single observation explains the failure → re-identify
      (b, r, s);
    * **observation** — the verdict rests on one point → that is an
      INTERVENTION. Re-specifying the shape around it is how a model acquires a
      lag nobody can interpret. Interventions are calibrated in `art`, on the
      univariate rung, and travel here in the `.pre`.

    This is NOT ART's scan run again: an anomaly in the output's univariate
    residuals may be explained by the INPUT once the transfer is in the model.
    What survives the joint fit is the genuine one.
    """
    from .calibrate import calibrate as _cal
    from .calibrate import report_calibration

    f = _require_fit(name)
    _require_link(f, link_index, "calibrate")
    txt = report_calibration(_cal(f, link_index=link_index,
                                  threshold=threshold))
    return txt + "\n" + "\n".join(_which_pairs(f, link_index))


def _which_pairs(f, link_index):
    """El pico de la CCF residual, trazado a PARES de observaciones.

    `calibrate` pregunta "qué observación tuerce los instrumentos" y contesta
    con leave-one-out sobre una serie. Los casos de Muñoz preguntan algo un
    paso más fino, y la respuesta es un PAR:

      "se justifica por distorsión negativa entre el ruido preblanqueado y los
       residuos del input en II/94 y II/92, y III/86 y III/84" (6.4.2, ret. 8)

    Dos fechas, una en cada serie, separadas por el retardo. Y no es otra
    manera de decir "un anómalo": ninguna de las dos observaciones tiene por
    qué ser extrema por su cuenta. El coeficiente de la CCF es una suma de
    PRODUCTOS, y un producto es grande cuando los dos factores son
    medianamente grandes A LA VEZ y del mismo signo. Un par de observaciones
    corrientes que se alinean puede cargar con un coeficiente entero, y ningún
    barrido sobre una sola serie lo enseñará jamás.

    Distinguirlo importa porque las dos cosas piden respuestas distintas: un
    anómalo es una intervención; una coincidencia de dos valores moderados a
    una distancia fija es o una dinámica real que el modelo no recoge, o nada.
    """
    from .school import ccf_pairs

    try:
        lag, r_k, pairs = ccf_pairs(f, link_index)
    except Exception:                                      # noqa: BLE001
        return []
    if not pairs:
        return []
    names = f.cast_spec.names
    li = f.cast_spec.links[link_index]
    out = ["```", f"  DE QUÉ PARES SALE EL PICO — retardo {lag}, "
           f"r = {r_k:+.4f}", "",
           f"    {names[li.inp]:>12s}   {names[li.out]:>12s}    "
           "aporta al coeficiente", "    " + "-" * 52]
    for dx, dn, c in pairs:
        out.append(f"    {dx:>12s}   {dn:>12s}   {100 * c:>10.1f} %")
    top = 100 * abs(pairs[0][2])
    out.append("")
    if top > 15.0:
        out += [f"    ⚠ Un solo par carga con el {top:.0f} % del coeficiente. "
                "Míralo antes de tratar ese retardo como estructura.",
                "",
                "      Ojo a qué NO dice esto: no dice que ninguna de las dos "
                "observaciones sea anómala. El coeficiente es una suma de "
                "productos, así que dos valores moderados que se alinean "
                "bastan, y un barrido sobre una sola serie no los ve. Si son "
                "dos fechas con una historia común, es un suceso; si no, es "
                "coincidencia y el retardo no significa nada."]
    else:
        out += [f"    Ningún par domina (el mayor aporta el {top:.0f} %): el "
                "coeficiente lo sostiene la muestra entera, no un suceso."]
    out.append("```")
    return out


@mcp.tool()
def plot_calibration(name: str, link_index: int = 0, path: str = "") -> list:
    """PLOT the CCF **with and without** the dominant anomaly — the verification.

    In the school's teaching this is a fact to VERIFY, not to infer, and it is
    easy to see: an anomaly inflates the residual variance, which is the divisor
    of every correlation, so it flattens ALL the lags at once — not only the ones
    it touches. Take the point out and the coefficients come back.

    Show this beside `calibrate`'s table. The number (`CCF x`) states the claim;
    the picture is what lets the analyst check it.
    """
    from .calibrate import calibrate as _cal
    from .calibrate import plot_calibration as _pcal
    from .plots import save

    f = _require_fit(name)
    _require_link(f, link_index, "plot the calibration")
    cal = _cal(f, link_index=link_index)
    if not cal.anomalies:
        raise ValueError("no hay ninguna anomalía por encima del umbral: "
                         "nada que verificar")
    return _fig_result(_pcal(cal), _png(name, f"cal{link_index}", path),
                       "CCF con y sin la observación sospechosa")


# ── 5. structure ───────────────────────────────────────────────────────────
def _irf_en_unidades(f, link_index, ir):
    """BUG-78: la irf en las unidades de cada serie, y la nota que lo dice.

    El motor trabaja en refactor·BoxCox; si los dos ficheros no comparten
    factor o lambda, nu_k, la acumulada y la ganancia llevan el cociente
    (BUG-70). `estimate` ya la daba en las unidades de cada serie; aquí se
    aplica el mismo factor (`_cruce`, `fue.scale.display_cross`). Devuelve la
    irf convertida (o la misma si el factor es 1) y la nota de unidades.
    """
    import dataclasses

    lk = f.cast_spec.links[link_index]
    k, que = _cruce(f.cast_spec, lk.out, lk.inp)
    if abs(k - 1.0) <= 1e-12:
        return ir, f"Unidades: {que} (los dos ficheros en la misma escala del motor)."
    a = abs(k)
    ir2 = dataclasses.replace(
        ir, nu=np.asarray(ir.nu) * k, se=np.asarray(ir.se) * a,
        cum=np.asarray(ir.cum) * k, se_cum=np.asarray(ir.se_cum) * a,
        gain=float(ir.gain) * k, se_gain=float(ir.se_gain) * a)
    return ir2, (f"Unidades: EN LAS DE CADA SERIE — {que}. El motor da estas cifras "
                 f"multiplicadas por {1.0 / k:g} (los ficheros no comparten factor de "
                 "reescala o lambda); la ganancia coincide con la de `estimate` en las "
                 "unidades de cada serie.")


@mcp.tool()
def impulse_response(name: str, link_index: int = 0) -> str:
    """nu(k), its cumulative sum and the GAIN, with standard errors.

    nu_k is the response of the output k periods later to a ONE-OFF unit shock;
    the cumulative column is the response to a PERMANENT change and converges to
    the gain. This is usually the answer the analyst came for.

    Unlike a VAR's, this impulse response IS identified without an ordering —
    because the restrictions (exogenous input, diagonal Q) are declared and
    tested, not assumed.
    """
    from drtran.estimate import standard_errors
    from drtran.irf import impulse_response as _irf
    from drtran.irf import report_irf

    f = _require_fit(name)
    se = standard_errors(f)
    cov = None if se.ifault else se.cov
    ir, nota = _irf_en_unidades(f, link_index, _irf(f, link_index=link_index, cov=cov))
    return (report_irf(ir) + "\n  " + nota
            + "\n  nu_k va con el signo con que multiplica (el de la ecuación): "
              "con omega(B) = w0 - w1·B - ..., nu_1 = -omega[1] cuando r = 0.")


@mcp.tool()
def variance_decomposition(name: str, series_index: int = 0, horizon: int = 12) -> str:
    """How much of the forecast error comes from EACH source of innovation.

    REFUSES when the structural Q is not diagonal: with correlated innovations
    the decomposition is not unique, it needs an ordering, and that is the VAR's
    problem. Transmit the refusal — do not go looking for a number anyway.
    """
    from drtran.forecast import forecast as _fcast
    from drtran.forecast import variance_decomposition as _fevd

    f = _require_fit(name)
    cs = f.cast_spec
    fc = _fcast(f, L=horizon, embed=f.embed)
    shares, why = _fevd(fc, series=series_index)
    if shares is None:
        return ("NO SE PUEDE DESCOMPONER, y decirlo es la respuesta correcta:\n  "
                + why)
    nm = list(cs.names)
    head = "    l  " + "".join(
        f"{('ruido propio' if j == series_index else nm[j]):>14.14s}"
        for j in range(cs.m))
    out = [f"  {nm[series_index]} — % de la varianza del error de previsión del NIVEL",
           "", head, "  " + "-" * (5 + 14 * cs.m)]
    for l in range(horizon):
        out.append(f"  {l+1:3d}  " + "".join(f"{100*shares[l, j]:13.1f}%"
                                             for j in range(cs.m)))
    return "\n".join(out)


# ── 6. forecasting ─────────────────────────────────────────────────────────

def _cruce(cast_spec, i_out, i_inp):
    """(k, qué es): el factor que lleva un coeficiente de la serie `i_inp` en
    la ecuación de `i_out` de las unidades del motor a las de cada serie, y en
    qué queda. La regla es `fue.scale.display_cross` (BUG-70)."""
    from fue.scale import display_cross, display_scale
    mo = cast_spec.series[i_out].spec.model
    mi = cast_spec.series[i_inp].spec.model
    lo, li = float(mo.boxlam), float(mi.boxlam)
    fo = float(getattr(mo, "refactor", 1.0) or 1.0)
    fi = float(getattr(mi, "refactor", 1.0) or 1.0)
    po, pi = display_scale(lo, fo).percent, display_scale(li, fi).percent
    que = ("una elasticidad: % de la salida por 1 % de la entrada" if po and pi else
           "% de la salida por unidad de la entrada" if po else
           "unidades de la salida por 1 % de la entrada" if pi else
           "unidades de la salida por unidad de la entrada")
    return display_cross(lo, fo, li, fi), que

@mcp.tool()
def forecast(name: str, horizon: int = 12, series_index: int = 0) -> str:
    """Forecast the LEVEL with its band, plus the period and annual variations.

    The band is formed in the TRANSFORMED scale and mapped back, so with a log
    model it is ASYMMETRIC. Never build it by adding 1.96 standard errors to a
    level: the STD columns are relative (percentages), not index points.

    With a DISPATCHED model the forecast follows TASTE's route -- each input
    forecast by its own model, the noise by its own ARMA, joined on the LEVELS
    -- rather than the embedded cast's recursion. It is a different procedure,
    not the same one corrected, and the result says which one ran.
    """
    from drtran.forecast import forecast as _fcast
    from drtran.forecast import level_band

    f = _require_fit(name)
    cs = f.cast_spec
    fc = _fcast(f, L=horizon, embed=f.embed)
    lvl, lo, hi = level_band(fc, cs, series=series_index)
    # BUG-70: el s.e. sale del motor en refactor·BoxCox; es un porcentaje
    # solo con logaritmos, y entonces 100/factor veces lo que da el motor.
    from fue.scale import display_scale as _ds
    _m = cs.series[series_index].spec.model
    _d = _ds(float(_m.boxlam), float(getattr(_m, "refactor", 1.0) or 1.0))
    se = np.asarray(fc.se("level", series_index), float) * _d.k
    out = [f"  PREVISIÓN — {cs.names[series_index]}  (nivel, banda al 95 %)",
           "",
           "   h        nivel      inferior     superior    "
           + ("s.e.(%)" if _d.percent else "   s.e."),
           "  " + "-" * 52]
    for l in range(horizon):
        out.append(f"  {l+1:3d}  {lvl[l]:11.4f}  {lo[l]:11.4f}  {hi[l]:11.4f}"
                   f"  {se[l]:8.4f}")
    out.append("")
    out.append("  La banda NO es simétrica: se forma en la escala transformada")
    out.append("  y se deshace la Box-Cox. El s.e. es "
               + ("RELATIVO (un porcentaje)." if _d.percent else
                  "el de la serie transformada, en sus unidades"
                  + (" (las de la serie)." if _d.unit == "series" else ".")))
    return "\n".join(out)


@mcp.tool()
def evaluate(name: str, window: int, horizon: int = 6, cns_path: str = "",
             path: str = "") -> str:
    """Out-of-sample evaluation: estimate ONCE on 1..window, then roll the origin.

    The only thing here that compares the model against WHAT HAPPENED instead of
    against itself — every other figure the suite prints is theoretical. Run it
    on two specifications to decide empirically which forecasts better.

    It evaluates the ADOPTED model: the constraints `estimate` used (its
    `.cns`) by default, or those of `cns_path`. `window` counts observations of
    the OUTPUT, and every series is cut at that DATE. The per-origin errors are
    written to a CSV (`path`; by default in the temporary directory, like the
    figures) and its path is returned. ITS `error` COLUMN IS FORECAST MINUS
    ACTUAL, as the C writes it: the opposite sign of fuf's convention, which
    drvarma, drvec and janus use. MAE, RMSE and MAPE do not depend on it;
    janus recomputes the error from `actual` and `forecast`.
    """
    import os as _os

    from drtran.evaluate import (fixed_window_fit, report_rolling,
                                 rolling_evaluation, write_rolling_csv)
    from drtran.slots import build_slots, read_cns

    specs = _require(name)
    links = _LINKS.get(name, [])
    if cns_path and not _os.path.exists(cns_path):
        raise ValueError(f"no encuentro {cns_path}")
    t0 = _TABLES.get(name)

    # BUG-76: el modelo evaluado es el adoptado, con sus restricciones
    def _slots_of(cs):
        t = build_slots(cs)
        if cns_path:
            read_cns(cns_path, t)
        elif t0 is not None:
            _hereda_restricciones(t0, t)
        return t

    f, cs_w = fixed_window_fit(specs, links, window=window, embed=True,
                               slots_of=_slots_of)
    ev = rolling_evaluation(f.x, specs, links, window=window, horizon=horizon)

    if not path:          # como las figuras (_png): pásale `path` para la entrega
        path = _os.path.join(tempfile.gettempdir(),
                             f"mtram_{name}_eval_w{window}_h{horizon}.csv")
    write_rolling_csv(ev, path)

    # lo que se evaluó, dicho (BUG-76 y BUG-77)
    ts0 = cs_w.series[0].spec.ts
    y0, p0 = ts0.start
    fq = int(ts0.freq or 1)
    fin = y0 * fq + (p0 - 1) + int(ts0.nobs) - 1
    fecha = (f"{fin // fq}:{fin % fq + 1:02d}" if fq > 1 else f"{fin // fq}")
    tab = f.slots
    n_res = (len(tab) - tab.n_free) if tab is not None else 0
    origen = (f"las de {cns_path}" if cns_path else
              "las del modelo adoptado (las de su estimate, con su .cns si lo hubo)"
              if t0 is not None else "las de defecto (no hay un estimate previo)")
    notas = ["",
             f"  Ventana: {window} observaciones de la salida, hasta {fecha}; cada "
             "serie se corta en esa FECHA.",
             f"  Restricciones: {origen}; {n_res} parámetro(s) fijado(s) o atado(s) "
             "(las covarianzas q no liberadas cuentan como fijas a 0), "
             f"{len(f.xfree) if f.xfree is not None else len(f.x)} libre(s).",
             "  En la ventana se reestima TODO el modelo conjunto, también el "
             "modelo univariante de",
             "  cada entrada; en cada origen la entrada futura se PREVÉ con ese "
             "modelo (no se usa su valor real).",
             f"  Errores por origen: {path}"]
    return report_rolling(ev) + "\n" + "\n".join(notas)


# ── autonomous: the same nodes, the documented defaults, said out loud ─────
@mcp.tool()
def build_model(name: str, horizon: int = 12) -> str:
    """AUTONOMOUS run: walk the ladder taking the documented default at every
    decision node, and REPORT WHICH ONE IT TOOK at each.

    The nodes are in `docs/DECISION_NODES.md`. The two rules this obeys:

    * **it never makes a claim the data cannot make for it** — it does not free a
      covariance, does not invent a constraint, and does not prune a cycle;
    * **it differs from guided only in who decides**, never in what is computed.
      A guided run that made the same choices reaches the same model.

    It STOPS, rather than choosing, at two points: a cyclic network (the system
    is simultaneous — `sima`) and a failed exogeneity test (a single-input
    transfer model does not hold). Both are findings, not obstacles.
    """
    from .estimate import standard_errors
    from .forecast import forecast as _fcast
    from .forecast import level_band
    from .irf import impulse_response as _irf
    from .slots import build_slots

    specs = _require(name)
    log = [f"RUN AUTÓNOMO — {name!r}", "=" * 62, ""]

    # N0 — the output
    log += [f"N0  salida = {specs[0].name} (el primer .pre). No es deducible de "
            f"los datos:", "    es la pregunta que trae el analista.", ""]

    # N2 — the network, from the residual CCFs of the diagonal
    cs0 = build_cast_spec(specs)
    f0 = drtran.fit(cs0, embed=True)
    net = drtran.identify_network(cs0, x=f0.x)

    cyc = net.cycle
    if cyc is not None:
        route = " -> ".join(net.names[i] for i in cyc)
        log += ["N2′ CICLO EN LA RED PROPUESTA: " + route,
                "",
                "    Sin orden topológico no hay VARMA triangular: el sistema es",
                "    SIMULTÁNEO. Podar el enlace más débil para que 'funcione'",
                "    sería inventar una estructura recursiva que los datos no",
                "    sostienen. Esto es un HALLAZGO, no un obstáculo.",
                "",
                "    → El asistente que corresponde es `sima` (VARMA simultáneo):",
                _handoff_to_sima(name, specs),
                "    → O poda tú uno de esos enlaces: la poda es tu juicio."]
        return "\n".join(log)

    if not net.candidates:
        log += ["N2  ningún enlace por encima de la banda: no hay transferencia",
                "    que identificar. El modelo es el DIAGONAL.",
                f"    logL = {f0.loglik:.6f}"]
        return "\n".join(log)

    links = net.links
    log += ["N2  red (candidatos tal como salen, sin podar):"]
    for c in net.candidates:
        log.append(f"      {net.names[c.inp]} -> {net.names[c.out]}   "
                   f"pico {c.peak:+.3f}   b={c.b} r=0 s={c.s}")
    log += ["", "N3  covarianzas contemporáneas: NINGUNA liberada."]
    if net.covariances:
        for i, j, r0 in net.covariances:
            log.append(f"      {net.names[i]} · {net.names[j]}  r(0) = {r0:+.3f}"
                       "  ← detectada, NO liberada")
        log += ["    Liberarlas es una afirmación sobre el mundo, y además cuesta",
                "    la descomposición de la varianza. Decisión del analista."]
    log += ["", "N4  restricciones: ninguna. Codifican teoría; un run autónomo",
            "    no tiene ninguna.",
            "", "N5  cast: EMPOTRADO (el defecto; no trunca la muestra).", ""]

    _LINKS[name] = links
    cs = build_cast_spec(specs, links=links)
    table = build_slots(cs)
    f = drtran.fit(cs, x0=drtran.x0_full(cs, table), embed=True, slots=table)
    if f.ifault:
        return "\n".join(log + [f"La verosimilitud no se pudo evaluar: "
                                f"ifault={f.ifault}. Me detengo."])
    _FITS[name] = f
    _TABLES[name] = table
    log += [f"    estimado: logL = {f.loglik:.6f}   ({f.status}, "
            f"{f.nit} iteraciones)", ""]

    # N6 — diagnosis, with ONE revision loop back to N1 if the shape is wrong
    log += ["N6  diagnosis:"]
    stop = False
    revised = False
    for _pass in (0, 1):
        bad = []
        for k in range(len(links)):
            ad = drtran.transfer_adequacy(f, link_index=k, embed=True)
            nm = f"{net.names[links[k].inp]} -> {net.names[links[k].out]}"
            log.append(f"      {nm}:  adecuación p = {ad.p_transfer:.4f}   "
                       f"exogeneidad p = {ad.p_exog:.4f}")
            if ad.p_transfer < 0.05:
                bad.append(k)
        if not bad or revised:
            break
        # La adecuación falla, y hay DOS causas que piden respuestas opuestas.
        # Antes de revisar la forma hay que descartar que sea UNA observación:
        # reespecificar alrededor de un anómalo es como un modelo acaba con un
        # retardo que nadie sabe interpretar.
        from .calibrate import calibrate as _cal
        por_obs = []
        for k in list(bad):
            cal = _cal(f, link_index=k)
            if cal.verdict == "observation":
                d = cal.decisive[0]
                por_obs.append((k, d))
                bad.remove(k)
                nm = f"{net.names[links[k].inp]} -> {net.names[links[k].out]}"
                log += ["",
                        f"    ⚠ {nm}: la adecuación NO falla por la forma, falla",
                        f"      por UNA observación ({d.date}): sin ella la p pasa",
                        f"      de {cal.p_transfer:.4f} a {d.p_transfer_without:.4f}.",
                        "      Eso es una INTERVENCIÓN, y se calibra en `art`, en",
                        "      el escalón univariante, no reespecificando aquí.",
                        "      NO reviso (b,r,s) de este enlace."]
        if not bad:
            break
        log += ["", "    La adecuación falla y ninguna observación suelta lo",
                "    explica: la FORMA es la equivocada. Vuelvo a N1 con el",
                "    preblanqueo bivariante, que es el instrumento fino. Una",
                "    sola revisión."]
        for k in bad:
            lk = links[k]
            cs_k = build_cast_spec(specs, links=[Link(lk.out, lk.inp, 0, 0, 0)])
            idt = drtran.identify(cs_k, cs_k.links[0])
            links[k] = Link(lk.out, lk.inp, b=idt.b, r=idt.r, s=idt.s)
            log.append(f"      {net.names[lk.inp]} -> {net.names[lk.out]}:  "
                       f"b={lk.b} r={lk.r} s={lk.s}  ->  "
                       f"b={idt.b} r={idt.r} s={idt.s}")
        _LINKS[name] = links
        cs = build_cast_spec(specs, links=links)
        table = build_slots(cs)
        f = drtran.fit(cs, x0=drtran.x0_full(cs, table), embed=True, slots=table)
        if f.ifault:
            return "\n".join(log + [f"    la reestimación falló: ifault={f.ifault}"])
        _FITS[name] = f
        _TABLES[name] = table
        revised = True
        log += [f"    reestimado: logL = {f.loglik:.6f}   ({f.status}, "
                f"{f.nit} iteraciones)", ""]

    for k in range(len(links)):
        ad = drtran.transfer_adequacy(f, link_index=k, embed=True)
        nm = f"{net.names[links[k].inp]} -> {net.names[links[k].out]}"
        if ad.p_exog < 0.05:
            stop = True
            log += ["",
                    f"    ⚠ LA EXOGENEIDAD FALLA en {nm}. La entrada no es exógena,",
                    "      así que un modelo de transferencia de una sola entrada",
                    "      NO se sostiene. No es un problema de ajuste fino: es el",
                    "      mismo hallazgo que un DAG cíclico por otra vía.",
                    "      → `sima`. Me detengo aquí y no reespecifico alrededor."]
    if stop:
        return "\n".join(log)

    # the answer
    se = standard_errors(f)
    cov = None if se.ifault else se.cov
    log += ["", "RESULTADO", "-" * 62]
    for k in range(len(links)):
        ir = _irf(f, link_index=k, cov=cov)
        g = (f"ganancia nu(1) = {ir.gain:.6f}"
             + (f"  (s.e. {ir.se_gain:.6f}, t = {ir.gain/ir.se_gain:.2f})"
                if ir.se_gain == ir.se_gain and ir.se_gain > 1e-15 else ""))
        log.append(f"  {ir.inp_name} -> {ir.out_name}:  {g}")

    fc = _fcast(f, L=horizon, embed=True)
    lvl, lo, hi = level_band(fc, cs, series=0)
    log += ["", f"  previsión de {cs.names[0]} ({horizon} periodos, nivel, 95 %):"]
    for l in range(min(horizon, 6)):
        log.append(f"    h={l+1:2d}  {lvl[l]:11.4f}   [{lo[l]:.4f}, {hi[l]:.4f}]")
    if horizon > 6:
        log.append(f"    … hasta h={horizon}")
    log += ["", "Todos los defectos tomados están enumerados arriba. Para",
            "revisarlos uno a uno, usa el modo guiado."]
    return "\n".join(log)


# ── 7. back out ────────────────────────────────────────────────────────────
def _libre(path):
    """`path` si no existe; si no, el primer `stem.k.ext` libre (k = 2, 3, ...)."""
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    k = 2
    while os.path.exists(f"{stem}.{k}{ext}"):
        k += 1
    return f"{stem}.{k}{ext}"


def _write_joint(name, f, specs, se, outdir):
    """BUG-79: el `.out` del modelo conjunto, su red y sus restricciones.

    El `.out` lleva lo que escribe la CLI (`-m NAME`): la tabla de parámetros,
    la respuesta al impulso con sus errores típicos y la adecuación de cada
    enlace. La red va en un `.dag` y las restricciones en un `.cns`, de modo
    que `drtran-py <los .pre> -n NAME.dag -c NAME.cns` reproduce el modelo.
    Ninguno pisa un fichero anterior. Devuelve las rutas escritas.
    """
    from drtran.cli import report_fit
    from drtran.diagnose import report_adequacy, transfer_adequacy
    from drtran.irf import impulse_response as _irf
    from drtran.irf import report_irf
    from drtran.network import write_dag
    from drtran.slots import build_slots, write_cns

    cs = f.cast_spec
    nombres = [s.name for s in specs]
    table = f.slots if f.slots is not None else build_slots(cs)
    parts = [f"mtram: joint model {name!r}",
             "files  : " + ", ".join(s.path or s.name for s in specs), "",
             report_fit(f, table, nombres, se)]
    links = cs.links or []
    if links:
        cov = None if se.ifault else se.cov
        parts += ["", report_irf([_irf(f, link_index=k, cov=cov)
                                  for k in range(len(links))])]
        for k in range(len(links)):
            parts += ["", report_adequacy(transfer_adequacy(f, link_index=k,
                                                            embed=f.embed))]
    out = []
    p = _libre(os.path.join(outdir, f"{name}.out"))
    with open(p, "w") as fh:
        fh.write("\n".join(parts) + "\n")
    out.append(p)
    if links:
        p = _libre(os.path.join(outdir, f"{name}.dag"))
        write_dag(p, links, nombres)
        out.append(p)
    p = _libre(os.path.join(outdir, f"{name}.cns"))
    if write_cns(p, table, build_slots(cs)):
        out.append(p)
    return out


@mcp.tool()
def write_inp(name: str, outdir: str = ".") -> str:
    """Write the JOINTLY re-estimated univariate blocks back out as `.inp`.

    The blocks MOVE when the transfer is fitted beside them, and this is how
    those estimates leave mtram: into a modified specification, or back to ART
    and fuf, which read this format.

    **`.inp` and NOT `.pre`, and the extension is the claim.** A `.pre` is an
    `.inp` with the estimates as new initial values — an OPTIMUM, in re-runnable
    form — and the invariant is testable: run fue on a `.pre` and the numbers do
    not move. What is written here fails that test by 13.11 on the passthrough
    case, and cannot pass it: these blocks are optimal WITH the transfer, so on
    the diagonal they evaluate worse, necessarily.

    That makes it a perfectly good starting point and a false `.pre`. The file
    carries no mark of who wrote it, so a wrong extension here would be
    indistinguishable downstream from an optimum fue had certified — and the
    ladder climbs by trusting exactly that.

    The transfer is not written: this is a univariate file.
    """
    from drtran.estimate import standard_errors
    from drtran.pre import next_inp_path
    from drtran.pre import write_inp as _wpre

    f = _require_fit(name)
    specs = _require(name)
    # BUG-93: la carpeta de destino se crea; antes, «No such file or directory»
    outdir = os.path.expanduser(outdir or ".")
    os.makedirs(outdir, exist_ok=True)
    se = standard_errors(f)
    if se.ifault:
        raise ValueError("no hay errores típicos utilizables (el hessiano en este "
                         "punto no lo es); el fichero los lleva, así que "
                         "reestima antes")
    written = []
    for i, s in enumerate(specs):
        # BUG-79: el primer sufijo LIBRE, como fue; antes siempre .1 y el
        # segundo pisaba al primero
        tgt = next_inp_path(s.path, outdir=outdir, free=True)
        _wpre(f, series=i, path=tgt, std_errors=se)
        written.append(tgt)
    conjunto = _write_joint(name, f, specs, se, outdir)
    return ("Bloques univariantes reestimados escritos:\n  "
            + "\n  ".join(written)
            + "\n\nEl modelo CONJUNTO (BUG-79), para poder verificarlo y "
              "rehacerlo con la CLI:\n  "
            + "\n  ".join(conjunto)
            + "\n\n  Son `.inp`, NO `.pre`, y la extensión es la afirmación: un"
              "\n  `.pre` dice \"esto es el óptimo de esta especificación\", y"
              "\n  estos bloques son óptimos CON la transferencia, no por su"
              "\n  cuenta. Corre fue sobre uno y los números se mueven -- que es"
              "\n  la definición de una especificación, no la de un `.pre`."
              "\n\n  Para volver a subir el peldaño: estímalos con fue, que"
              "\n  devolverá `.pre` de verdad."
              "\n  La transferencia NO va en ellos: es un fichero univariante."
              "\n  Vuelve a declarar la red con set_network.")


def _cli_flags():
    """-h/--help and --version answer and exit; without them `mtram` would
    start the stdio server and seem to hang (drvarma BUG-0014)."""
    import sys
    args = sys.argv[1:]
    if any(a in ("-h", "--help") for a in args):
        print("usage: mtram [-h] [--version]\n\n"
              "mtram: the MCP server for transfer-function models and networks (engine: drtran).\n"
              "Speaks MCP over stdio: an MCP client (Claude Code, Claude Desktop)\n"
              "starts it; run by hand it waits for a client on stdin.\n\n"
              "options:\n"
              "  -h, --help  show this message and exit\n"
              "  --version   show the version and exit")
        sys.exit(0)
    if "--version" in args:
        from importlib.metadata import PackageNotFoundError, version
        try:
            v = version("drtran")
        except PackageNotFoundError:
            v = "unknown"
        print(f"mtram (drtran) {v}")
        sys.exit(0)


# Lo que las herramientas importan al ser llamadas y que carga una DLL: scipy
# (sus BLAS y LAPACK), los motores compilados de fue y drvarma, y matplotlib.
PRELOAD = ("scipy.linalg", "scipy.optimize", "scipy.stats",
           "fue", "fue.cast_us", "fue.forecast", "fue.diagnostics",
           "drvarma", "drvarma.diagnostics", "drvarma.estimate_py",
           "matplotlib.pyplot", "pyfug.graphics", "art.describe")


def _preload():
    """Carga ANTES de leer stdin lo que las herramientas cargan al llamarlas
    (BUG-91). En Windows, una DLL que se carga mientras el servidor lee stdin
    por la tubería del cliente se queda esperando: `load_pre` no volvía nunca.
    Al arrancar cuesta un par de segundos, y nada después."""
    import importlib
    import sys
    try:
        import matplotlib
        matplotlib.use("Agg")              # como drtran.plots: sin ventanas
    except ImportError:                    # matplotlib es opcional (drtran[plots])
        pass
    for m in PRELOAD:
        try:
            importlib.import_module(m)
        except ImportError:                # los opcionales que no estén
            pass
    for m in ("fue", "drvarma"):           # el motor en C se carga al usarlo
        try:
            sys.modules[m].engine_backend()
        except Exception:                  # noqa: BLE001 -- sin motor, Python
            pass


def main():                                                # pragma: no cover
    _cli_flags()
    _preload()
    mcp.run()


if __name__ == "__main__":                                 # pragma: no cover
    main()
