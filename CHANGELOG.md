# Changelog — drtran (motor) y mtram (su servidor MCP)

Los informes completos están en `docs/BUGS.md`. Etiquetas de publicación: `v*`.

## Unreleased

**The live homologation runs against the current C.** The tests that relaunch
the C binary took it from the standalone drtran repo, which is archived: its
binary was of 24 September, with the old sign of the error and without the C's
later fixes. They now take atsw-gui's `engines/drtran` (or `DRTRAN_C_DIR`). A
new test compares the fixed-window evaluation (`-estwin E -f 6 -C`) with the
C at three windows: to 1e-5, and with the sign. It is not byte for byte: at
E = 180 and 190 the two optimizers stop one iteration apart at a flat optimum,
and the forecasts differ by ~1e-6. No number of the port changes.

**The `error` of the evaluation is actual minus forecast, fuf's convention.**
The CSV of `-C` and of mtram's `evaluate` wrote forecast minus actual, as the C
did; the rest of the school (forsil, fuf, predice, drvarma, drvec, janus)
writes observed minus forecast, and the sign had no origin in it. The C and the
port change together (atsw-gui `engines/drtran`). Only the sign of that column
changes: MAE, RMSE, MAPE and the comparisons do not move.

**mtram announces drtran's version (BUG-92).** `serverInfo.version` in the
`initialize` was the version of the `mcp` library (1.30.0); now it is
drtran's.

**`write_inp` creates its folder (BUG-93).** With an `outdir` that did not
exist it failed with "No such file or directory".

Both found by the use test of atsw (art-python,
docs/ESTUDIO-prueba-de-uso.md, findings 1 and 8). No number changes.

## 0.2.9 — 2026-12-19

**mtram works on Windows (BUG-91).** The tools imported scipy, the engines and
matplotlib when they were called, and on Windows a DLL loaded while the server
reads stdin from the client's pipe waits forever: `load_pre` never returned.
The server now loads them when it starts, before it reads stdin (1.3 s). No
number changes.

## 0.2.8 — 2026-12-18

**The forecast report of the `.out` is fuf's table, as in the C.** The port
still wrote the table the C had before it took fuf's (`FORECAST REPORT — name`,
two decimals, `PERIOD`/`ANNUAL`). It now writes `FORECAST REPORT: `, `VARIABLE
NAME`, `FORECAST ORIGIN`, `LEAD TIME FOR FORECASTING` and the boxed table with
four decimals, one per series and in the C's order (the inputs before the
output): the same table fue, drvarma and drvec write, byte for byte the C's on
`tests/data/passthrough`, on a fixed window with `-O` and on models in levels.
The numbers are the ones the port already computed, but one: the standard
deviation beside the LEVEL was not put in the metric of the table when that
metric is not the model's own (a model in levels with a scale factor, or in
logarithms without one); it is now, as in the C. What reads the `.out` of the
C (janus) now reads the port's too.

**The fixed window forecasts from the origin it is told (BUG-90).** With
`-estwin E -O g` (and `-O -1`, the real-time mode) the port forecast the
window's own cast and printed that path under the origin's dates; the
aggregates (`-a`) and the HTML report (`-L`) left from the window end too.
They now leave from the origin with the window's parameters and scale, as the
C does. New `forecast.forecast_at`; `forecast` accepts `sigma2`.

**mtram, identification and diagnosis (P07 register: BUG-82 to BUG-85).**
- BUG-82: `refine_link` reads the free weights in three ways (decay, cut,
  unclear) with a decay test that tolerates noise; a long noisy tail is no
  longer called «cut», it sends to `overfit`.
- BUG-83: a stationary seasonal AR with D = 0 is not a «SARIMA» mismatch.
- BUG-84: the CCF figure draws the lags the text cites; `identify_link`
  takes `path`; the P of the figure and Brajín's R² are explained.
- BUG-85: `diagnose` gives the noise Q at s, 2s and 3s + 3 (or `lags`), each
  with its p; `plot_residuals` gives the p of the figure's Q.
**mtram `write_inp` (P07 register: BUG-79).** It takes the first free
suffix, as fue does, instead of always `.1` (a second write overwrote the
first), and it also writes the joint model: `NAME.out` (parameters, impulse
response, adequacy), `NAME.dag` and `NAME.cns`, from which the CLI reproduces
the fit. New `slots.write_cns`, the counterpart of `read_cns`.
**mtram `evaluate` (P07 register: BUG-76, BUG-77).** It evaluates the
adopted model, with the constraints `estimate` used (or a `cns_path`), and
writes the per-origin errors to a CSV whose path it returns (BUG-76). The
window counts observations of the output and cuts every series at that date,
so series with different starts work (BUG-77); the report says where the
window ends and that the inputs' models are re-estimated in it.
**mtram, presentation (P07 register: BUG-78, BUG-80, BUG-81, BUG-88).**
- BUG-78: `impulse_response` and its figure give nu_k, the cumulative
  response and the gain in each series' units, as `estimate` does since
  BUG-70, and say so; `overfit` says its weights are in the engine's units.
- BUG-80: with a denominator the gain is checked against and labelled
  omega(1)/delta(1); no more false «check the sign» warning.
- BUG-81: `estimate` no longer opens with an instruction addressed to a named
  assistant; the server instructions ask for the block verbatim.
- BUG-88: the Box-Jenkins sign convention of omega and delta is stated in the
  server instructions, under `estimate`'s table, in `overfit` and in
  `impulse_response`: a negative omega[1] in the table is a positive weight.
**Three C defects of the P07 register closed (BUG-74, BUG-86, BUG-22).** In
atsw-gui's drtran: with `-n` the `.out` header lists the files and the
network instead of calling the first file «Output (Y)» (BUG-74); the
residuals of the `.out` are dated from the start of the sample, not from 1/1
(BUG-86). BUG-22 (Box-Cox with lambda = 1) was already fixed in atsw-gui's
`lib/prewhiten`; its repro looked for the archived `drtran` binary and now
finds the maintained one. The port did not change.

**BUG-87: a fixed mu with a significant residual mean is warned about.** A mu
fixed by the `.pre` is respected, but with d + D > 0 it is a fixed drift: if
the residual mean of that series has |t| > 2, the C (after its residual
diagnostics), the port's CLI and mtram's `diagnose` say the drift may be
missing, with the C's text (`school.fixed_mu_drift`).

**BUG-75: an impossible fixed `q[i,j]` is rejected before estimating.** Q is
relative to series 1 (Q[1,1] = 1, Q[i,i] = var_i/var_1), so a `q[i,j]` fixed
in the `.cns` outside |q| < sqrt(Q[i,i] Q[j,j]) left a Q that is not a
covariance: the C wrote logL = 0, a table of zero standard errors and died in
the plot; the port returned `loglik = -inf` in silence. Both now check the
starting Q (Cholesky) and say the admissible range, the implied correlation
and that q is relative to series 1: the C exits with rc = 12 and no table,
`fit` raises `StartNotAdmissible` with the same text. A start where the
likelihood cannot be evaluated for any other reason is rejected the same way.
New open BUG-89: the C and the port seed log(var_i/var_1) differently.

**BUG-73: a fixed weight is not a degree of freedom.** The adequacy
portmanteau and mtram's LR against the diagonal model discounted the nominal
form of nu(B), (s + 1) + r, even when the `.cns` fixed or tied weights: the
more the numerator was pruned, the more liberal the adequacy and the more
conservative the LR. They now count the free `omega`/`delta` slots of the
fit (`diagnose.link_free_params`), as the C does since atsw-gui#225.

**Two defects from the course run of practice 7 (BUG-71, BUG-72).**
- **BUG-71: the N0 gate with ifadf factors.** `_en_muestra_comun` counted the
  observations lost to differencing as d + D·s, ignoring the frequency
  factors, and cut the output to a sample that was not the common one: every
  CPI with loose seasonal roots got a «No sigas» at N0 (+1.87 in the course).
  It now counts by the degree of the differencing polynomial, as
  `_muestra_comun` does, and the certificate compares the file with the model
  the gate re-estimated.
- **BUG-72: `overfit` from the current optimum, with the `.cns`.** Each
  enlargement started from the univariate seeds with the transfer at zero and
  without the constraints: negative LRs (a worse local optimum), freed fixed
  weights read with 1 d.f. It now inherits the session's constraints and
  starts at the current optimum with the new parameter at zero, counts the
  d.f. as the free parameters it adds, and says that a negative LR is the
  optimiser's failure.

**The CCF is drawn by pyfug** (`pyfug.graphics.ccf`, pyfug >= 2.1.0), the
suite's one CCF; it went through `drvarma.plots.plot_ccf` before. The numbers
are still drvarma's `ccf` and `qccf`, with the same swap of the arguments for
the opposite lag-sign convention: the figure is identical (title, P, bars and
ticks checked at monthly, quarterly and annual frequency). The `plot_ccf`
tool also writes it in SVG and PDF, the high definition the C draws in EPS,
and names the three paths (the PNG's stays last).

**No personal paths in what ships.** Thirty test files of the 0.2.7 sdist
named folders of the author's machine. The C repositories they read (drtran,
atws, atsw-gui) are found next to this one, or under `ATSW_SRC`
(`tests/_rutas.py`); the private data come in `DRTRAN_SF_MEG` and
`ART_PASSTHROUGH_CSV`, with no default, and their tests skip without them.
`docs/BUGS.md` and the `scripts/` no longer name them either;
`tests/test_sin_rutas_personales.py` keeps them out. Nothing a user runs
changes.

## 0.2.7 — 2026-11-16

**The rescaling factor, by the suite's one rule (`fue.scale`; fue >= 0.1.22).**
From the scale study and the audit of the whole ladder (atsw-gui,
`docs/ESTUDIO-escala.md`). No estimate changes.

- **BUG-68: `check_scale` measures what the optimiser needs.** It took the
  median of |w|, which with d = 0 is the level: two log series at
  `refactor = 100` — the norm — were called "huge, regenerate with 0.1", and
  the same at `refactor = 1` passed. It is now `fue.scale.check_scale`: the
  spread of the stationary series (0.1 to 1000) and, with d = 0, its
  level-to-spread ratio, which no factor mends. `load_pre` also says when the
  files do not share a factor or a lambda (`pre.mixed_factors`).
- **BUG-69: Brajín's R² with any lambda.** `school.stationary_series` used
  y^lambda, not fue's (y^lambda − 1)/lambda: with lambda = ±0.5 the R² came out
  negative (−0.997 → −0.374 for 0.50 → 0.66).
- **BUG-70: mtram presents in each series' units.** The forecast's "s.e.(%)"
  was a percentage only at `refactor = 100` (0.0055 for 0.55 at factor 1, 54.6
  for 0.55 units in levels). With two series that do not share factor and
  lambda the gain is now also given in each series' units, saying what it is,
  next to the engine's figure (44.96 for an elasticity of 0.4496); and the
  dead-time check tests the weight in those units. The engine's tables stay
  as the C prints them.
- **The engine warns of files with different factors, as the C.** The cast
  raises a `RuntimeWarning` with the words of the C's `fuepre_warn_refactors`.

## 0.2.6 — 2026-10-15

**drvarma >= 0.2.0.** The line-search fix below reaches drtran through
`drvarma._qnewt` (drvarma BUG-0016), which is in drvarma 0.2.0: with the old
bound `>=0.1.3`, `pip install -U drtran` would keep 0.1.7 and not get it.

**BUG-57: the per-series Ljung-Box subtracts what the C subtracts.**
`npar_for_series` now counts the free phi_i and theta_i of the series' own
noise on the slot table. That is rule L1 of the C's `diag_npar_ser` (atsw-gui
PR #22, drvec BUG-42). It used to count the expanded `cast_us` orders plus
the weights of the links that feed the series. The line-search fix of the
same PR reaches drtran through `drvarma._qnewt` (drvarma BUG-0016).

**`mtram --help` and `--version` answer and exit** (drvarma BUG-0014). They
used to start the stdio server, so the command seemed to hang. Test:
`tests/test_cli_help.py`.

**BUG-54: the scale test no longer depends on the 16th digit.** Under
numpy 2 the well-scaled fit stops with termcode 3 instead of 1, at the same
optimum and the same iterate. Its scaled gradient is 1.4× the tolerance, and
only the last line search differs, by rounding noise. The test now pins that
the raw scale falls through to the step test (2) and the well-scaled fit
never does (1 or 3).


**Figures drawn by pyfug, the one graphics engine of the ladder.**
- `plot_residuals` is pyfug's fug -c figure. It is dated, with the observations
  lost in `timeout` and the residuals in fractions. It used to be assembled
  from pieces of `fue.plots`.
- `plot_forecast(fit, cast_spec, series, horizon)` is fuf's forecast graph
  (`pyfug.plot_forecast`) built from `build_forecast_result`. It used to draw
  the level and its band over the horizon. **API change**: it takes the fit,
  no longer level/lower/upper arrays.
- pyfug joins the `mcp` extra.

**BUG-53: reloading a case invalidates all its state.**
- `load_pre` clears the six dicts.
- The diagonal certificate carries the files it is of (path and content
  hash), so the LR in `estimate` never measures against a stale base. A
  certificate of other files is said to be such, not used.

**BUG-10: the level forecast's variance integrates each series with its full
operator.**
- Regular, seasonal and `ifadf`, from `cast.differencing_poly`, the source the
  mean already used. Before, a frequency factor was missed and the bands were
  far too narrow.
- Each series uses its own operator, not the first one's.

**BUG-52 (the port): the `.cns` accepts names.**
- `q[EA,EI]`, `omega[EP<-EI][k]`, `theta[EI][B^1]`, `theta_EI[B^1]` and
  `mu[EA]`, wherever positions were. Positional files still read.
- The guided mode writes names.
- The same `.cns` now means the same model whatever the order of the files or
  of the `.dag`'s lines. The C binary still reads positions.


**The CCF figure is GraphMaker's.** `plot_ccf` draws drvarma's CCF panel, now
GraphMaker's — the one Treadway approved and the C GUI draws (atsw-gui
lib/ccfplot): titled "input - output", Hosking's portmanteau below as P with
its degrees of freedom (GraphMaker: "P, so as not to confuse it with
Ljung-Box's Q"), dotted bands, a dashed vertical at lag 0, GraphMaker's lags
(7 a year, 15 a quarter, 12 a month). The names now reach drvarma in the order
of its (w1, w2), so the title is the right way round.

**The MA wall: one tolerance for both sides.** A stop with an MA inverse root
within 5e-5 of the unit circle is reported as on the wall, as in the C
(atsw-gui lib/lik MA_WALL_TOL). chekma already accepted up to 1 + 5e-5, so a
root at 1.000048 was reported and one at 0.99999999 was not, though both are
the same fact. The note now reads "within 5e-5 of the unit circle".

**Parity with the C: Shea's likelihood, and a stop on the MA wall said as
such.** `-l elf|shea|both` (and `fit(..., lik=)`) as in drtran C (atsw-gui
lib/lik): `shea` optimises Shea's exact likelihood (AS 242, drvarma's compiled
`marma_c`), `both` optimises elf and checks it against Shea at every point,
reported as `Shea check: N points; max |dlogL| = …, at the optimum …`. On the
canonical pair (ES_CPI_m10 ← WTI) the port and the C agree:
max ~5e-7 far from the optimum, ~1e-12 at it; `-0 -l shea` is still fue's
-767.4243. A fit that stops with MA inverse roots at modulus >= 1 is no longer
"CONVERGED": its status is `STOPPED AT THE MA INVERTIBILITY BOUNDARY` and the
note says `MA boundary: k of n inverse roots at modulus >= 1` (`Fit.ma_boundary`,
`Fit.ma_nroots`). Facts, no verdict, as in the C.

**Standard errors: when fdhess cannot be used, the BFGS Hessian, said**
(BUG-56). Until now a Hessian that was not positive definite gave NaN. It now
gives the BFGS Hessian of the search, as the C engines and drvarma do. A
neighbour the likelihood refuses marks a boundary optimum, which also falls
back. Every report ends with `Standard errors: <method>`, where the method is
`fdhess`, `bfgs (fdhess: <why>)`, or `none (…)` when the search did not move
and so built no BFGS Hessian.

**A cycle hands the SAME `.pre` files to sima, as a call.** When the network
identification finds a cycle, the system is simultaneous and mtram ends there.
mtram already said "route them to sima", but sima could not read a `.pre`,
so the hand-over was prose. sima-tseries (on drvarma 0.2's ladder) takes the
same files, and mtram now writes the exact call for the model to make:
`load_pre(name="…", paths_json='[…]')`. It does so in `identify_network`, in
the autonomous lane (`build_model`), and in `set_network`, which now returns
the refusal with the way on instead of raising. The framing is in the
instructions: the univariate models are the seed of the VARMA and the
yardstick it has to beat out of sample. Tested on m6, whose proposal is
cyclic (EP → EC → EA → EP); the six files load in sima and pass its gate.

## 0.2.5 — 2026-09-26

Sale sobre todo por el primer punto: la 0.2.4 publicada —la que instala atsw
1.5.0— no arranca `mtram` en Python 3.10 ni 3.11. Lleva también lo que estaba
sin publicar desde agosto (al final).

**`mtram` no arrancaba en Python 3.10 ni 3.11** (BUG-51). `mcp_server.py` usaba
una barra invertida dentro de la expresión de un f-string, sintaxis que sólo
acepta Python 3.12, y el paquete declara `>=3.10`: en 3.10 y 3.11 el servidor
caía al importarse con un `SyntaxError`. Encontrado instalando atsw 1.5.0 en frío
en contenedores. Una prueba nueva exige que todo el código compile con el Python
mínimo declarado, y falla también en 3.12.

**El test de la escalera completa, al día** (BUG-21). `test_end_to_end_passthrough`
—levels → art → fue → mtram— tenía 7 fallos, ninguno del puente. Su prueba de
que art no escribe `.pre` buscaba una subcadena y afirmaba una regla falsa (que
un `.inp` lleva los parámetros a cero): ahora comprueba lo que importa, que art
no deja ningún `.pre`. Y sus tripwires se movieron con la mejora de art 0.2 en
la identificación de WTI —el hundimiento de 2008 pasa de tres impulsos a un
escalón con dinámica, con los mismos 4 parámetros y ℓ +14.3—; la ganancia pasa
de 0.02692 a 0.02937. La aserción que sostiene el test, la identidad de la puerta
diagonal, no se movió: coinciden a 1.6e-7.

**`drtran[plots]` exige pyfug ≥ 2.0.1**: la 2.0.0 rompe con toda serie anual.

**Registrados, ABIERTOS** (del estudio de atsw, fase 3): BUG-2 sigue abierto en
el binario en C; BUG-52 (el `.cns` nombra por posición) y BUG-53 (`load_pre` deja
vivo el ℓ diagonal que usa el LR). Ver `docs/BUGS.md`.

### Lo que estaba sin publicar (2026-08-12)

**La muestra común de la puerta diagonal ignoraba `ifadf`.** `_muestra_comun`
contaba las observaciones perdidas por diferenciación como `d + D·s`, y un factor
de frecuencia consume observaciones igual que ∇: con `ifadf[3]=1` el operador
lleva un `(1+B²)` de grado 2 que nadie descontaba. La puerta pedía entonces a fue
que puntuara dos observaciones más de las que usa el ajuste conjunto, y los dos
lados dejaban de comparar los mismos datos.

Es **BUG-5 reabierto por otra puerta**: aquel se arregló para `D`, el motor ya
tenía `differencing_poly` —que sí incluye `ifadf`— y esta función no la usaba. La
lección de BUG-8 otra vez: comparar polinomios, no tuplas `(d, D)`. Ahora las
pérdidas se cuentan por el grado del polinomio.

Medido sobre el caso reportado (IPC_ES con f=3 estocástica frente a WTI con d=1),
que reproduce exactamente las cifras del informe:

```
antes   suma fue = -772.025418   diagonal = -764.493984   dif +7.53
ahora   suma fue = -765.017984   diagonal = -764.493984   dif +0.524
```

Cierra el 93 % del hueco, y el ajuste conjunto no se mueve porque sólo el lado
univariante se estaba puntuando sobre la ventana equivocada. El residuo no es de
muestra —los dos lados usan ya 213 observaciones— y el conjunto termina con
`termcode=3`, así que queda anotado con el `termcode 3` de `docs/BUGS.md`.

De paso, refutado el diagnóstico que traía el informe: `estimate` **sí**
auto-detecta operadores distintos y conmuta al cast de resta —`effective_embed`
en las líneas 108, 127 y 195 de `estimate.py`—, desde BUG-8.

8 tests nuevos, 4 de los cuales fallan contra el código previo.

## 0.2.4 — 2026-08-10

Corrige el silenciado de 0.2.3, que no silenciaba: el aviso de
`pydantic_settings` salta al CONSTRUIR FastMCP, no al importarlo, y el filtro
estaba alrededor del import. Ahora a nivel de módulo. Comprobado con -W always.

## 0.2.3 — 2026-08-10

Limpieza para una versión estable. Sin cambios en el motor ni en mtram.

- **Silenciado el aviso de `pydantic_settings` al arrancar mtram.** Sale de la
  interacción entre versiones de dependencias, no de este código, y no toca el
  protocolo; pero un servidor de stdio que escribe en stderr al arrancar puede
  leerse como un fallo. Acotado a ese aviso.

## 0.2.2 — 2026-08-10

Documentación. Sin cambios en el motor ni en mtram.

- **`docs/TOOLS.md`, generado de los docstrings** (`tools/gen_tools_md.py`): las
  **21** herramientas de mtram, que hasta ahora no tenían referencia ninguna. En
  un servidor MCP el docstring es lo que lee el modelo, así que documento e
  instrucción son el mismo texto por construcción.
- Los enlaces de la tabla de documentación del README pasan a absolutos: los
  relativos se rompen en cuanto el README sale del repositorio, que es lo que
  hace en PyPI.

## 0.2.1 — 2026-08-10

Corrige el EMPAQUETADO de 0.2.0, no el código: el motor y mtram son los mismos.
Aquella llevaba `recursive-include docs *.md`, así que el sdist repartía los diez
documentos de `docs/` incluidos dos que son BITÁCORAS DE TRABAJO y no
documentación: el plan de documentación, que trata de decisiones pendientes, y
el banco pass-through × MEG, que es un experimento sobre investigación aún no
publicada y apunta a ficheros que no están en ningún repositorio. Nada
comprometido, pero tampoco cosas que repartir.

- El `MANIFEST.in` lista los documentos uno a uno Y excluye explícitamente esos
  dos. Las dos cosas hacen falta: `include` sólo añade --nunca quita-- y el
  `SOURCES.txt` del `egg-info` anterior arrastra lo que se incluyó alguna vez.
- Cualificadas dos referencias que cruzan de repositorio y quedaban colgando
  para quien lea la copia distribuida: `drvarma/docs/DESIGN_MCP.md` en
  ARCHITECTURE_MCP y `drtran/docs/OPTIMIZER_STOPPING_STUDY.md` --el repo del
  C-- en BUGS.
- El README dice cuáles viajan y cuáles viven sólo en el repositorio.

Viajan: SCHOOL_PRACTICE_STUDY, DECISION_NODES, LADDER_AS_OPTIMISATION,
ARCHITECTURE_MCP, PORTE, BUGS y LEVEL_TRANSFER_PLAN.

## 0.2.0 — 2026-08-09

La versión de **BUG-8**: el cast relacionaba series diferenciadas cada una por
SU propio operador, y el modelo dice que la transferencia relaciona los NIVELES
con la diferenciación en el ruido. Cuando los dos operadores coincidían daba lo
mismo —∇ conmuta con ν(B)— y cuando no, lo que se ajustaba no era ν sino **ν·Δ**,
con la ganancia equivocada por **Δ(1)**.

- **El despacho.** `Δ = op_salida / op_entrada` se calcula antes de estimar
  comparando los dos POLINOMIOS, no el par (d, D): así el ∇∇₄ de la escuela
  —`d=2, ifadf=[0,1,1]`— se reconoce como el mismo operador que `d=1, D=1`.
  Si Δ = 1 corre el cast empotrado exactamente como antes; si no, corre el de
  RESTA, que es el único con sitio para un segundo vector, alimentado con la
  entrada re-diferenciada por el operador de la SALIDA.
  **Los casos emparejados no se mueven ni un bit**: todo el legacy, m6 y la red.
- **Medido.** Un banco sintético de tres brazos establece la ley
  `ν̂(1) = ν(1)·Δ(1)`: con exceso en frecuencia cero Δ(1)=0 y la ganancia se
  ANIQUILA; con exceso sólo estacional Δ(1)=s y se MULTIPLICA —doce veces en un
  mensual—. Las frecuencias estacionales **no** están exentas.
- **Contra el oráculo.** Los tres casos mixtos del pass-through pasan del 41-53 %
  de discrepancia con TASTE al **0.24-1.01 %**, la banda en la que estaban los
  emparejados. Cinco casos nuevos del banco SF_MEG, con el brazo Z validado.
- **La muestra previa se retropronostica** en vez de ponerse a cero. El cast de
  resta calculaba "la verosimilitud exacta de la serie equivocada"; ahora usa
  primero las observaciones reales que el recorte deja fuera y retropronostica
  el resto. FR pasa de 1.01 % a 0.13 % del oráculo, y su ω₁ de 2.3e-4 a 6.0e-6.
- **La previsión de la ruta de resta es la de TASTE**, no la del empotrado
  corregida: cada input previsto por su modelo, el ruido por su ARMA, unidos
  sobre los NIVELES. RMSE a un paso 6.6-20.0 % menor. Con ω=0 devuelve la
  previsión univariante EXACTA, y sobre un modelo emparejado coincide con la
  ruta homologada.
- **La ventana común** se infiere del `.pre`, que ya trae `nobs`, `start` y
  `freq`. Dos series pueden acabar la misma fecha —alineamiento correcto— y una
  tener más historia: el cast recorta, y el `.pre` de la larga deja de ser
  óptimo de la muestra que se ajusta. Ahora se avisa antes, no después.
- **mtram lo dice todo.** `estimate` anuncia cuándo se pidió el empotrado y
  corrió el de resta —y que las dos verosimilitudes no son comparables—,
  `check_operators` es herramienta nueva, y `forecast` dice por qué ruta salió.
- **La documentación viaja en el sdist** (`MANIFEST.in`), así que es alcanzable
  sin depender de que el repositorio lo sea.

Portado al C y rehomologado: batería del C 304 PASS 0 FAIL con las
verosimilitudes canónicas de m6 intactas, homologación C↔Python 12, batería
Python 404.

## 0.1.1 — 2026-08-08

La versión de la CONSISTENCIA con art. El analista llega a mtram desde art, y
se encontraba con otro formato, otros instrumentos y medio panel de diagnosis.

- **El modelo se presenta en las DOS ECUACIONES de art**, con el error típico
  DEBAJO de cada coeficiente, y lo dibuja el renderizador de art —no una copia—
  sobre `drtran.fitted_model`. La ecuación (2), la del RUIDO, no existía en
  mtram: se estima aquí, se mueve aquí, y no aparecía por ninguna parte.
  El renderizador se comprueba a sí mismo, porque ω(B) = ω₀ − ω₁B y lo que se
  IMPRIME en el retardo k≥1 es −ω_k: la suma de lo impreso debe ser la ganancia.
- **¿Es INFLUYENTE la transferencia?** Comparando contra el escalón diagonal
  —que ya está estimado y lleva el mismo modelo sin transferencia— qué
  parámetros del ruido y qué deterministas mueve, en errores típicos. Es el
  traspaso que la escuela anota al cerrar un caso.
- **Las tres cifras de Brajín**, no una: reducción de varianza, desviación
  típica residual *pasando de* la univariante a la de transferencia, y el R²
  (A.28) igual. El R² va sobre la serie ESTACIONARIA, que es lo que lo hace
  utilizable y comparable entre los dos ajustes.
- **La diagnosis en el formato de art**: ruido blanco, normalidad (JB),
  asimetría y curtosis, y residuos extremos. Sin duplicar `calibrate`, que
  contesta mejor la pregunta de los anómalos. Y el veredicto no se traga una
  normalidad que falla.
- **Los gráficos vienen DENTRO de la respuesta**, como en art, e `identify_link`
  trae su CCF consigo: el nodo N1 se decide mirándola.
- **BUG-4 — corregido.** `identify_link` se declaraba `-> str` devolviendo una
  lista, y FastMCP rechazaba la respuesta: el tool funcionaba sólo cuando el
  gráfico fallaba. Con él, no. La batería de 349 pasaba igual porque todos los
  tests llamaban a la función, no al tool registrado. Dos guardas nuevas, las
  dos verificadas reintroduciendo el defecto.
- **BUG-1 — cerrado en el Python y en el C.** La estacionariedad AR se lee de
  las RAÍCES vía `chekma`. Verificarlo corrigió la ficha: en el camino por
  defecto esa guarda nunca se ejecutaba, así que el daño era del PUERTO.
  Rehomologado: 48 ejecuciones idénticas.
- **BUG-3 — corregido.** `write_pre` escribía ficheros que no eran `.pre`.
  Ahora `write_inp` escribe `.inp`: lo que sale de aquí es un punto de partida,
  no un óptimo, y sólo el programa que estimó puede afirmar lo segundo.
- Los niveles 1, 2 y 3 del estudio de las tesis, completos.
- `docs/LADDER_AS_OPTIMISATION.md`: la escalera como algoritmo de optimización,
  qué garantiza cada fichero, y dónde se rompe la analogía.

Batería: 351 passed.

## 0.1.0 — 2026-07

Primera publicación: el puerto de drtran a Python y mtram, su servidor MCP.
