# Defects found in use

> **Numeración compartida.** `BUG-1` a `BUG-13` viven aquí. `BUG-14` y `BUG-15`
> son de `drvec` y están en `drvec/docs/BUGS.md`: la serie es una sola para
> todo el conjunto —motor y cast compartidos— de modo que un número no signifique
> nunca dos cosas. `BUG-14` a `BUG-50` están en `drvec/docs/BUGS.md`; aquí
> siguen `BUG-51` en adelante.
>
> **Renumerados 2026-09-26:** los dos defectos que el estudio de atsw (fase 3,
> 2026-09-17) registró aquí como `BUG-17` y `BUG-18` son ahora **`BUG-52`** y
> **`BUG-53`**. Aquellos números ya los tenía `drvec` desde agosto, para otros
> defectos: se numeraron sin mirar la serie compartida.


Found while building climate → wheat-price transfer functions on annual data
(project *Joseph's Cycles*, 2026-08-06/07): five markets, samples of 45–81
observations, output = ARIMA(2,1,1) on log prices, input = a rainfall series in
levels. That workload is not the one the port was homologated on — the canonical
case is monthly, `refactor=100`, AR(1) — and it is what surfaced these.

Each entry says what it is, how it was found, and what it costs. The ones with a
number are defects; the rest are things to watch.

**Reviewed 2026-08-07**, with each claim re-verified rather than taken on
trust, and each defect assigned to a package — `drtran` (the library and the C
it ports) or `mtram` (the MCP layer). Verdicts are recorded in each entry
below. Two were confirmed as real, one is real but minor, one was closed by
policy, one has since been fixed a different and better way, and the
"unconfirmed" one turned out not to be a computation defect at all.

Reproductions are self-contained (they use the `.pre` files in the repo root):

```
python3 scripts/repro_ar2_phi1_bound.py
python3 scripts/repro_alineacion_por_indice.py
python3 scripts/repro_identify_link_output_schema.py
python3 scripts/repro_refactor1_relgrad.py
python3 scripts/repro_ccf_stop_grey_zone.py       # BUG-6; synthetic, needs no .pre
python3 scripts/repro_bug8_mixed_dD_vs_oracle.py # BUG-8; drives the TASTE oracle
```

`repro_chitest_divisor_offbyone.py` was deleted with BUG-7: it asserted an
identity that is not a requirement, so it would have kept the wrong argument
alive. The measurement that settles that question lives in
`tests/test_diagnose.py::test_adequacy_and_exogeneity_match_the_binary`, which
runs the C.


**BUG-4 was added 2026-08-08** from a different workload — monthly IPC_ES → WTI
passthrough, the canonical shape — and is an `mtram` defect, not a numerical
one: it blocked node N1 whenever the CCF was successfully drawn. Fixed the same
day, with the guard the suite was missing.

---

## BUG-1. The unit-circle guard is applied to every AR order — FIXED in both

> **Verdict 2026-08-07: CONFIRMED, and it is `drtran`'s (plus the C).** The
> decisive test is not that stationary AR(2)s are rejected — the report already
> showed that — but whether the guard is protecting against something. It is
> not. With the guard disabled, every stationary AR(2) with phi1 > 1 evaluates
> normally (`ifault=0`, finite logL, in BOTH casts), and a genuinely
> non-stationary point (phi1=2.10, phi2=-0.5.., |root|=0.78) is caught by `elf`
> **on its own**, returning `ifault=3`. So the engine already has the check it
> needs downstream; the 0.999 guard adds nothing for p=1 that is not already
> there, and for p>=2 it removes a legitimate region of the parameter space.
> Not a corner case: the excluded region is exactly the persistent cycles.
>
> **Fixed 2026-08-07 in the Python** (`cast.ar_is_stationary`, used by both
> casts). The guard is KEPT — rejecting before calling `elf` is cheaper than a
> likelihood evaluation and gives the line search a clean refusal — and only
> the region it rejects changed. It now does for the AR what `chekma` does for
> the MA three lines below it in the C.
>
> **It is wider than this report said: the guard was over-broad at p = 1 too,
> its own stated case.** With it disabled, every stationary AR(1) evaluates
> cleanly up to phi = 0.9999 (|root| = 1.0001, ifault 0); phi = 1 exactly
> returns ifault 2 and phi > 1 returns ifault 3. `elf` already rejects
> precisely the right set by itself, so 0.999 was discarding a live strip of
> stationary space *below* the true boundary. The corrected guard sits at the
> mathematical boundary, which is where `elf` sits.
>
> **Validated three ways, none of them numpy's word for it:**
>
> * the ANALYTIC modulus — for an AR(2) with complex roots the product of roots
>   is −1/phi2, so |z| = 1/sqrt(|phi2|). Agreement to 4e−16.
> * **Schur's stationarity triangle** (|phi2| < 1, phi2 + phi1 < 1,
>   phi2 − phi1 < 1) over ~3000 grid points, boundary excluded: identical
>   verdict at every one.
> * the ORACLE's convention. TASTE — no shared ancestor with this code — has a
>   roots library in `ROOT.PAS`: `zroots`/`laguer` (Laguerre) and `FACPOL`,
>   which factorises an operator and reports each root's real part, imaginary
>   part and MODULUS. It builds the polynomial as `a[1] = 1`, `a[i+1] = -c[i]`,
>   i.e. `1 - c_1 z - ... - c_p z^p` — exactly the convention used here, and the
>   same one `art._shrink_stationary` builds. Three independent
>   implementations, one convention.
>
> The full battery passes unchanged (339): nothing homologated against the C
> moved, because the canonical cases never sat near the barrier.
>
> **What remains is a decision, not a task.** The same one-line correction
> belongs in `tran_shootx.c:629`, and the machinery is already in that block —
> `chekma` builds the companion matrix and reads eigenvalue moduli, generic in
> the operator, and the C already reuses it for the delta(B) stability guard.
> Calling it on `phi` with `p` is the whole fix. It is Mauricio's source, so it
> is not ours to change unilaterally.
>
> ### Applied to the C (2026-08-07, `drtran` a4e5051) — and verifying it
> ### corrected two things this entry got wrong
>
> The fix itself went in as expected: `chekma(m, p, armax->phi, ...)` in place
> of the scalar test, with the work vectors made dynamic (`chekma` indexes
> 1..m*p, and `wr[4*MAX_SER]` = `wr[32]` is short as soon as m·max(p,q) > 32 —
> reachable with a seasonal model and few series. That bound already applied to
> the MA call; leaving it and adding a second consumer would have been worse).
>
> **1. In the DEFAULT path that guard never ran.** The embedded cast
> (`embed_varma`, the default since `ad8eac3`) returns at line 543, before
> block 12. Its own check, lines 521-528, calls `chekma` on the MA only: in the
> default path the AR was not checked at all. The broken guard lived only in
> the `-S` (subtraction) path.
>
> **2. So the damage described above was NOT inherited from the C — it is the
> PORT's.** `drtran-python` copied the guard into BOTH of its casts, the
> embedded one included, where the C never had it. The pinning at 0.998998 with
> t = 1.04e+06 was measured in the Python, and that is where it lived.
>
> This entry's original heading — "a C bug, inherited" — was therefore wrong in
> both halves: the bug was reachable in the C only under `-S`, and the port
> added its own.
>
> **Verification.** That the C fix does something, on the path that runs it: an
> AR(2) pinned at phi1 = 1.6, phi2 = −0.8 (|roots| = 1.118, stationary), with
> `-S` — before, `ifault = 1 (estimates not reliable)`, logL = 0.000000; after,
> logL = −832.259422. And re-homologation over 8 outputs × 3 (b, r, s) × both
> casts: **48 runs, byte-identical output**. The canonical cases never sat near
> the barrier, which is why nothing moves.

**Symptom.** `estimate` and `identify_network` return `ifault=1` ("the likelihood
could not be evaluated") with no further diagnosis, for a model fue estimates
without complaint.

**Cause.** `cast.py:286` and `embed.py:224` carry, identically:

```python
if ps[i] >= 1 and abs(phis[i][0]) >= 0.999:
    return None, None, None, None, None, 1
```

and so does the original, `tran_shootx.c:629`:

```c
if (p_ord[i] >= 1 && fabs(phi[i][1]) >= 0.999) { *ifaultx = 1; goto cleanup; }
```

The comment states the intent — *an AR(1) pinned to the unit circle* — and for
p = 1 the test is right: there `phi[0]` **is** the root. But the condition is
`ps[i] >= 1`, i.e. every order. In an AR(2), `phi[0]` is not a root: the
stationary region is the triangle |phi2| < 1, phi2 + phi1 < 1, phi2 − phi1 < 1,
in which **phi1 reaches 2**. Every AR(2) with complex roots and phi1 > 1 is
stationary and is rejected.

**Evidence** (`scripts/repro_ar2_phi1_bound.py`, both casts):

| phi1 | phi2 | \|roots in B\| | stationary | ifault diag | ifault emb |
|---|---|---|---|---|---|
| 0.3000 | 0.0000 | 3.333 | yes | 0 | 0 |
| 0.9500 | −0.5200 | 1.387 | yes | 0 | 0 |
| 0.9900 | −0.5200 | 1.387 | yes | 0 | 0 |
| 1.0020 | −0.5425 | 1.358 | yes | **1** | **1** |
| 1.0354 | −0.5184 | 1.389 | yes | **1** | **1** |
| 1.6000 | −0.8000 | 1.118 | yes | **1** | **1** |

**Why it is worse than an `ifault`.** When the starting point sits *below* 0.999
nothing fails. `estimate.py` returns 1.0 ("does not improve") at every rejected
point, so the line search never crosses the barrier and the optimiser **pins**
against it. On a real case — London wheat prices, 1816–1896, n=81 — seeding
phi1 = 0.90 gives

```
phi_1[B^1]   0.998998   s.e. 1e-06   t = 1.04e+06
```

against a true maximum of 1.0354 (fue, univariate). A publishable-looking
estimate, pressed against an invisible wall, whose only tell is an absurd
t-statistic. The distortion is not random: it excludes exactly the **persistent
cycles**, which is what this class of study is about. Two of five markets in that
study (London era B, period 8.2 y; Strasbourg era B with the 1847 intervention,
7.6 y) could not be tested at all.

**Note the asymmetry.** Three lines below, in the same block, the MA *is* checked
properly, by roots, with `chekma` — which builds the companion matrix and looks
at eigenvalue moduli, and is generic in the operator. The right machinery is
already next door.

**Fix.** Check AR stationarity by the **roots** of the polynomial (the same
companion-matrix route as `chekma`, or a reflection-coefficient parametrisation,
Monahan 1984), and keep the `phi[0]` guard only when `ps[i] == 1`. It should be
fixed in the C as well.

---

## BUG-2. The series were paired by INDEX, not by date, silently — FIXED in the port, **STILL OPEN IN THE C BINARY**

> **Reabierto a medias 2026-09-17** (fase 3 del estudio de atsw). El arreglo de
> 2026-08-08 es de la LIBRERÍA en Python (`cast.check_alignment`) y de la
> puerta. **El binario en C nunca se tocó**, y sigue cruzando series con
> calendarios distintos sin una palabra.
>
> Medido sobre el m6, copiando `M6_EU.pre` con su fecha de inicio cambiada de
> `3 1976` a `3 1990` — catorce años — y cruzándola con `M6_EP.pre`:
>
> ```
> drtran M6_EP.pre M6_EU.pre            ->  0,  Log-likelihood = -626.801209
> drtran M6_EP.pre M6_EU_desfasada.pre  ->  0,  Log-likelihood = -658.217748
> ```
>
> Los mismos datos, 31,4 unidades de verosimilitud de diferencia, salida 0 en
> los dos y **ni un aviso**. Y el informe imprime `Start: 3 1976` —la fecha de
> la SALIDA— que es precisamente lo que tapa el desajuste: mirando el `.out` no
> hay forma de verlo.
>
> La premisa está declarada en el propio C y no se comprueba:
> `drtran.c:368-375` («ambas series arrancan en la misma fecha, así que alinear
> por el final las alinea en el calendario»). El arreglo es el mismo que el del
> puerto, en `read_network`/`main` antes de construir el cast: misma frecuencia
> y misma fecha final, o error con las dos fechas en el mensaje.
>
> Mientras esto siga así, el arreglo protege a quien entra por mtram y no a
> quien corre el binario — que es el camino del m6 y de todo lo documentado en
> `drtran/docs/`.

> **Verdict 2026-08-07: CONFIRMED, and it belongs to BOTH.** The dates are
> available — `spec.ts.start`, `.freq`, `.nobs` are all read from the `.pre`
> and sit unused. `cast.py:252` states the premise in a comment ("the last
> observation is the same date") and never checks it: that half is `drtran`'s,
> and a library may be mute about advice without being mute about accepting
> incompatible input. `mcp_server.load_pre` is the declared GATE and prints a
> summary with no dates in it: that half is `mtram`'s. The two fixes differ —
> the library should refuse, the gate should show the window.
>
> `tests/test_end_to_end_passthrough.py` now checks the premise holds on the
> pair that the real art -> fue -> mtram pipeline produces.
>
> **FIXED 2026-08-08.** Re-verified first: the reproduction still gave results
> identical to the last decimal with the input declared 50 years later, so the
> date really took no part in the computation.
>
> * **`drtran`**: `cast.check_alignment`, called from `build_cast_spec`, now
>   verifies the premise where it is stated — same frequency, same END date —
>   and refuses with a message that says which series ends when. All nine
>   canonical cases share 01/2002-12/2019 at freq 12, so nothing homologated
>   moves.
> * **`mtram`**: the gate's summary prints the WINDOW, not just a count —
>   `216 obs, 01/2002 - 12/2019, freq 12`. Before, an analyst could not see the
>   mismatch even in principle.
>
> **It refuses rather than trims, and that is deliberate.** Intersecting the
> calendars is probably what an analyst wants, but it changes which
> observations the model is fitted on, and that decision belongs upstream —
> rebuild the `.pre` in `art` over the window you mean. Guessing it here would
> replace a silent wrong answer with a quiet different one. If the trim is
> wanted as a feature, it should be asked for explicitly.

**Symptom.** None. That is the problem: two series that do not share a single
period can be crossed and the fit goes through without a word.

**Cause.** Each `.pre` declares its start date and fue reads it (`spec.ts.start`),
but nothing compares it across series:

* `pre.load_pre` reads each file on its own and never looks at another's `start`;
* `mcp_server.load_pre` walks the list checking only that the file exists and
  calling `check_scale`. It compares neither `start`, nor `freq`, nor even
  `nobs`, and its summary prints `(N obs, freq F)` — **the date appears nowhere**;
* `cast.py:252` aligns "at the END (the last observation is the same date)" and
  trims to the shortest. That comment describes the case it was written for —
  different d/D over the *same* window — but nothing checks the premise when the
  windows are different stretches of calendar.

**Evidence** (`scripts/repro_alineacion_por_indice.py`). The same pair is
identified twice, changing only the declared start date of the input:

```
--- input declared at (2002, 1)   (output at (2002, 1); years in common: yes)
    band  : 0.136399  => n = (2/band)^2 = 215
    r(0..4): [0.492301  0.309836  0.024815  0.027188 -0.107454]
    (b,r,s): (0, 0, 1)      Q exog: 18.296880 (p=0.788374)

--- input declared at (2052, 1)   (output at (2002, 1); years in common: NONE)
    band  : 0.136399  => n = (2/band)^2 = 215
    r(0..4): [0.492301  0.309836  0.024815  0.027188 -0.107454]
    (b,r,s): (0, 0, 1)      Q exog: 18.296880 (p=0.788374)
```

Identical to the last decimal, with **no overlapping period at all** in the
second: the date takes no part in the computation.

**How it showed up in real use.** Loading a price series for 1700–1896 (197 obs)
against rainfall for 1766–2024 (259 obs), the identification reported a band of
0.1429 = 2/sqrt(196) — so it had used 196 pairs, when the real overlap
(1766–1896) is 131 observations. It was pairing the 1700 price with the 1766
rainfall, 66 years out, and proposed `b=18` in earnest. The only thing that gave
it away was that 2/sqrt(n) did not match the overlap.

**Fix.** Intersect by date when the case is built — or, at a minimum, refuse the
load when `start`/`freq`/`nobs` are not compatible. And print the date range in
`mcp_server.load_pre`'s summary, which today gives only a count.

---

## BUG-3. `write_pre` wrote files that are not `.pre` files (mtram's) — FIXED

**Found 2026-08-07; fixed the same day.** `write_pre` is now `write_inp`, at
all three levels — `drtran.pre.write_inp`, the CLI's `-W`, and mtram's tool —
and `next_pre_path` is `next_inp_path`, emitting `NAME.1.inp`. Nothing about
the CONTENT changed: the file was always a legitimate starting point, and it is
the extension that was making a claim the content could not support.
`tests/test_write_inp.py` pins the invariant in the direction that matters —
it asserts the written file DOES move when fue re-estimates it, so that if it
ever stops moving someone has to come back and ask why.

Found while checking a claim of mine that turned out to be
backwards. I had recorded the `.inp -> .pre` step as a "gap in the ladder"
because no MCP tool performs it. It is not a gap. The extensions carry the
division of labour, and each is a different claim:

| file | claim |
|---|---|
| `.inp` | a SPECIFICATION. art writes one, every parameter at `0.000000` |
| `.out` | the full record of an estimation and its diagnosis |
| `.pre` | the same `.inp` with the estimates as new initial values — **an optimum, in re-runnable form** |

That last one is what makes the ladder climbable: each rung's output is the
next rung's input *in the same format*, so a model can be edited and re-run
toward a better one. An MCP must not write a `.pre`, because a `.pre` asserts
that an estimation ran and converged here, and the file carries no mark of who
wrote it — a fabricated one is indistinguishable downstream from a genuine one.

**The invariant is testable.** Run fue on a `.pre` and the numbers must not
move.

**Symptom (before the fix).** `write_pre` emitted `<name>.1.pre`, and those
files fail the invariant:

| file | max abs change after re-running fue |
|---|---|
| `.pre` written by fue | **0.000000** |
| the same block written by drtran | **13.109261** |

**Cause.** What it writes is the univariate block as re-estimated BESIDE a
transfer. Those values are optimal for the joint model and, necessarily,
not for the univariate one. The docstring says so plainly — *"NOT a better
starting point — they are optimal WITH the transfer, so on the diagonal they
evaluate worse"* — but that honesty lives in the tool's reply, not in the
file. Once the file exists the warning is gone and the extension speaks for it.

**Why nothing catches it.** The diagonal gate prints ✅ on these files, with
the same likelihoods as the genuine ones (−1744.135582 in both). That is not a
flaw in the gate: `load_pre` re-estimates each series with fue on the way in,
so the non-optimal values are silently replaced by the univariate optimum
before anything is compared. The gate tests the CROSSING, exactly as
documented.

Two consequences follow. Nothing in the suite distinguishes a real `.pre` from
a file that merely has the extension. And the round trip loses the very thing
`write_pre` existed to carry: reload its output into mtram and the jointly
re-estimated values are discarded. (Still true of `write_inp`, and now
harmless — re-estimating a specification is the right thing to do with one.)

**Fix, applied.** Write `.inp`. What is held is a STARTING POINT, not an
optimum, and the format for a starting point is `.inp`. Still open as design:
if mtram later needs to persist a MULTIVARIATE case — the network, the links,
the constraints — that too should be its own `.inp`-analogue. The `.pre` is the
contract between univariate optima and must not carry multivariate content.

### The rule this follows from, and what it settles

**A `.pre` is immutable: touch it and it becomes an `.inp` again.** Editing a
specification unmakes the claim that these values are its optimum, so the file
drops back to being a proposal. The ladder is then a fixed-point iteration,
and each extension marks which half of the cycle you are in:

```
.inp  ──(fue estimates)──▶  .pre  ──(analyst edits)──▶  .inp  ──▶ …
```

Two consequences, both measured on the passthrough pipeline:

**drtran should accept `.inp`, and already does.** Same format, and
`mcp_server.load_pre` re-estimates each series with fue on the way in, so the
stored values are seeds and nothing more. Fed art's `.inp` with every parameter
at zero, the gate reaches the same likelihoods as with fue's `.pre`
(−1744.135582 both ways) and closes the same way. This also sharpens the
ladder's contract: mtram needs a SPECIFICATION and estimates the univariate
optima itself — the `.pre` is welcome for its seeds, not required. An edited
`.pre`, which by the rule is an `.inp`, can be handed straight back.

**drtran should NOT produce univariate `.pre` files.** Not because it cannot:
off a DIAGONAL fit it legitimately could, since the likelihood factorises and
the joint blocks are the univariate optima exactly — measured, max|difference|
against fue's own file is 0.00000000. But that file already exists and is
identical, so writing it adds no information and a second place for the two to
drift. Off a fit WITH a transfer the blocks are optimal for the joint model and
therefore not for the univariate one, which is BUG-3 itself. Between redundant
and false there is no third case where it would earn its keep.

---

## BUG-4. `identify_link` declared `-> str` while returning a list — FIXED

Found 2026-08-08 on a different workload from the rest of this file: monthly
IPC_ES (INE, 2002-01…2019-12, n=216) as output, WTI as input — the canonical
passthrough shape, `refactor=100`, AR(1) both sides. It is not a numerical
defect; it is `mtram`'s, and it blocks node N1 outright.

```python
def identify_link(name: str, input_index: int = 1, band: str = "constant",
                  ident_pre: str = "") -> str:
    ...
    return _con_figura("\n".join(txt), grafico)
```

`_con_figura` returns the plain string only when there is **no** figure; with
one it returns `[TextContent(...), ImageContent(...)]` — which is the whole
point of the call, as the comment three lines above it says: *"EL GRÁFICO VA CON
LOS NÚMEROS, no en otra llamada"*. FastMCP builds the structured-output schema
from the return annotation, so the declared contract is

```
identify_link -> {'properties': {'result': {'type': 'string'}}, 'required': ['result'], ...}
```

and the list is rejected before it reaches the caller:

```
Error executing tool identify_link: 1 validation error for identify_linkOutput
result
  Input should be a valid string [type=string_type, input_value=[TextContent(...)]]
```

**The failure is conditional in the worst possible direction: the tool works
only when `plot_ccf` raises**, because that is the branch that returns a string.
When everything goes right, the call fails. And N1 — the (b, r, s) decision — is
precisely the node the analyst is supposed to take by *looking* at the CCF, so
in practice no transfer model can be identified through mtram at all.

The two sibling tools already show the shape of the answer: `plot_ccf` and
`plot_impulse_response` are annotated `-> list` and get `outputSchema: None`,
i.e. no structured validation, which is why the same content passes through them
untouched. `identify_link` is the only tool in the module that calls
`_con_figura`, and the only one of the three that declares a schema.

> **FIXED 2026-08-08, same day, and it was mine.** The annotation was missed
> when `identify_link` was given its figure: the five `plot_*` tools were
> retyped `-> list` and this one was not, because it was not in that list.
>
> **The lesson is the guard, not the one-word fix.** The full battery — 349
> tests — passed while the tool was unusable, because every test calls the
> FUNCTION and the function was correct. Nothing exercised the registered tool,
> which is the only place the schema exists. Two tests now do:
> `test_every_tool_that_can_return_content_blocks_is_annotated_list` reads the
> annotations, and `test_the_tools_survive_a_round_trip_through_the_mcp_layer`
> goes through `mcp.call_tool`. Both were checked by reverting the annotation
> and confirming they FAIL — a guard that does not fail when the defect returns
> is decoration.

**Fix: annotate `-> list`.** One word, at `mcp_server.py:843`. Verified locally:
with the annotation changed, `outputSchema` becomes `None` and the call returns
normally, both with the figure and (PART 3) without it. The change was reverted
after checking — it is not applied in this tree.

Worth doing alongside: a guard so that a return-annotation of `str` on any tool
that can reach `_con_figura` is caught by the test suite rather than by an
analyst mid-identification. The defect is invisible to unit tests that call the
function directly, since the function itself behaves correctly — only the
registered tool's schema is wrong.

```
python3 scripts/repro_identify_link_output_schema.py
```

Self-contained: it uses the repo-root `ES_CPI_m10.1.pre` and `WTI_ar1.1.pre`,
prints the declared schemas of the three tools, the actual return type, the
failure through `mcp.call_tool`, and the inverted-branch check.

---

## BUG-52. El `.cns` nombra por POSICIÓN —y por DOS posiciones distintas— y ninguna de las dos está en un fichero: otro orden, otro modelo, sin un aviso — **FIXED 2026-10-02 in the port; OPEN in the C**

Encontrado 2026-09-17 en la fase 3 del estudio de atsw, subiendo un escalón de
la escalera a mano.

### Qué es

El `.dag` nombra las series por **nombre**:

```
EP <- EI   1 0 1
EP <- EC   1 0 2
```

El `.cns`, para las covarianzas de innovación, las nombra por **posición**:

```
q[5,2] = free
q[5,4] = free
q[3,2] = free
```

Y esa posición es el lugar que ocupa el `.pre` en la línea de órdenes. El
propio fichero lo sabe, y lo dice — en un **comentario**, que nadie parsea:

```
# ORDEN de series en la linea de comandos (para las posiciones q[i,j]):
#   1=EP  2=EI  3=EU  4=EC  5=EA  6=P
```

De modo que el `.cns` sólo significa algo junto a una invocación concreta, y
esa invocación no está en ningún fichero: en el m6 vive en un Markdown,
`drtran/docs/M6_TABLA4_BASELINE.md:318`. Y ahí escrita **no corre**, porque le
faltan las extensiones `.pre`.

### Reproducción

Mismo `.dag`, mismo `.cns`, los mismos seis `.pre`. Sólo cambian de sitio las
dos últimas series:

```sh
cd drtran/tests/data/m6

drtran M6_EP.pre M6_EI.pre M6_EU.pre M6_EC.pre M6_EA.pre M6_P.pre \
       -n m6_net.dag -c m6_net.cns -m bien

drtran M6_EP.pre M6_EI.pre M6_EU.pre M6_EC.pre M6_P.pre M6_EA.pre \
       -n m6_net.dag -c m6_net.cns -m permutado
```

Los dos salen con **0**. Los dos dicen `Constraints from m6_net.cns: 3` y
`Structural parameters: 67 (free: 55, fixed/shared: 12)`. Los dos resuelven
**la misma red**, porque el `.dag` va por nombre:

```
  EP <- EI   b=1, r=0, s=1        (idéntico en los dos)
  EP <- EC   b=1, r=0, s=2
  EI <- EU   b=1, r=0, s=3
  EU <- EC   b=2, r=0, s=1
```

Y son modelos distintos:

| | ℓ | q[3,2] | q[5,2] | q[5,4] |
|---|---|---|---|---|
| orden correcto | **−1697.613401** | 0.1326 * | −0.1085 | **−0.2020 \*** |
| permutado | **−1733.212791** | 0.1646 *** | 0.0159 | **+0.0117** |

35,6 unidades de verosimilitud. En el orden bueno, `q[5,4]` es la covarianza
EA·EC y sale **−0.202, significativa**; en el permutado la posición 5 es P, así
que es otra covarianza distinta, sale **+0.012 y no significativa**. Cambia el
signo y cambia la conclusión: un analista publicaría lo contrario.

### Y lo escribe el propio programa

No es un fichero que un usuario redactara mal. `drtran -g NAME` —el conductor
guiado de la escalera— **escribe los dos**, y escribe uno con nombres y el otro
con números:

```
$ drtran M6_EP.pre M6_EI.pre M6_EU.pre M6_EC.pre M6_EA.pre M6_P.pre -g guiado

$ cat guiado.dag
EC   <- P      5 0 0      # pico +0.387
EP   <- EA     5 0 0      # pico +0.377

$ cat guiado.cns
# Indices q[i,j] por orden en la linea de comandos:
#   1=EP 2=EI 3=EU 4=EC 5=EA 6=P
q[3,2] = free      # EI - EU : r(0) = +0.336
q[5,4] = free      # EC - EA : r(0) = -0.338
```

Fíjate en el comentario de cada línea: **`# EI - EU`**. El programa tiene los
nombres delante en el instante de escribir el fichero, y escribe el número,
dejando el nombre en un comentario. La información está; el formato no la
sostiene.

### Y son DOS índices posicionales, no uno

El de arriba es el orden de la línea de órdenes, que indexa `q[i,j]`,
`phi_i`, `theta_i`, `mu[i]`. Hay un segundo, independiente: **`omega{j}` y
`delta{j}` numeran por el ORDEN DE LAS LÍNEAS DEL `.dag`**
(`drtran.c:3120-3123`). Reordenar líneas reetiqueta las restricciones.

Medido con `m6_net_prod.cns`, que trae

```
omega1[1] = omega1[0] * theta_2[B^1]
```

—el numerador de la transferencia factorizado con la MA de su propia entrada,
la forma m6 de Mauricio— y las **mismas cuatro líneas** del `.dag` en otro
orden:

| | ℓ | libres | qué es `omega1` | a qué se liga |
|---|---|---|---|---|
| `.dag` original | **−1729.016382** | 53 | `EP <- EI` (s=1) | `theta_2` = MA de **EI** ✓ |
| líneas reordenadas | **−1733.043403** | 53 | `EP <- EC` (s=2) | `theta_2` = MA de **EI** ✗ |

En el segundo, la restricción factoriza la transferencia de **EC** con la media
móvil de **EI**. No significa nada, y se estima sin una palabra: salida 0,
idéntico recuento de parámetros, y la red impresa es la misma —porque la red
sí va por nombre—. Sólo cambia de sitio una línea.

### Impacto

Alto, y de la peor clase: no falla, acierta a medias. Un `.cns` reutilizado
—entre casos, entre revisiones, entre personas— aplica sus restricciones a
covarianzas distintas de las que su autor quiso, y todo lo que se ve es un
modelo que converge.

No lo atrapa ninguna de las puertas existentes. La diagonal compara el ajuste
conjunto con red vacía contra las univariantes por separado, y las covarianzas
liberadas no entran en esa comparación; el test del ciclo mira el `.dag`, que
aquí está bien.

Y es exactamente el mismo defecto que BUG-2 (*las series se emparejaban por
índice, no por fecha*), un piso más arriba: allí el índice era la observación,
aquí es la serie.

### Arreglo

Admitir nombres donde hoy sólo hay posiciones, que es lo que el `.dag` ya hace,
en los dos índices:

```
q[EA,EI] = free                       # en vez de q[5,2]
omega[EP<-EI][1] = omega[EP<-EI][0] * theta[EI][B^1]
```

o, más corto, dejando que el enlace se nombre por su par:

```
q[EA,EI] = free
omega_EP_EI[1] = omega_EP_EI[0] * theta_EI[B^1]
```

Aceptando las dos formas, los `.cns` existentes siguen valiendo. `series_index`
(`drtran.c:2629-2640`) ya resuelve un token a serie — es la función que el
`.dag` usa— así que el `.cns` sólo tiene que llamarla en vez de hacer `atoi`.

Ojo al hacerlo con la divergencia ya registrada: el C prueba `strtol` **antes**
que el nombre (`drtran.c:2629-2640`) y el puerto prueba el nombre primero
(`network.py:38-46`). Con nombres puramente numéricos eso resuelve cosas
distintas, y conviene cerrarlo en el mismo viaje.

El `.out` **sí** apunta el orden —`Output (Y): M6_EP.pre`, `Input (X1):
M6_EI.pre`…— así que un resultado ya dice a qué serie corresponde cada
posición. Pero el `.out` es el resultado, no la entrada: no se puede volver a
entrar por ahí, y el `.cns` sigue sin poder expresar la ligadura. Mientras las
covarianzas se nombren por posición, el `.cns` no es un fichero: es media
frase.

---

### Fixed in the port (2026-10-02)

Names are accepted wherever positions were, in both indices:
- `q[EA,EI]` (either order);
- `omega[EP<-EI][k]` and `delta[...]`, the link by its pair;
- `theta[EI][B^1]` or `theta_EI[B^1]`, and `phi` likewise;
- `mu[EA]`.

`slots.resolve_names` rewrites them to the positional slot names, so existing
`.cns` files still read. A name wins over a number, as the port's
`_series_index` resolves the `.dag`; that settles the divergence the entry
notes, on the port's side.

The guided mode (`write_guided`, `-g`) now writes `q[NAME,NAME]`.

Tests (`tests/test_bug52_cns_by_name.py`):
- the named file is the positional one;
- the report's two experiments: reordered files and reordered `.dag` lines.
  The constraints keep their meaning by name, and the positional file is what
  moves.

**The C** (`engines/drtran/src/drtran.c`, atsw-gui) still reads positions: it
should call `series_index` in `read_constraints` too.

## BUG-53. `load_pre` invalida la mitad del estado: el `logL` diagonal sobrevive a un cambio de series, y es la base del contraste LR — **FIXED 2026-10-02**

Encontrado 2026-09-17, en el inventario de estado de la fase 3 del estudio de
atsw.

### Qué es

mtram guarda su estado en seis diccionarios indexados por nombre de caso
(`mcp_server.py:267-272`). Al recargar un caso, `load_pre` limpia dos:

```python
_SPECS[name] = specs
_LINKS.pop(name, None)
_FITS.pop(name, None)
```
(`mcp_server.py:836-838`)

y deja vivos **`_TABLES`, `_DIAG` y `_DIAG_FIT`** — no hay ningún `.pop` de los
tres en el módulo.

`_DIAG[name]` es la verosimilitud del **escalón diagonal**: la que escribe la
puerta (`mcp_server.py:651`) y la que `estimate` usa para contrastar si la
transferencia se gana su sitio (`mcp_server.py:1806`). `_DIAG_FIT[name]` es el
ajuste diagonal completo, y de él cuelgan la reducción de varianza
(`:1825`), la previsión diagonal (`:1835`, `:2083`) y el orden de integración
(`:2280`).

De modo que si se recarga el mismo **nombre** de caso con series distintas —o
con los mismos `.pre` reeditados, que por el convenio ya son `.inp`— el
contraste «qué compró la transferencia» se calcula contra la base del caso
anterior.

### Por qué es peor que un valor que falta

El código ya prevé que `_DIAG` no esté, y entonces lo dice
(`mcp_server.py:1806-1810`):

> *(No hay verosimilitud diagonal guardada: se calculó con
> `load_pre(check=False)`. Vuelve a cargar con `check=True` para poder
> contrastar si la transferencia se gana su sitio.)*

Un valor ausente produce **ese aviso**. Un valor rancio produce **un número**,
con sus grados de libertad y su p, y nada que lo distinga de uno bueno.

### Impacto

Alto en una sesión larga, que es la sesión típica: se carga un caso, se
identifica, se prueba otra combinación de series bajo el mismo nombre, y el LR
de la segunda se mide contra la diagonal de la primera. El síntoma es un
contraste que sale demasiado bien o demasiado mal sin razón visible.

Es además el mismo motivo por el que la fase 3 concluye que el certificado de
la puerta diagonal tiene que **persistirse con la sesión** y no vivir en un
diccionario: es la premisa de todo lo que está encima del escalón, y hoy es lo
único que no se invalida cuando cambia lo de debajo.

### Arreglo

Invalidar los seis a la vez, que es lo que `load_pre` quiere decir:

```python
_SPECS[name] = specs
for d in (_LINKS, _FITS, _TABLES, _DIAG, _DIAG_FIT):
    d.pop(name, None)
```

Y, mejor, que el certificado diagonal lleve consigo **de qué series es**: la
lista ordenada de rutas con su hash, de modo que usarlo contra otra cosa sea
imposible en vez de improbable.

### Regresión que conviene dejar

Cargar un caso `X` con dos series, pasar la puerta, recargar `X` con otras dos,
y comprobar que el contraste LR o bien se recalcula o bien dice que no lo
tiene — pero nunca usa el anterior.

### Fixed (2026-10-02)

`load_pre` now clears all six dicts of the case, `_DIAG_OF` among them. The
diagonal certificate also carries the files it is of: their path and a SHA-1 of
their contents (`_huella_specs`).

`_diag_vigente(name)` gives the base only when it matches the files loaded
now. Every use goes through it: the LR in `estimate`, the variance reduction,
the diagonal forecast and the order of integration.

A stale certificate is now absent, and `estimate` says so ("es de OTROS
ficheros"). It is no longer a number. Tests:
`tests/test_bug53_load_pre_invalidates_all.py`:
- a reload with `check=False`;
- a `.pre` edited after the gate.

---

## To watch

### `check_scale`'s advice is right for lambda=0 and wrong for lambda=1 — FIXED

> **Verdict 2026-08-07: real, minor, `drtran`'s** (`pre.py:91`). Confirmed:
> the rule is `refactor < 10` and the message is unconditional, with no
> reference to `boxlam` anywhere in the function.
>
> **FIXED 2026-08-08 — and not by adding a `boxlam` branch.** The mechanism is
> the finite-difference step (~6e-6 absolute), so what matters is the size of
> the STATIONARY series the optimiser actually sees, after lambda, refactor and
> the differencing. `refactor` is only the lever. So that is what is measured,
> and the advice follows the data:
>
> | case | typical \|w\| | advice |
> |---|---|---|
> | canonical (λ=0, refactor=100) | 0.37 | none |
> | same, unscaled (refactor=1) | 0.0037 | refactor=100, **MULTIPLYING** |
> | levels, rainfall-like (λ=1, refactor=1) | 330 | refactor=0.001, **DIVIDING** |
>
> The old advice on that last row was "regenerate with refactor=100", which
> would have taken \|w\| from 330 to 33000 — a poor signal-to-step ratio
> traded for a different one. The band 0.01…100 comes from the measurement the
> docstring already carried: Δlog ~0.002 hangs, ~0.2 converges.

The rule is `refactor < 10` and the message always says *regenerate the .pre with
refactor=100*. For a log model with d=1 that is correct and it does solve the
problem: it puts the series in percent. For an **untransformed** series in levels
it is the wrong direction — rainfall at ~900 mm becomes ~90000. What such a
series needs is to be **divided**. The message should be conditioned on
`boxlam` and on the magnitude of the series.

Also: the consequence is worse than "the optimizer degrades" (the TODO's wording,
inherited from the C). At `refactor=1` the two casts can reach **contradictory
scientific conclusions** on the same data. On one of the study's links:

| | omega | t | theta |
|---|---|---|---|
| `embed=True`, refactor=1 | 0.001423 | 1.26 | 0.500 |
| `embed=False`, refactor=1 | 0.000070 | **3.87** | **1.000** (boundary) |
| either one, refactor=100 | — | **1.26** | 0.500 |

Both of the first two reported `CONVERGED (step)`. Fixing the scale makes both
converge by gradient and agree. Anyone who reads only the second line publishes a
significant effect that does not exist.

See `scripts/repro_refactor1_relgrad.py` and the TODO entry *The optimizer
degrades with `refactor=1`*.

### `CONVERGED (step)` is a generous label for termcode 2

> **Verdict 2026-08-07: will not be changed, and this is policy rather than
> disagreement.** The optimiser and its announcements are Mauricio's published,
> refereed work; the criteria and the wording stay as he wrote them unless
> something demonstrably better has been tested. See
> `drtran/docs/OPTIMIZER_STOPPING_STUDY.md` (the C repo), whose whole point
> was that the alternatives
> tried were not better.

`termcode 2` is the step-tolerance stop: the step collapsed while the gradient may
still be appreciable. The accompanying warning says exactly that and says it well,
but the status line leads with the word CONVERGED, which is an invitation to move
on. `STOPPED (steptol)` would read closer to the truth, and returning the gradient
norm would let the analyst judge instead of guess.

### `identify_link` hands over economically impossible lags with no joint test

> **Verdict 2026-08-07: addressed, differently and better, and it is
> `mtram`'s.** The entry asked for the k>=0 portmanteau to be reported at
> identification time. What shipped instead is the STOPPING RULE
> (`_before_you_choose`): the peak-to-band ratio, which was measured to
> separate cleanly — 1.0-1.5 on pure noise against 7.6-7.8 on a real transfer,
> no grey zone — where the portmanteau does not. On noise mtram now refuses to
> propose an order at all. Verified in `tests/test_bank_mtram.py`.
>
> **Superseded 2026-08-08 — the cure overshot. See BUG-6.** The "no grey zone"
> claim came from measuring only two points, a null and one large effect; the
> middle was never simulated. It is populated, and the rule discards transfers
> that exact ML finds at |t| > 4. The original complaint here was real and the
> fix was the right shape — a gate before the order is read — but its threshold
> is set in units of the 2-sigma band, so it demands 4 sigma. Both entries
> should move together: report the portmanteau AND lower the cut.

It takes "each significant weight as a free omega" from the contiguous block, so
an isolated noise spike at k=7, k=14 or k=18 becomes a formal proposal. With
n≈46 and ~40 lags scanned, two crossings are exactly what chance delivers. The
tool already computes the k>=0 portmanteau in `diagnose`; reporting it in
`identify_link` too would let the analyst see *there is no joint evidence of a
transfer* **before** being handed a `b=7` that looks like a finding.

### `plot_ccf`'s Q vs `identify_link`'s — NOT a defect, now LABELLED

> **Verdict 2026-08-07: NOT a computation defect. The suspicion pointed at
> something real and diagnosed it wrongly.** They are two different statistics
> that share a letter. The figure's label is drvarma's `qccf` — **Hosking's
> bivariate portmanteau on the stacked 2-variate series**, which aggregates all
> four entries of the cross-correlation matrix, the two autocorrelations
> included, at every lag. `identify_link`'s is `chi_test` over ONE side of ONE
> cross-correlation. 102.8 against 24.5 is the expected ratio, not a
> discrepancy.
>
> What IS a defect, and a small `mtram` one: both are printed as `Q(20) = ...`
> with nothing saying which is which. Same class of problem as the residual
> panel's degrees-of-freedom correction — one label, two meanings.
>
> **FIXED 2026-08-08.** `plot_ccf`'s reply now says, next to the figure, that
> the footer's Q is Hosking's bivariate portmanteau over the stacked series —
> all four entries of the cross-correlation matrix, the two autocorrelations
> included, at every lag — while the report gives `chi_test` over ONE side of
> ONE cross-correlation, and that 102.8 against 24.5 is the expected ratio
> rather than a discrepancy. The suspicion sat in this file for a year because
> nothing said which statistic was which.

The figure was labelled `Q(20) = 102.8` while `identify_link` reported
`Q(20) = 24.5` for k < 0 on the same link; from the plotted r(k) neither side
comes near 102.8 (roughly 28 for k >= 0). Either it is a different statistic or
the label is wrong. Not chased down — recorded as a suspicion, not a diagnosis.

---

## BUG-5. The gate compared DIFFERENT SAMPLES when the series differ in D — FIXED

Found 2026-08-08 on the monthly IPC → WTI passthrough, extending the ES case to
the other seven series of `IPC.xlsx` (2002-01…2019-12, n=216, freq=12,
`refactor=100`, λ=0). Three of them identify as SARIMA with `D=1`; the other
four stay at `D=0`. **`load_pre`'s diagonal gate passes for every D=0 series
and fails for every D=1 series, by the same amount.**

```
                sum of univariates   drtran diagonal      gap
IPC_FR             -723.131413        -681.788527     +41.342886
IPC_DE             -766.909798        -725.566912     +41.342886
EMU                -733.373133        -692.030246     +41.342887

CPI_USA            -779.700096        -779.700096      -7.44e-08
IPC_UK             -668.822105        -668.822106      -8.39e-07
IPC_CA             -801.308205        -801.308205      -2.56e-07
IPC_JP             -724.268981        -724.268981      -1.94e-07
IPC_ES             -767.435263        -767.435263      -1.75e-07
```

With a diagonal structure the exact likelihood FACTORISES, so the joint fit must
equal the sum of the separate ones. It does, to 1e-7, in all five D=0 cases —
and misses by 41.34 in all three D=1 cases. `mtram` correctly refuses to
continue ("no sigas"), so the defect **blocks** those three transfer models.

> **FIXED 2026-08-08, and the engine was never wrong.** The missing term is not
> a constant in the likelihood: **the two sides were scoring different data.**
>
> `cast.py:252` aligns the series at the END and trims to the shortest, which is
> correct for a joint fit — you cannot use observations of an input that have no
> counterpart in the output, and the oracle does the same (`TFEST.PAS:71` takes
> a single `nob` from the output and applies each model's differencing to it).
> But `fue` estimates each univariate on its own MAXIMAL sample. So with the
> output at D=1 the joint fit scored 203 observations of BOTH series while the
> sum scored 203 of the output and 215 of the input.
>
> **The gap is exactly the likelihood of the 12 input observations the joint fit
> discards.** WTI scores −760.032614 on 215 observations and −718.689727 on 203:
> a difference of **41.342887** against the observed **41.342886**. And the
> identity closes to **0.000000000** when both sides use the common sample —
> the output scores −26.234052, WTI −718.689727, and the joint fit
> −744.923779 = their exact sum.
>
> That is also why the gap was CONSTANT across three series sharing nothing: it
> never depended on the output. It depended on the INPUT, which was WTI in every
> case, and on the same 12 observations. Everything the report ruled out —
> sigma, the parameters, the data range, the Box-Cox Jacobian — was ruled out
> correctly, and for the right reason.
>
> **Fix: in the gate, not the engine.** `_diagonal_gate` now estimates each
> univariate on the COMMON stationary sample (`_muestra_comun`,
> `_en_muestra_comun`) before summing. Measured: the D=1 case goes from +41.34
> to −8.31e−08, and the D=0 control is unchanged at −1.74e−07. No closed form
> was needed and none was guessed — which the report was right to warn against.

### Reproduction

Build any of the three `.pre` files with `art` and load it against the WTI
input:

```python
confirm_and_estimate(inp_path=<series>.inp, output_path=<series>_b2.inp,
                     lam=0, d=1, D=1, p=1, q=0, Q=1, estimate_mu=False)
load_pre(name=..., paths="<series>_b2.pre,WTI_m10.pre")   # gap +41.342886
```

The D=0 controls are the same series with `D=0, n_harmonics=5, p=1, q=0,
estimate_mu=True` — they cross at 0.

### Impact

Blocking for any output with stochastic seasonality, which on this evidence is
the majority of European CPIs (3 of the 4 euro-area series tested). The gate
itself is working exactly as designed — it caught this before a single transfer
coefficient was reported, which is what it is for.

### Regression to keep

The identity to assert is not "the gap is small" but **"both sides score the same
sample"**. On the common stationary sample the sum must reproduce the diagonal
fit exactly: output −26.234052 + WTI −718.689727 = −744.923779, and the joint
diagonal returns −744.923779. Measured after the fix: D=1 case −8.31e−08, D=0
control unchanged at −1.74e−07.

The trigger is **any difference in `(d, D)` between series**, not `D=1`
specifically. It did not fire on the five D=0 pairs here only because both series
carried `d=1, D=0` and their `w` lengths matched exactly — so a regression that
only exercises equal-differencing pairs will not see it. Cover a mixed pair.

---

## BUG-6. The noise stop was calibrated in BAND units, so it demanded 4 sigma — FIXED

Found 2026-08-08 extending the IPC → WTI passthrough to eight countries. Two of
the five estimable links were STOPPED by this rule and both turned out to carry
a transfer that exact ML finds at better than 1e-4.

```
                peak/band   =>  sigma   identify_link      joint ML
IPC_UK <- WTI     1.85         3.70     "no propongo orden"  omega_0 = 0.005223
                                                             t = 4.02, LR p = 8.0e-05
IPC_JP <- WTI     1.44         2.88     "no propongo orden"  gain   = 0.009722
                                                             t = 4.36, LR p = 1.4e-04
```

Both models then PASSED `diagnose`'s adequacy test (UK p=0.092, JP p=0.745), so
the transfers the rule refused to identify are well specified.

> **Verdict 2026-08-08: REAL BUG, `mtram`'s, HIGH — and it is mine.** The
> mechanism is confirmed at `mcp_server.py:797-800`: `idt.threshold` is
> `2.0/sqrt(n)` (`identify.py:220`), so `_pico` is in units of 2 sigma and the
> cut at 2.0 demands **4 sigma**.
>
> **How the calibration went wrong.** I set that cut in the Tier-2 work from
> measurements — pure noise gave 1.0-1.5 bands, a real transfer 7.6-7.8 — and
> called it "no grey zone". The gap was an artefact of sampling only the two
> extremes: strong canonical signals and pure noise, with nothing in between.
> I never checked what 2.0 meant in sigma.
>
> Measured properly (200k draws, peak = max of K standard normals under H0):
>
> | K lags | median | p90 | p95 | p99 |
> |---|---|---|---|---|
> | 13 | 1.94σ | 2.65σ | 2.88σ | 3.36σ |
> | 25 | 2.21σ | 2.86σ | **3.08σ** | 3.54σ |
> | 40 | 2.38σ | 3.01σ | 3.22σ | 3.67σ |
>
> So with 25 lags a 5 % false-stop rate sits at 3.08σ = **1.54 bands**. The cut
> at 2.0 bands (4σ) is above even the p99 of the noise distribution — it was
> guaranteed to discard weak-but-real transfers, and did.
>
> **The fix is not just a number.** UK was stopped at 3.70σ, which a 5 % rule
> would pass; JP at 2.88σ, which it would still stop — and JP's transfer is
> real (t = 4.36, LR p = 1.4e-04, adequacy p = 0.745). A threshold calibrated
> to reject noise at 5 % still discards it.
>
> **FIXED 2026-08-08.** The peak is now measured in SIGMA and contrasted where
> it belongs. Under H0 the r(k) are ~N(0, 1/N) and independent, so the max of K
> of them satisfies `P(max < c) = (2*Phi(c) - 1)^K` — the critical value is
> exact, no table: **3.0829 sigma for K=25**, against 3.08 from 200k
> simulations. The p-value is reported on every call, always.
>
> **And the marginal band is named rather than settled**, which is the part
> that matters and the reason the threshold alone was not the answer:
>
> | case | peak | p | outcome |
> |---|---|---|---|
> | IPC_UK | 3.70σ | **0.0054** | now identified — was discarded |
> | IPC_JP | 2.88σ | **0.0948** | stopped, but announced as MARGINAL |
> | pure noise (seeds 3, 12) | 2.36σ, 2.28σ | 0.37, 0.43 | stopped, not marginal |
> | real transfer | 15.59σ | 0.0000 | identified |
>
> Above 5 % but below 20 %, the text says the CCF is a PRIOR instrument, that
> the exact likelihood is more powerful and has found transfers the CCF could
> not declare, and that the analyst should decide — `estimate` and the LR
> against the diagonal rung answer it in a minute. It ends with "what you must
> NOT do is conclude there is no relationship". Below 20 % it says plainly that
> the evidence is weak.
>
> That is the division David asked for: 5 % is the standard, and judging
> marginality is what an assistant is for.

### The defect

`mcp_server.py:735-741`:

```python
_pico = float(np.abs(_ccf[_lags >= 0]).max()) / float(idt.threshold)
...
if _pico < 2.0:
    parar = True
```

`idt.threshold` is the plotted band, **2/sqrt(N)** — already two standard
errors. So `_pico` is measured in units of 2 sigma, and the cut at 2.0 demands
the peak exceed **4 sigma** before an order may be read. The docstring's own
reference range makes the mis-scaling explicit:

| `_pico` | in sigma | two-sided p at a pre-specified lag | the comment calls it |
|---|---|---|---|
| 1.0 | 2.0 | 0.046 | noise |
| 1.5 | 3.0 | 0.0027 | noise |
| **1.85** | **3.70** | **0.00022** | noise (UK) |
| 2.0 | 4.0 | 6.3e-05 | the cut |
| 7.6 | 15.2 | ~0 | signal |

A peak at 3 sigma is not noise. The band exists to protect a SEARCH over ~25
lags, where a 2-sigma crossing is unremarkable — but the peak that fires this
rule sits at **k=0** in both cases, which is not a searched lag: it is where the
economics says to look, and where every other country in the batch put its
largest weight.

### Why the calibration missed it — MEASURED

The comment records exactly two measured points — `omega ~ 0` giving 1.0-1.5,
and a signal case giving 7.6-7.8 — and concludes "no hay zona gris". **The grey
zone was never simulated.** With only a null and one large effect there is
nothing between 1.5 and 7.6 to observe, so its emptiness is a property of the
design, not of the statistic.

`scripts/repro_ccf_stop_grey_zone.py` simulates the missing middle: one DGP
(`y = rho*x + noise`, both AR(1), N=215, 400 reps) swept across effect sizes.

```
   rho    peak/band   in sigma    |t| of omega    % STOPPED by the rule
   0.00       1.10       2.19           0.81              100.0
   0.05       1.11       2.21           1.02              100.0
   0.10       1.19       2.37           1.57               99.2
   0.15       1.30       2.60           2.18               97.2
   0.20       1.54       3.08           3.00               86.8   <-- real, stopped
   0.25       1.83       3.66           3.76               64.8   <-- real, stopped
   0.30       2.21       4.41           4.64               31.0   <-- real, stopped
   0.40       2.90       5.80           6.33                1.5
   0.60       4.37       8.74          10.93                0.0
   0.80       5.85      11.70          19.50                0.0
```

Two things to note. **The null row reproduces the original calibration** (1.10
against their 1.0-1.5), so the setups are comparable and the disagreement is
about the middle, not the method. And **the real cases land exactly where the
simulation puts them**: the UK's r(0)=0.2521 is the `rho=0.25` row — simulated
|t| = 3.76 against the 4.02 that exact ML actually returned, with the rule
stopping 65% of such draws.

The grey zone is not narrow. Between `rho` 0.20 and 0.30 the effect is
unambiguous to any test (|t| from 3.0 to 4.6, p < 1e-3) and the rule discards
between a third and seven eighths of the samples. The batch's own gains span a
factor of 6 (0.0052 to 0.0320), and the two smallest fell inside.

### Impact

False negatives on small-but-real transfers, delivered as a hard stop
(`parar = True`, "No propongo orden") rather than a warning. The analyst is told
the relationship cannot be seen; nothing suggests estimating anyway. In this
batch that would have discarded the two most interesting cases — the UK and
Japan are precisely where fuel taxation and the exchange rate predict a small
elasticity, which is the finding.

It also inverts the tool hierarchy. The CCF is an IDENTIFICATION device
computed from a prewhitening filter; the joint exact-ML estimate with its
Hessian standard error is the TEST. Letting the weaker instrument veto the
stronger one is backwards, and it is the opposite of the policy applied
elsewhere in this suite (`formal_tests` is explicitly told not to overrule
Shin-Fuller or the acf/pacf).

### Suggested fix

- **Re-express the criterion in sigma, not in bands**, and set the cut where it
  is meant to be. If the intent is "a 2-sigma peak among 25 lags is expected by
  chance", then apply a multiplicity correction to a SEARCHED maximum, and treat
  k=0 separately since it is pre-specified.
- **Downgrade the stop to a warning.** Say the CCF cannot pin down `b`, propose
  the contemporaneous form `b=0, r=0, s=0` as the falsifiable default, and let
  the joint estimate decide. That is what was done by hand here and it produced
  two adequate models.
- **Extend the calibration** across effect sizes, not just null vs large, before
  claiming there is no grey zone.

### Reproduction

`IPC.xlsx`, 2002-01…2019-12, n=216. Output `.pre` = harmonics + AR(1) + mu
(UK) or + step 04/2014 (JP); input = `WTI_m10.pre` (AR(1), no mean).

```python
identify_link(name=..., input_index=1)     # -> 1.85 / 1.44, "No propongo orden"
set_network(..., '[{"out":0,"inp":1,"b":0,"r":0,"s":0}]')   # UK
estimate(...)                               # -> t = 4.02 / 4.36
diagnose(...)                               # -> adequate, exogenous (UK)
```

Self-contained (no `.pre` files needed), and it is the one that settles the
calibration question rather than the anecdote:

```
python3 scripts/repro_ccf_stop_grey_zone.py     # exits 1 when the grey zone is found
```

### Related, and possibly the same root

For Japan `identify_link` printed "the input behaves as exogenous. OK" at
p=0.0596 with 3 significant lags at k<0, and after estimation `diagnose`
returned "*** FEEDBACK ... a one-input model is not valid" at p=0.0188 on the
same pair. The two are different statistics (pre-fit prewhitened vs post-fit
structural residuals), so they need not agree — but the user-facing VERDICT
flipped from OK to blocking, and the borderline pre-fit value was reported
without any hedge. Worth deciding whether the identification-stage exogeneity
check should warn in a band around its own critical value.

---

## BUG-7. `chi_test(first=1)`'s divisor — NOT A BUG. The code matches the C; the report's reading of `ChiTestC` does not carry to the k<0 branch

Found 2026-08-08 while auditing `diagnose.py` after the eight-country
passthrough batch. Small in magnitude, but it is a fidelity break in the one
place the docstring makes a point of, and it errs in the direction that hides
feedback.

> **Verdict 2026-08-08, CORRECTED: NOT A BUG. The code is right and I was
> wrong — I applied the change before homologating, and the binary rejected
> it.**
>
> Measured on the canonical case in the EMBEDDED cast, which is the homologated
> configuration:
>
> | divisors for lags 1..24 | Q(k<0) |
> |---|---|
> | 215 … 192 (this code) | **15.2377** |
> | 214 … 191 (the proposed fix) | 15.3118 |
> | **what the C prints** | **15.2377** |
>
> Bit-for-bit on the current code, and the transfer branch matches too
> (p = 0.196639 against the C's 0.1966). `tests/test_diagnose.py::
> test_adequacy_and_exogeneity_match_the_binary` runs the binary live and fails
> on the change.
>
> **Where the report's argument breaks.** Reading `ChiTestC` alone —
> 1-based, `corr[1]` contemporaneous, so lag k divides by `n−k` — is correct
> for that function in isolation. It does not carry to the k<0 branch, whose
> `corr1` the C builds with a different displacement, and the empirical result
> is what settles it.
>
> **And the identity I checked was my own invention, not a requirement.** The C
> uses `Q(k>0) = Q(all) − contemporaneous` on `corr2` for its own printout; the
> Python's transfer and exogeneity tests run on two DIFFERENT cross-correlation
> vectors (`cpos` and `cneg`), so nothing obliges `chi_test(r, n, 1)` and
> `chi_test(r, n, 0)` to relate on the same `r`. That the identity failed by
> 0.288 proves nothing.
>
> Reverted. The test now carries the measurement so the same argument does not
> get made twice.
>
> ~~Original verdict (wrong), kept for the record:~~ REAL BUG, LOW magnitude.
> Confirmed by direct evaluation (n=200, 11 lags):
>
> | branch | lag 1 divisor | should be | lag 10 divisor | should be |
> |---|---|---|---|---|
> | `first=0` (transfer) | — | — | 190 | 190 ✓ |
> | `first=1` (exogeneity) | **200** | 199 | **191** | 190 ✗ |
>
> And the identity the C satisfies fails: `Q(all) − contemporaneous` gives
> 57.004971 where `chi_test(first=1)` gives 56.716905, a discrepancy of
> **−0.288**.
>
> The divisor is one too LARGE, so every term is slightly too small and Q is
> understated — the error runs toward NOT rejecting, i.e. toward hiding
> feedback. That is the direction that matters here: a missed rejection sends
> the analyst on with a single-input transfer model when the system is
> simultaneous.
>
> Small in magnitude and unambiguous in cause. The `first=0` branch, which the
> transfer test uses, is correct.

### The defect

`diagnose.py:40-55`:

```python
idx = np.arange(first, len(r))
div = np.array([n - i + 1 for i in range(1, len(idx) + 1)], float)
return float(n * (n + 2) * np.sum(r[idx] ** 2 / div)), len(idx)
```

`i` restarts at 1 regardless of `first`, so the divisor tracks the position in
the sum rather than the lag:

| branch | used by | lag k gets divisor |
|---|---|---|
| `first=0` | the TRANSFER test | `n - k`     ← matches the C |
| `first=1` | the EXOGENEITY test | `n - k + 1` ← one lag late |

The C (`drvarma_v.04/src/diagnose.c:278-285`) is 1-based with `corr[1]` the
CONTEMPORANEOUS lag, so `nobs - i + 1` is `nobs - k` for lag k, on **both**
sides:

```c
for (i = 1; i <= lags; i++)
    chisqr += corr[i] * corr[i] / (nobs - i + 1);
```

And the C never recomputes the k>0 sum — it SUBTRACTS the contemporaneous term
(`diagnose.c:430-431`):

```c
Q(k>0) = ChiTestC(corr, lags+1, n) - corr[1]*corr[1]*(n+2)
```

That is an identity the Python must satisfy and does not. The docstring right
above the code is emphatic — *"**The divisor is n−i+1, not n−i** — changing it
moves Q just enough to stop matching the C"* — and the implementation then
gets it right for `first=0` and wrong for `first=1`.

### Impact

`Q_exog` is understated by about `1/(n-k)` per lag: **−0.4988 %** at n=215,
nlags=24. No verdict in the eight-country batch flips (Japan fails exogeneity at
p=0.0188 either way), so nothing published here is affected.

What makes it worth fixing anyway is the **direction**: a smaller Q means a
larger p, so the error makes the input look MORE exogenous than it is. The
exogeneity test is the one that decides whether a one-input transfer model is
admissible at all — an error that hides feedback is the expensive sign. And
`diagnose`'s verdict is a hard stop that redirects the analyst to `sima`, so it
should not be biased towards not stopping.

### Reproduction

```
python3 scripts/repro_chitest_divisor_offbyone.py     # exits 1 while the bug is live
```

Self-contained, no `.pre` needed. It checks the C's own identity and then
isolates the divisor from the lag-0 term by zeroing `r[0]`, after which the two
branches sum literally the same quantities and must agree exactly:

```
first=0 = 20.378027493
first=1 = 20.276384689
gap     = -0.101642804   (-0.4988 %)
```

### Fix

Key the divisor to the lag rather than to the position:

```python
div = np.array([n - k for k in idx], float)
```

which reduces to the C for both values of `first`. The regression to keep is the
identity, not a tolerance: with `r[0] = 0`, `chi_test(first=0)` and
`chi_test(first=1)` must return the same number bit for bit.

---

## BUG-8. The ORACLE disagrees by a factor of ~2 on every mixed-(d,D) transfer, and agrees to 1e-6 on every matched one — **FIXED** in Python (`7a183db`) and C (`drtran 655e255`)

Found 2026-08-08 extending the TASTE oracle to the eight-country IPC → WTI
batch. TASTE shares no code with this family and estimates by unconditional
sum-of-squares with backforecasting, not exact ML, so it is the only second
opinion available for the transfer itself.

Four new oracle cases were added (`Taste/oracle/cases/pt_{usa,ca,uk}_check.json`
plus `pt_{fr,de,emu}_check.json`). The split is clean and it is not gradual:

```
 case            output spec        TASTE w0    drtran w0   abs dif   REL dif
 cpi_wti_canon   ES  d=1 D=0 det    0.016400    0.016402    0.0e+00     0.01 %
 pt_usa_check    USA d=1 D=0 det    0.017160    0.017161    1.0e-06     0.01 %
 pt_uk_check     UK  d=1 D=0 det    0.005220    0.005223    3.0e-06     0.06 %
 pt_ca_check     CA  d=1 D=0 det    0.013380    0.013504    1.2e-04     0.9  %
 ---------------------------------------------------------------------------
 pt_fr_check     FR  d=1 D=1        0.009070    0.004282    4.8e-03   112    %
 pt_de_check     DE  d=1 D=1        0.011660    0.006906    4.8e-03    69    %
 pt_emu_check    EMU d=1 D=1        0.011880    0.006194    5.7e-03    92    %  FAILS
```

Every case where the output and the input carry the SAME differencing agrees to
between 1e-6 and 1.2e-4. Every case where the output carries an extra `∇_12`
disagrees by roughly a factor of two, with TASTE always the larger. Three for
three, in the same direction.

### Why this is not dismissable as "different estimators"

The estimator gap is already measured and documented: 1e-5 to 4e-3 depending on
the parameter, and the four matched cases sit inside it. A 69-112 % relative
disagreement is three orders of magnitude outside that band, and it appears
exactly and only when `(d, D)` differ between output and input — the same
configuration that produced BUG-5.

### It also explains an arithmetic impossibility in the results

Spain's gain is 0.0271 and the euro-area aggregate's is 0.0062, with France at
0.0067 and Germany at 0.0069. Spain is INSIDE the euro area with a weight near
10 %, so an aggregate four times smaller than one of its members, with the two
largest members also below it, does not add up. Substituting TASTE's numbers
(EMU 0.0119, FR 0.0091, DE 0.0117) does not close it completely but moves every
one of them in the direction that would.

### The harness hid two of the three — FIXED, `taste-port 16161c5`

`battery.py` compared with an ABSOLUTE tolerance (`tolerancia: 0.005`). For a
coefficient of order 0.005 that tolerance is 100 % of the value, so FR and DE
were reported **OK** at 112 % and 69 % relative error. FR missed the threshold
by twenty microns. Only EMU tripped, and only because it happened to exceed
5e-3 in absolute terms.

The criterion is now `tol = min(absolute, max(1e-4, 0.05·|expected|))` — the
case's declared absolute, but never looser than 5 % of the value. It can only
TIGHTEN, so nothing that failed can start passing. Verified across all fourteen
cases: eleven pass, including the four matched passthrough cases and all five
synthetic and forecast ones; the three that fail are FR, DE and EMU. They carry
`falla_conocido`, which reports them on every run without counting towards the
exit code — **and counts as a failure if they ever start passing**, so the
marker cannot fossilise.

### What was ruled out, and what was not

- **Not** a differencing mismatch of the obvious kind: `TFEST.PAS:80-88` applies
  `TransDiff(InputUs^, lambda, d, ds, sp, ...)` inside
  `WITH Models[CatPm]^.INP[i].model DO`, i.e. each input is differenced by ITS
  OWN `d`/`ds`, which is what `cast.py` does too. That was the first hypothesis
  and it does not hold.
- **Not** BUG-5: that was the gate comparing different samples and it is fixed;
  these three now cross at −8.31e−08.
- **ESTABLISHED 2026-08-09 — see `docs/LEVEL_TRANSFER_PLAN.md`.** The two
  programs specify the CAST differently. TASTE (and `fue`) relate the LEVELS
  with the differencing carried by the noise; drtran relates the series already
  differenced, each by its OWN (d, D) — `drtran.c:365-372`, `cast.py`. Since ∇
  commutes with ν(B) the two are identical when the differencing matches, which
  is why the four matched cases agree to 1e-6 AND why both contract the raw OLS
  by the same factor to two decimals (0.81/0.81, 0.66/0.66, 0.68/0.67,
  0.86/0.86). When they differ, drtran relates ∇∇₁₂y to ∇x — the same operator
  is not applied to both sides — and ν shrinks: the contraction factor drops to
  0.36-0.56 while TASTE stays at 0.77-0.96.

  Confirmed by giving the input the OUTPUT's differencing: France goes from
  0.004282 to **0.009072** against the oracle's **0.009070**. And confirmed
  independently by the precedent — `fue`'s `custom` intervention estimates a
  transfer on LEVELS in both C and Python, and lands on the oracle for Germany
  and the euro area to 0.5 %.

  Inherited from the C, not introduced by the port. The fix is major surgery in
  both, and the plan is in `docs/LEVEL_TRANSFER_PLAN.md`.

- **The mechanism, stated exactly and measured.** With `Δ(B) = op_out / op_in`,
  what the cast fits is not ν but **ν·Δ**, so the reported gain is

  ```
      ν̂(1) = ν(1) · Δ(1)
  ```

  as soon as the fitted `(b, r, s)` has the reach to see where Δ puts its
  weight. A synthetic three-arm bank (`tests/gen_mixed_operators.py`, true
  ω₀ = 1) separates what the real cases cannot, since `(1−B¹²)` carries an
  excess root at frequency zero AND eleven seasonal ones at once:

  | arm | operators | Δ(1) | ν̂(1) |
  |---|---|---|---|
  | M | `∇` vs `∇` | 1 | 0.98 |
  | S | `∇₁₂` vs `∇` | 12 | **12.04** |
  | Z | `∇∇₁₂` vs `∇` | 0 | **0.07** |

  Arm Z finds `ν̂₁₂ = −1.008` — the `−ω₀` that `(1−B¹²)` predicts — and its gain
  collapses. That is the observed contraction, reproduced from scratch. And the
  varying contraction of the real cases (0.36, 0.56, 0.50) follows: each fitted
  `(b, r, s)` absorbs a different share of Δ.

  **Seasonal frequencies are NOT exempt.** Arm S has identical order at
  frequency zero and its gain is wrong by a factor of twelve. `ν̂₀`, the
  contemporaneous impact, is right in all three arms — it is the GAIN that
  breaks, which is the one quantity a transfer model is usually built to report.

- **Guard shipped** (`ef40867`). `check_operators` runs inside `build_cast_spec`:
  silent when the operators agree (all of the legacy, m6 and the network),
  warning when they differ, and REFUSING when neither operator implies the
  other — no single vector can then serve both roles. The warning says
  explicitly not to divide the gain by Δ(1): that correction looks obvious and
  is wrong, because the law holds only at full reach and arm S with `s=1`
  reported 1.93 rather than 12.

- **Still not established:** why `fue` and TASTE agree on DE and EMU and differ
  by 26 % on FR. The
  honest state is that something in how the transfer is fitted when the output
  carries a seasonal difference differs between the implementations, and reading
  `TASTEOPT`'s sum-of-squares against `cast.py`'s `W = W - tr` is the next step.
  No formula was guessed here on purpose.

### Reproduction — and it CONFIRMS against the oracle, it does not merely assert

```sh
python3 scripts/repro_bug8_mixed_dD_vs_oracle.py      # exits 1 while the bug is live
```

It drives the real TASTE binary through `Taste/oracle/battery.py` on seven cases
and prints the RELATIVE disagreement, which is the measurement `battery.py`
itself does not make:

```
   case        output spec       param        TASTE     drtran     abs dif    REL dif
   pt8_es      d=1 D=0 det   omega[0]     0.016410   0.016402    8.0e-06      0.0 %
   pt8_es      d=1 D=0 det   omega[1]    -0.010790  -0.010748    4.2e-05      0.4 %
   pt8_usa     d=1 D=0 det   omega[0]     0.017160   0.017161    1.0e-06      0.0 %
   pt8_usa     d=1 D=0 det   omega[1]    -0.014910  -0.014855    5.5e-05      0.4 %
   pt8_ca      d=1 D=0 det   omega[0]     0.013380   0.013504    1.2e-04      0.9 %
   pt8_ca      d=1 D=0 det   omega[1]    -0.008080  -0.008223    1.4e-04      1.7 %
   pt8_uk      d=1 D=0 det   omega[0]     0.005220   0.005223    3.0e-06      0.1 %

   pt8_fr      d=1 D=1       omega[0]     0.009070   0.004282    4.8e-03    111.8 %  <--
   pt8_fr      d=1 D=1       omega[1]    -0.006200  -0.002379    3.8e-03    160.6 %  <--
   pt8_de      d=1 D=1       omega[0]     0.011660   0.006906    4.8e-03     68.8 %  <--
   pt8_emu     d=1 D=1       omega[0]     0.011880   0.006194    5.7e-03     91.8 %  <--

  worst relative disagreement, SAME differencing :   1.74 %
  worst relative disagreement, MIXED differencing: 160.61 %
```

**Durable, not staged in a temp dir.** The seven cases live in
`Taste/oracle/cases/pt8_*.json` and the `.pre` files in
`Taste/oracle/data/passthrough8/`, renamed `PT8_*.pre` because `busca()` matches
by basename and `WTI_m10.pre` occurs twice in the source tree. The script needs
`tbatch` built (`make -C Taste/port tools`) and exits 77 if the oracle is not
mounted, so it degrades rather than lying when run elsewhere.

The script also distinguishes the two ways this can stop failing. If the MIXED
cases converge it reports the bug fixed (exit 0); if the MATCHED cases start
disagreeing it reports a DIFFERENT regression (exit 2) rather than silently
crediting a fix — the matched agreement is the control, and losing it would
invalidate the comparison rather than resolve it.

### The fix: dispatch on the operators

Embedded cast when the two series carry the same differencing operator,
SUBTRACTING cast when they do not — and there, the transfer term is fed the
input re-differenced by the OUTPUT's operator, which is what the model says and
what the embedded cast has no room for (one column per series, one
differencing).

| | drtran before | drtran now | TASTE | rel before → after |
|---|---|---|---|---|
| ES | 0.016402 | 0.016402 | 0.016410 | 0.05 % → 0.05 % |
| USA | 0.017161 | 0.017161 | 0.017160 | 0.01 % → 0.00 % |
| CA | 0.013504 | 0.013504 | 0.013380 | 0.93 % → 0.93 % |
| UK | 0.005223 | 0.005223 | 0.005220 | 0.06 % → 0.05 % |
| **FR** | 0.004282 | **0.009162** | 0.009070 | 52.8 % → **1.01 %** |
| **DE** | 0.006906 | **0.011608** | 0.011660 | 40.8 % → **0.45 %** |
| **EMU** | 0.006194 | **0.011852** | 0.011880 | 47.9 % → **0.24 %** |

The four matched cases are unchanged bit for bit — that is the property the
dispatch was chosen for, and the C's was verified against the previous binary
rather than argued. C and Python agree to the last digit on FR (logL
−638.941000 both).

### Impact

All seven gains stand. The arithmetic impossibility noted above is resolved
too: the euro area is now 0.0119 against Spain's 0.0271, with France 0.0092 and
Germany 0.0116 — an aggregate between its members instead of four times below
them.

### Note: Japan cannot be put through the oracle at all

`mktsm.py:236` asserts `len(rec) == TF_LEN`; the TSM record accommodates 12
inputs. IPC_JP needs 13 — 11 harmonics + the Nyquist alter + the 04/2014
consumption-tax step, plus WTI. A structural limit of TASTE's format, not a
defect, but it means the one case whose exogeneity fails has no second opinion.

---

## BUG-9. The diagonal gate's common sample ignored `ifadf` — FIXED

**Found 2026-08-12**, moved here from `art-python/bugs/BUG-0017`, where it had
been filed against the wrong package and with the wrong cause.

### The reported cause, refuted

The report said `estimate` keeps `embed=True` and never switches to the
subtracting cast when the operators differ, calling the line in
`check_operators` that promises the dispatch "aspirational documentation with no
code implementing it".

**It is not.** `estimate.py` calls `effective_embed(cast_spec, embed)` at lines
108, 127 and 195. The dispatch exists and works, and has since BUG-8. Anyone
acting on the report as filed would have rewritten something that was already
right.

### The actual cause

`mcp_server.py:527`, in `_muestra_comun`:

```python
perdidas = int(getattr(m, "d", 0) or 0) + int(getattr(m, "D", 0) or 0) * freq
```

The observations lost to differencing were counted as `d + D·s`, which **ignores
`ifadf`**. A frequency factor consumes observations exactly as ∇ does: with
`ifadf[3]=1` the operator carries a `(1+B²)` of degree 2 that nothing subtracted.
The gate therefore asked `fue` to score two observations MORE than the joint fit
uses, and the two sides stopped comparing the same data.

This is **BUG-5 reopened through another door.** That one was diagnosed and fixed
for `D`; the engine already had `differencing_poly`, which does include `ifadf`,
and this function did not use it. The lesson of BUG-8 once more: **compare
polynomials, not `(d, D)` tuples.**

### Measured

IPC_ES with f=3 reformulated stochastic against WTI at d=1 — the reported case,
whose figures it reproduces exactly:

| | sum of univariate (fue) | joint diagonal (drtran) | difference |
|---|---|---|---|
| before | **−772.025418** | −764.493984 | **+7.53** |
| after | −765.017984 | −764.493984 | **+0.524** |

The report gave −772.03, −764.50 and +7.53. The fix closes **93 %** of the gap.
The joint fit does not move (−764.493984 either way), because only the univariate
side was being scored on the wrong window.

### Fix

Count the losses by the degree of `differencing_poly(model)`.

### Regression

`tests/test_common_sample_counts_ifadf.py`, 8 tests, 4 of which fail against the
previous code. They include guards that the plain `d` and `D` cases do not move —
among them the `D=1` that BUG-5 fixed — and the BUG-8 identity that
`d=2, D=0, ifadf=[0,1,1]` and `d=1, D=1` give the same operator at freq=4 (degree
**5**, not 4: `∇∇₄ = (1−B)²(1+B)(1+B²)` carries order TWO at frequency zero) and
therefore the same common sample.

### Residual, and it is not this

The gate still reports «NO coinciden» by **+0.524**. That is not a windowing
problem — both sides now score 213 observations — and the joint diagonal fit ends
with `termcode=3` (*stopped without improvement*, 14 iterations) on a problem
whose answer is known by construction. It belongs with the `CONVERGED (step)` /
`termcode 2` entry under "To watch" above, not here.

---

## BUG-10. The level forecast's VARIANCE integrates with `d + D·s` and ignores `ifadf` — **FIXED 2026-10-02**

Found 2026-08-15, reviewing whether BUG-9 was really closed. It was, where it was
fixed: `mcp_server._muestra_comun` now counts the losses with
`cast.differencing_poly(m)`, and its eight tests pass. **The same defect survives
in a second place that the fix did not reach.**

`forecast.py:325-330`, inside `forecast()`:

```python
m0 = cast_spec.series[0].spec.model
d = int(getattr(m0, "d", 0));  D = int(getattr(m0, "D", 0))
psis = integrated_weights(psi, d, D, s)      # <- only d, D, s
var_level = error_variance(psis, sigma, L)
```

`integrated_weights` rebuilds Δ(B) with its own `_differencing_poly(d, D, s)` —
literally the `d + D·s` formula BUG-9 declared insufficient. A frequency factor
consumes observations and integrates just like ∇: with `ifadf[1]=1` and s=12 the
operator carries a `(1 − 2cos(π/6)B + B²)` that this does not see.

**The MEAN of the level is right.** `to_level` (line 779) and `_build_xi` (381)
ask `fue._nonsop_coefs` for the operator and pass it `ifadf`. Only the VARIANCE
uses the incomplete one, which is why the defect is invisible in the point
forecast and comes out whole in the bands.

### Reproduction and size

`ifadf=[0,1,0,0,0,0,0]`, s=12, white-noise ψ:

| | Δ(B) used | level variance at l=12 |
|---|---|---|
| as it stands | `[1, −1]` | **650** |
| with `ifadf` | `[1, −2.732, 2.732, −1]` | **12641** |

A factor **19 in variance**, 4.4 in width: the bands come out at under a quarter
of their size. The bias always runs the dangerous way — omitting non-stationary
factors can only *reduce* the integration, never inflate it.

### Two more things in those six lines, not chased

1. `m0 = cast_spec.series[0]` takes the FIRST series' differencing to integrate
   *all* of them, while the comment right above says «EACH series' differencing is
   undone». With output and input carrying different `d` (BUG-8 territory) each is
   integrated with the other's operator.
2. `_differencing_poly` in `forecast.py` is a second source of truth for what
   `cast.differencing_poly` already gets from `fue`. BUG-9's entry pointed at
   exactly that.

### Fix

Have `integrated_weights` take the operator already built (or the model) instead
of the `(d, D, s)` triple, from the same single source of truth as everything
else. Not applied: reported and left open on 2026-08-15, with the efficiency
study, in `docs/STUDY_efficiency_vs_c.md` §7.

---

### Fixed (2026-10-02)

The fix the entry proposed, plus its two side notes:
- `integrated_weights(psi, deltas=...)` takes one FULL operator per series
  (`cast.differencing_poly`, from `fue._nonsop_coefs` with `ifadf`). That is
  the single source of truth the mean and the common sample already use.
- `forecast()` passes each series its own operator. Before, the first one's
  `(d, D, s)` integrated every row.
- The `(d, D, s)` signature still works.

Measured on the reproduction's operator `(1 − B)(1 − 2cos(π/6)B + B²)`:
- the level weights of white noise are the expansion of 1/Δ(B);
- the level variance at l = 12 is 256.7 against 12 with Δ = 1 − B.

(The ×19 of the table above depends on its σ² and indexing; the operator is
the point.) Tests: `tests/test_bug10_level_variance_ifadf.py`.

---

## BUG-11. `fue_pre_reader.c` skips a section that `fue` always writes, and every annual `.pre` is read WRONG — **FIXED 2026-08-21**

Found 2026-08-17 from outside: `drvec` (the VEC estimator, Mauricio 2006) needed
to read `.pre` files and reused `drtran/src/fue_pre_reader.c` rather than write a
second reader — it is the only reader in C that is factored out, since `fue`'s
lives inside `src/fue.c`. Its bench is **annual** (mink–muskrat, 1850–1911), and
that is the case the reader gets wrong.

### What it is

`fue_pre_reader.c`, section «ifadf»:

```c
    /* ── ifadf ── */
    if (Ts->freq > 1) {
        Tm->ifadf = ivector(0, Ts->freq / 2);
        fgets(line, MAXSTR, f); fgets(line, MAXSTR, f);   /* ← INSIDE the if */
        ...
    }
```

The two `fgets` that consume the section are **inside** the `freq > 1` branch.
But the section is not conditional: **both of `fue`'s writers emit it always**,
and for annual data they emit a literal `" 0"` —

* `fue-1.13.1/src/fue.c:3485-3494` — `if (Ts.freq > 1) {...} else { fprintf(preputv, " 0"); }`
* `fue/src/fue/report.py:1203-1209` — same shape in the Python port

— so on an annual file the reader is two lines out of step from there on.

### It is `drtran`'s alone, and it entered on extraction

**`fue`'s own C reader is correct.** `fue.c:819-832` has the branch this one
lost:

```c
   if ( Ts.freq > 1 ) { ... }
   else                                        /* Annual data (no ifadf):    */
      {
      fgets( dumstrg, MAXSTR, inputv );
      fgets( dumstrg, MAXSTR, inputv );
      }
```

So this is not inherited from Mauricio's code: the `else` was dropped when the
reader was extracted from `fue.c` into `fue_pre_reader.c`.

### What it costs — measured, not argued

On an annual `.pre` written by `fue` (61 obs, ARMA(1,1), `refactor = 1`):

| | the file says | `read_fue_pre` returns |
|---|---|---|
| `refactor` | 1.0 | **6.95e-310** — uninitialised memory |
| `data[1..4]` | 0.103888 0.407200 0.523871 0.036454 | **0.0 0.0** 0.103888 0.407200 |
| `data[58..61]` | −0.860050 0.561151 0.907856 0.251745 | −0.418470 −0.534040 −0.860050 0.561151 |
| return code | — | **0 (success)** |

So: the series is displaced by two, the first two entries are zeros, **the last
two observations are lost**, and nothing reports anything. Note `refactor` is
read from uninitialised memory, so the existing `if (refactor == 0.0)
refactor = 1.0` guard does **not** fire — it is not exactly zero.

The AR/MA factors and `mu` come out RIGHT, because they are read *before* the
section. That is what makes it dangerous: a consumer that only looks at the model
block sees nothing wrong.

The monthly path is untouched (checked against `tests/cases/WTI_ar1.pre`:
`refactor = 100`, `data[1..3] = 19.67 20.74 24.42`, all correct).

### Reproduction

Needs no `drtran` build; the reader compiles standalone against `main.h` plus
`nlatools.c` and the two date helpers:

```c
#include "main.h"
#include "fue_pre_reader.h"
real macheps;
int main(int argc, char **argv) {
    struct Tusmodel Tm; struct Tseries Ts; real **D = NULL;
    printf("rc=%d refactor=%.17g data[1..3]=%.6f %.6f %.6f\n",
           read_fue_pre(argv[1], &Tm, &Ts, &D), Ts.refactor,
           Ts.data[1], Ts.data[2], Ts.data[3]);
}
```

Any annual `.pre` shows it. One can be made with
`drvec <file> 2 1 1 -case 2 -writeres p` followed by `python -m fue p.1 eml`.

### Fix

Move the two `fgets` out of the `if`, which is the shape `fue.c` already has:

```c
    fgets(line, MAXSTR, f); fgets(line, MAXSTR, f);
    if (Ts->freq > 1) {
        Tm->ifadf = ivector(0, Ts->freq / 2);
        { char *p = line; ... }
    } else {
        Tm->ifadf = NULL;          /* the original left it uninitialised */
    }
```

**Applied and verified in `drvec`'s copy** (`drvec/src/fue_pre_reader.c`, commit
`ade4f99`), which is where it was found; annual reads then match `fue`'s parser
exactly and the monthly path does not move. **Not applied here** — that is
`drtran`'s call.

### Why it may not have bitten yet, and when it will

`drtran`'s homologated workload is monthly (`ES_CPI_m10` / `WTI_ar1`,
`refactor=100`), and the annual workload that produced BUG-1…BUG-3 went through
the Python, which uses `fue.load` and is not affected. What is affected is
**anything that reads an annual `.pre` through the C binary** — and there the
series itself is wrong, so it is not a cosmetic defect. Worth checking against
the *Joseph's Cycles* material, which is annual by construction.

### A note on where this class of defect comes from

BUG-9, BUG-10 and this one are all the same shape: **`ifadf` handled as if it
were an optional extra rather than part of the format**. Two of them compute the
non-stationary operator without it; this one does not even read past it. The
underlying cause is that the annual-difference factor list is the field no other
program in this family has, so every reimplementation forgets it.

---

## BUG-12. `read_fue_pre` has no deallocator, so every `.pre` read is a leak — **FIXED 2026-08-21**

Found 2026-08-18 from `drvec`, which reuses the same reader (see BUG-11) and ran
valgrind over its seeding paths.

### What it is

`read_fue_pre` allocates, per file: the series name and data, `DataMat`, the
deterministic blocks (`detspec`, `Nomega`, `Omega`, `Imega`, `Ndelta`, `Delta`,
`Ielta`), the four ARMA factor blocks (`p1/Ar1/Ia1`, `p2/Ar2/Ia2`, `q1/Ma1/Im1`,
`q2/Ma2/Im2`), the two fixed-frequency blocks, `ifadf`, `rnsop` and `residuals`.

**Nothing frees any of it.** There is no `free_fue_pre` in `drtran`, and
`drtran.c:4278` — the only caller — does not free the structures it fills. Grep
for a deallocator across the suite returns nothing.

### What it costs

Measured with valgrind on `drvec` before the fix, reading two `.pre` files:

```
definitely lost: 1,391 bytes in 22 blocks
```

~700 bytes per file, at start-up, in a batch program that exits. So the practical
cost today is nil, and that is exactly why it has survived. Two reasons it is
still a defect and not an acceptable state:

* it is **unbounded in the number of files**, and the natural direction of this
  suite is more series, not fewer — `drtran` already reads two, a VAR-sized
  consumer reads M;
* it makes the reader **unusable from a long-lived process**. `mtram` is an MCP
  server; anything that reads `.pre` files on request and does not exit leaks
  monotonically.

### Fix

`drvec` now carries one: `free_fue_pre(Tm, Ts, DataMat)` in
`drvec/src/fue_bridge.c`. It is written as **new code in a separate file**, not
as a patch to the vendored reader, so the reader's delta against `drtran` stays
countable.

Two things it has to respect, and getting them wrong is worse than the leak:

* the 1-based Numerical-Recipes vectors are released with
  `free_vector`/`free_ivector` **and the same bounds** they were created with;
* the pointer arrays use the `malloc(n*size) - 1` idiom, so the pointer handed
  back to `free()` is `p + 1`. (`gcc` cannot see the reader's subtraction and
  warns `free-nonheap-object`; that warning is a false positive here.)

Verified the only way a hand-written deallocator for someone else's allocator
can be verified: **valgrind reports 0 bytes definitely lost and 0 errors** on
the seeding paths afterwards, which also rules out over-freeing.

It is offered for lifting into `drtran` as-is; it is a pure addition, and the
reader itself does not change.

### While there: `drvec` had the same shape of defect in its own code

Worth recording because it is the general lesson, not the specific one. `main`
had four exits — the normal one, `-lrtest`, `-writeinp/-writeres` and `-eval` —
and only the normal one freed the file-name buffers. valgrind found it in the
first run of a memory check that had never been run. Four exits and one cleanup
is how a harmless leak becomes a real one; the cleanup is now a single function
called from all four.

---

## BUG-13. `chisq()` inverts the tail for `df >= 30`, so every p-value built on it is complemented — **FIXED 2026-08-21 in all three programs**

Found 2026-08-19 from `drvec`, which vendored `multivariate_diagnostics` and got
`Q(40) = 23.48, p = 0.0175` with the verdict *"REJECT H0: residuals are not white
noise"* on residuals whose true p-value is **0.98**.

### What it is

`nlatools.c:chisq(x, df)` is documented as the CDF, `P(chi2 < x | df)`, and is
not one consistently:

* `df < 30` — returns `gammap(df/2, x/2)`, the regularised lower incomplete
  gamma. **Correct.**
* `df >= 30` — Wilson–Hilferty, and then **two** tail corrections:

```c
    if (z > 0) prob = 1.0 - prob;   /* upper -> lower: right for z > 0 */
    if (z < 0) prob = 1.0 - prob;   /* WRONG: for z < 0 it was already the CDF */
```

The Abramowitz–Stegun polynomial evaluated at `|z|` gives the upper tail of
`|z|`, which for `z < 0` **is** the lower tail of `z`. The second `if` flips a
value that was already right, so for `z < 0` the function returns the
*complement* of what it promises.

`z < 0` is exactly `x` below the mean of the distribution — that is, **the case
where the statistic says the model is fine**.

### What it costs

Every caller writes `pval = 1.0 - chisq(stat, df)`. Composing that with the
defect gives the LOWER tail, i.e. `1 - p`. Measured with GSL as the reference:

| statistic | df | reported | true (`gsl_cdf_chisq_Q`) |
|---|---|---|---|
| Hosking Q | 40 | 0.0528 | **0.9472** |
| Hosking Q | 40 | 0.0175 | **0.9825** |
| Hosking Q | 40 | 0.3465 | **0.6535** |

`chisq()` itself agrees with GSL to 4 decimals *as an upper tail* for `z < 0`,
which is how the defect was localised.

**The verdict inverts.** `multivariate_diagnostics` prints
*"REJECT H0: residuals are not white noise"* when `pQ < 0.05`, so a model whose
residuals are clean gets declared inadequate. The failure is silent and
plausible-looking, and it only fires on the *good* cases.

### Where it is

* `drtran/src/nlatools.c` — the function.
* `drtran/src/diagnose.c:887` (Hosking), `:946` (Jarque–Bera), `:1033` (Wald).
* `drtran/src/drtran.c:1149` — a Ljung–Box on residuals, `nlags` can exceed 30.
* **`drvarma`**: the same function in
  `drvarma_source/drvarma/csrc/internal/nlatools.c`, and the same call sites in
  `drvarma_v.04/src/diagnose.c:873, 932, 1019` (and in the earlier versions).

The Wald site at `:1033` is likely unaffected in practice — a Wald test's `df`
is usually small — but it is the same expression and should be changed with the
rest.

### Fix

Two independent choices, and either works:

1. **Repair `chisq`**: delete the second `if (z < 0)`. One line, and it fixes
   every caller at once.
2. **Ask for the tail you want**: replace `1.0 - chisq(stat, df)` with
   `gsl_cdf_chisq_Q(stat, df)`, which *is* the upper tail and removes the
   `1 - ...` that made the composition hard to read in the first place.

`drvec` took (2), because `nlatools.c` is engine there and is not touched:
`drvec/src/diagnose_mv.c` uses `gsl_cdf_chisq_Q` and records why. For `drtran`
and `drvarma`, (1) is probably better — the defect is in the function, not in
its callers.

### How to test it so the test can fail

This one is worth a note, because a badly chosen case passes with the bug in
place. The defect needs **`df >= 30` AND a statistic below its mean**, so:

* `df < 30` — the `gammap` branch, correct either way;
* `df >= 30` with `Q > df` — `z > 0`, the branch that is right.

Only a model that **fits**, on a system large enough for `m^2 * sqrt(n) >= 30`,
exercises it. In `drvec`'s suite the check runs on a synthetic three-series case
giving `Q(126) = 110`: with the fix it raises 0 failures, and restoring the
original expression raises 1. On the two cases tried first — 28 df, and 72 df
with `Q = 148` — the mutation raised nothing.

### Fixed — 2026-08-21

The second correction is gone; the first stays, because it is right:

```c
        /*  ... el polinomio de Abramowitz-Stegun evaluado en |z| da la cola
         *  SUPERIOR de |z|.  Para z > 0 la CDF es 1 - Q(z) ... Para z < 0 la
         *  cola superior de |z| YA ES la cola inferior de z ...              */
        if (z > 0) prob = 1.0 - prob;
```

Applied **character for character in the four copies at once**, because the file
is shared and a divergent fix would be worse than the defect:

| copy | |
|---|---|
| `drvarma_source/drvarma_v.04.1/src/nlatools.c` | the canonical one |
| `drvarma_source/drvarma/csrc/internal/nlatools.c` | the Python package's |
| `drtran/src/nlatools.c` | |
| `drvec/src/nlatools.c` | |

`fue`'s copy does not carry `chisq` at all, so it is not affected. The archived
`drvarma_v.01`–`v.04` still have it and were deliberately left alone.

**Checked before touching anything: no caller had adapted to the defect.** All of
them — `diagnose.c:887, 946, 1033`, `drtran.c:1149, 1313, 1320, 1353, 1474` and
the `drvarma` equivalents — write `1.0 - chisq(...)`, so every one wants the
upper tail and expects the CDF. Correcting the function corrects them.

**Verified against `gsl_cdf_chisq_P`** through the built object, not a
transcription:

| `x` | df | `chisq()` | GSL | diff |
|---|---|---|---|---|
| 23.4777 | 40 | 0.01748408 | 0.01737665 | 1.1e−04 |
| 30 | 40 | 0.12460781 | 0.12478122 | 1.7e−04 |
| 110 | 126 | 0.15580182 | 0.15587354 | 7.2e−05 |
| 45 | 40 | 0.72964995 | 0.72945565 | 1.9e−04 |
| 15 | 20 | 0.22359239 | 0.22359239 | 6.3e−12 |

The residue for `df ≥ 30` is Wilson–Hilferty's own approximation error, worst
1.9e−04 over the range; below 30 the `gammap` branch is exact to machine
precision. The first row is the one that was reported as 0.9825.

### And a regression, in the one program that has a suite

`drvec` **does not call** `chisq` — it routes its p-values through
`gsl_cdf_chisq_Q` and says so in `diagnose_mv.c` — so its battery would not have
noticed the fix breaking. It now carries `tests/chisq_probe.c` and a block
`[8h]` that checks the function against GSL anyway: the tail is not inverted,
the agreement is within 5e−4, and the `df < 30` branch is exact. Measured that it
bites: putting the second correction back raises two failures.

That is deliberate and worth stating, because it is unusual — **a program
watching code it does not execute**, on the grounds that it belongs to a file
shared with two programs that do execute it and that have no automatic suite.

---

## BUG-11 and BUG-12 — fixed 2026-08-21, in `drtran` (`d5bf5be`)

Both had been fixed in `drvec`'s copy since August 17; they are now back in the
original, which is what closes them.

**BUG-11** — the two `fgets` come out of the `if (Ts->freq > 1)`, since both of
`fue`'s writers emit the section always, and `ifadf` is set to `NULL` in the
annual branch rather than left uninitialised. Two more things travelled with it,
found the same way:

* **the header is free-form.** Counting five lines does not read the *format*,
  it reads one file: `fue`'s `.pre` carries a blank line after the banner, the
  `.inp` `drvec` writes does not, and DRVUS's has one specification line fewer.
  One row of slippage raises no error — it gives a `nobs` read off the wrong
  line, measured at 1787128427 and death by allocation. The reader now scans for
  the separator that says `frequency`, which is what `fue`'s own parser does.
* **an absurd `nobs` stops there**, instead of asking for the vector and dying
  without saying of what.

**BUG-12** — `free_fue_pre` (written in `drvec`, which needed it to make its own
memory block green) is ported and, crucially, **called** at the end of `main`. A
deallocator nobody invokes is dead code, not a fix.

Measured on `examples/work/ES_CPI_m10.pre` + `WTI_ar1.pre`:

| | before | after |
|---|---|---|
| blocks definitely lost | **20** | **2** |
| of them, from `read_fue_pre` | several | **0** |

The two that remain are `drtran`'s own — one in `main`, one in
`apply_univariate_model` through `build_stationary_series` — and have nothing to
do with the reader. Left alone and recorded here rather than swept into an
unrelated fix.

**And checked that nothing moved in what already worked**: the same monthly case
under the old reader and the new one gives a **byte-identical** output, and still
converges in 24 iterations with `omega_0 = 0.016795 (t = 10.03)` and
`delta_1 = 0.455685 (t = 6.39)`.

### What the three of them have in common

BUG-11, BUG-12 and BUG-13 were all found from `drvec`, and none of them because
anybody went looking. They came out because a fourth program reused this code on
a bank the original never had — **annual** rather than monthly — and ran it under
`valgrind` with a suite that had to be green. Reuse is what found them; the
register is what will keep them found.

---

## BUG-21. `test_only_fue_produces_a_pre` afirma que el `.inp` de art lleva los parámetros a 0.000000, y lo comprueba buscando una SUBCADENA: hoy falla, y cuando pasaba no probaba nada — **FIXED 2026-09-26**

Encontrado 2026-09-23, revisando la suite de drtran-python tras los arreglos
del contrato de ficheros en fue/art (fue BUG-0017…0022, art BUG-0187…0189).

### Qué es

`tests/test_end_to_end_passthrough.py::test_only_fue_produces_a_pre`:

```python
assert "0.000000" in spec, "art's .inp must be a specification, not estimates"
```

y su docstring: *«art writes one, with every parameter at 0.000000 — verified
below»*.

Las dos cosas están mal:

1. **La premisa es falsa.** art no escribe los parámetros a cero: siembra el AR
   por Yule-Walker y el MA por Hannan-Rissanen desde 2026-07-04 (`d7a9751`), la
   μ en la media transformada desde el 18-jul (`f3de4a3`, BUG-0001), y en el
   carril autónomo cada ronda parte del `.pre` de la anterior (regla 3 de
   `art/AGENTS.md`). Y eso es correcto según el propio convenio: en un `.inp` los
   valores son **semillas**, cualesquiera; lo que distingue a un `.pre` no es que
   sus números sean distintos de cero, sino que son un óptimo.
2. **La comprobación no mide la premisa.** `"0.000000" in spec` busca la
   subcadena en TODO el fichero —datos incluidos— y basta un valor cualquiera
   con esos dígitos para que pase. No puede distinguir una especificación de
   unas estimaciones.

### Reproducción

```sh
python3 -m pytest tests/test_end_to_end_passthrough.py::test_only_fue_produces_a_pre
# AssertionError: art's .inp must be a specification, not estimates
```

El `IPC_ES_auto.inp` que genera el fixture (art en `30fdb9a`, igual con y sin los
arreglos de hoy — comprobado generándolo con los dos):

```
** Number and orders of regular MA operators:
1 1
**
-0.431588  1
** Mean parameter (mu):
0.154827 1
```

y los once ω de los armónicos, todos distintos de cero. No hay un solo
`0.000000` en el fichero.

### Qué cuesta

Un test rojo en la suite que no señala ningún defecto del puente, y un
docstring que enseña una regla falsa del convenio («un `.inp` lleva ceros»).
El resto del test —que el `.pre` lo produce fue y no un MCP— es la parte que
sí vale.

### Arreglo aplicado — 2026-09-26

Lo propuesto, y los tripwires movidos con su razón en el propio test:

* el fixture guarda los `*_auto.pre` que existen ANTES de correr fue, y el test
  exige que no haya ninguno; el docstring ya no dice que un `.inp` lleva ceros;
* el punto fijo, con tolerancia `<= 5e-6` —unos pocos cuantos del escritor—;
* los pines de WTI, tras comprobar que la respuesta nueva es mejor: el modelo de
  agosto se reprodujo exacto con art-tseries 0.1.11 + fue 0.1.11 —tres impulsos
  en 9, 10 y 11/2008 + MA(1), 4 parámetros, ℓ −755.957815— y el de art 0.2.2 es
  un escalón en 10/2008 con ω(B) de orden 2 + MA(1), también 4 parámetros, ℓ
  −741.630405 (AIC 1519.9 → 1491.3). La ganancia pasa de 0.026920 a 0.029370 y
  se aparta un 8 % del 0.0271 del estudio de pass-through: dicho en el test.

Resultado: `test_end_to_end_passthrough.py`, 17 de 17.

### Arreglo propuesto (el de 2026-09-23)

Comprobar lo que el test dice que importa: que **art no deja ningún `.pre`**.
En el fixture, antes del paso de fue, guardar
`glob(os.path.join(d, "*_auto.pre"))` y afirmar en el test que estaba vacío.
Y quitar del docstring la frase de los 0.000000.

### Los otros seis fallos del mismo fichero — también anteriores

La suite completa da 7 fallos, todos en `test_end_to_end_passthrough.py`. Los
siete se reproducen **idénticos, número a número, con art en `30fdb9a` y fue en
`2549870`** (antes de los arreglos del contrato de ficheros), montados en
worktrees. Ninguno es de esos arreglos.

- **Cuatro son tripwires fijados el 16-ago** (`97ee22c`), y su propio docstring
  dice qué hacer: leer el diff y mover el número si la respuesta nueva es mejor.
  Es decisión del analista, no un defecto:
  - art identifica ahora WTI con **1** determinista (antes 3);
  - ℓ univariante de WTI **−741.630405** (fijado −755.957815);
  - ganancia ν(1) **0.02937** (fijado 0.02692) y la p de exogeneidad;
  - la puerta sobre la especificación: el ✅ sale, pero no el −763.255149 fijado.
- **`test_a_genuine_pre_is_a_fixed_point`**: se movió **1.000000000001e-06**
  contra `assert moved < 1e-6`. Es exactamente una unidad del sexto decimal —
  el cuanto con el que el escritor redondea—, así que la tolerancia es igual a
  la resolución del fichero y un redondeo que cambia de lado la tumba. Lo que
  corresponde es una tolerancia de unos pocos cuantos (p. ej. `<= 5e-6`), o
  comparar ℓ en vez de valores.

---

## BUG-22. El binario en C aplica Box-Cox con λ=1 como (y−1), y fue como y: sin diferenciar y con la media FIJA el escalón diagonal no homologa, y una serie en niveles que cruce el cero no entra — **FIXED 2026-11-27**

Encontrado 2026-09-23 comprobando que el C lee los `.pre` que escribe ahora
`fue.write_pre` (datos exactos, μ fija conservada, δ de orden 2, parámetros
fijos exactos). Todo eso lo lee bien; esto no tiene que ver con el formato.

### Qué es

Con λ=1 fue **no transforma** (`fue-1.14/src/fue.c:3399-3405`, `BoxCox`):

```c
else
    for ( i = 1; i <= nobs; i++ ) DataOutput[i] = refactor*DataInput[i];
```

drtran usa la fórmula general sin esa excepción (`drtran.c:885-888`):

```c
if (fabs(lam) < 1e-8)
    DataMat[0][t] = log(y) * Ts->refactor;
else
    DataMat[0][t] = ((pow(y, lam) - 1.0) / lam) * Ts->refactor;
```

que con λ=1 es `refactor·(y−1)`. La misma fórmula está en `drtran.c:1780-1782`
y `2300-2302`. Y antes de transformar rechaza `y <= 0` con cualquier λ.

El puerto en Python homologa: usa la convención de fue.

### Reproducción

```sh
python3 scripts/repro_boxcox_lambda1_c.py   # sale con 1 mientras esté abierto, 2 sin el binario
```

```
caso                     fue (suma)       drtran C        dif  medias del C
mu_Y libre              -339.952449    -339.952449  -0.000000  mu[1] 3.515795  mu[2] 5.796710
mu_Y fija en 0          -348.016544    -347.281718  +0.734826  mu[2] 5.796710
mu_Y fija en 10/3       -342.806811    -340.053588  +2.753223  mu[2] 5.796710

serie que cruza el cero, lambda=1: fue estima (loglik -148.620784);
drtran C: Error: dato no positivo para Box-Cox (t=1, y=0)
```

fue estima μ_X = 6.796710 y μ_Y = 4.515795; el C da 5.796710 y 3.515795:
**exactamente `refactor` (aquí 1) por debajo**. Sobre los mismos ficheros,
`drtran.load_pre` da diferencia −4.9e-08 en los tres casos.

### Qué cuesta

- **Con la media libre, nada**: es una reparametrización (μ baja `refactor`
  unidades y la verosimilitud coincide). Por eso la homologación canónica
  (`ES_CPI_m10` ← `WTI_ar1`, μ libre o λ=0) nunca lo vio.
- **Con diferencias en la frecuencia cero (d ≥ 1, o D ≥ 1), nada**: la
  diferencia se come la constante. Medido: con d=1 y con D=1, μ_Y fija en 0, el
  C homologa a 1e-6.
- **Con λ=1, d=D=0 y la media FIJA, otro modelo.** Una μ fijada en 0 —la línea
  `0`— dice E[w]=0 en fue y E[w]=+refactor en drtran (medido: +6.18 de ℓ en un
  caso d=0 con μ_Y=0 fija; el puerto Python, −4.9e-08). La verosimilitud
  diagonal deja de ser la suma de las de fue, que es la identidad sobre la que
  se apoya el puente (el LR «qué compró la transferencia» se calcula contra
  esa base). Con `refactor=100`, el desplazamiento es de 100 unidades. Es el
  caso menos frecuente de la escuela (serie estacionaria en niveles con la
  media fijada), por eso no salió antes.
- **λ=1 con datos ≤ 0**, con cualquier d: tipos de interés, saldos,
  crecimientos, series centradas. fue las estima; el C sale con 5 antes de
  empezar. Es la consecuencia más probable en la práctica.
- En la previsión (1780, 2300) la inversa usa la misma convención, así que los
  niveles previstos son coherentes con el propio C; lo que no casa es la media
  fija heredada de fue.

### Arreglo propuesto (no aplicado)

La excepción de fue en los tres sitios: `if (lam == 1.0) DataMat[0][t] =
y * Ts->refactor;` (y su inversa), y mover la comprobación `y <= 0` dentro de
las ramas que la necesitan (λ=0 y λ no entero). El repro tiene que salir con
diferencia 0 en los tres casos y aceptar la serie que cruza el cero.

---

### Fixed (atsw-gui, comprobado 2026-11-27)

Lo arregló atsw-gui en `lib/prewhiten` (BUG-0001: un dato ≤ 0 entra con
λ = 1; BUG-0002: con λ = 1 la Box-Cox es la de fue, `refactor·y`), que es la
que usa el drtran mantenido. El registro seguía abierto porque el repro
buscaba el binario del repo `drtran`, archivado, y además tomaba por error la
salida de una estimación que sí terminaba. Ahora busca el binario como los
`repro_p07_*` (`DRTRAN_C`, o atsw-gui) y da diferencia 0 en los tres casos;
la serie que cruza el cero estima.

## BUG-51. `mtram` no arranca en Python 3.10 ni 3.11: `mcp_server.py` usa sintaxis de f-string de 3.12 y el paquete declara `>=3.10` — **FIXED 2026-09-26**

> Número de la serie compartida del conjunto: `drvec` llega hasta BUG-50.

**Qué.** `_cols_polinomio` (`mcp_server.py`) escribía el signo de cada término
dentro de la expresión de un f-string:

```python
txt = f"{'+ ' if c >= 0 else '− '}{abs(c):.4f}{pot}"
```

Una barra invertida dentro de la expresión de un f-string sólo es válida desde
Python 3.12 (PEP 701). En 3.10 y 3.11 el módulo no compila:

```
  File ".../drtran/mcp_server.py", line 1915
SyntaxError: f-string expression part cannot include a backslash
```

**Cómo se encontró.** Instalación en frío de atsw 1.5.0 en contenedores limpios
de Python 3.10–3.13 (2026-09-26): `pip install atsw` termina sin aviso —drtran
declara `Requires-Python: >=3.10`—, pero `mtram` cae al arrancar en 3.10 y 3.11.
`compileall` con 3.10 sobre drtran, drvarma, art, fue y pyfug: éste es el único
fichero. Se desarrolla con 3.12, por eso nadie lo había visto.

**Qué cuesta.** El asistente `mtram` entero, para todo usuario con Python 3.10 o
3.11. Publicado en 0.2.4.

**Fix.** El signo, en una variable fuera del f-string.
`tests/test_bug51_python_minimo.py` exige que todo `src/` compile con el Python
mínimo que declara `pyproject.toml`, y falla también EN 3.12: allí el compilador
acepta la sintaxis nueva, así que la prueba busca en los tokens las
construcciones de f-string exclusivas de 3.12. Contra el código previo, falla
señalando esta línea.

La validación de atsw (`publish-atsw.yml`, art-python) importa ahora los tres
asistentes en Python 3.10, 3.11, 3.12 y 3.13: habría parado esta publicación.

---

## BUG-54. Con numpy 2 el ajuste bien escalado llega al mismo óptimo pero ya no lo CERTIFICA el gradiente: `termcode` 3 en vez de 1 — **FIXED 2026-10-03** (la prueba habla de lo que no depende de la última cifra)

**Qué.** `tests/test_refactor_scale.py::test_the_certificate_is_what_degrades`
afirma que el caso canónico, a escala 100, para con `termcode == 1` —«certificado
por el gradiente»— y a escala 1 con `termcode == 2`. En un entorno limpio con
numpy 2.5.3 y scipy 1.18.1 (el de desarrollo tiene numpy 1.26.4 y scipy 1.17.1),
el ajuste a escala 100 termina con:

```
Fit(logL=-718.287406, stopped without improvement, termcode=3, nit=25, npar=17)
```

El **mismo óptimo** —las otras tres pruebas del fichero, que comparan el valor,
pasan—, con otro motivo de parada. Igual en Python 3.10, 3.11, 3.12, 3.13 y en
Alpine.

**Cómo se encontró.** Suite completa de drtran 0.2.5 sobre la rueda instalada en
contenedores limpios (2026-09-26). No lo introduce la 0.2.5: no toca el
optimizador.

**Qué cuesta.** No es un número mal calculado. Lo que cambia es lo que mtram le
dice al usuario sobre POR QUÉ paró el optimizador: con numpy 2, «paró sin
mejora» donde antes decía «certificado por el gradiente», y la guía de reescalar
a 100 —que este test documenta— pierde su síntoma visible. Es la misma familia
que fue/BUG-0005: sobre una verosimilitud sin óptimo nítido, el camino del
optimizador depende de detalles numéricos, y aquí el detalle es la versión de
numpy. `test_network.py` ya lo dice del criterio: «what is required is the value».

**Qué falta.** Decidir si el certificado se puede pedir con una tolerancia que
no dependa de la última cifra del gradiente, o si la prueba y la guía tienen que
hablar del valor y no del motivo de parada. Hasta entonces la prueba se deja
fallando en numpy 2: la diferencia es información.

### Resolved (2026-10-03)

**Measured cause.** The run was reproduced with numpy 2.5.3 (a venv over the
same drvarma and fue) and the stopping test of `raxopt` (`umstop`) was traced
iteration by iteration. Up to iteration 24 both numpys are identical:
- scaled gradient 1.42e-7 against `gradtol` 1e-7;
- objective 0.633124770034, the same to the twelfth digit.

At iteration 25 they part:

| | last line search | scaled gradient | termcode |
|---|---|---|---|
| numpy 1.26 | still finds an improvement in the 16th digit | 8.4e-9 | 1 |
| numpy 2.5 | finds none (step 0) | stays at 1.42e-7, 1.4× the tolerance | 3 |

Same optimum, same iterate. The difference is rounding noise in the
objective, which numpy 2's summation order changes. The raw-scale fit gives
termcode 2 under both.

**Decision: option (b).** The test and the guidance speak of what does not
depend on that digit.
- The raw scale falls through to the STEP test (termcode 2), the scale
  artefact the guidance is about.
- The well-scaled fit never does: it stops on the gradient, or with a line
  search that finds no further improvement at the gradient's floor
  (termcode 1 or 3). The optimum is the same to six decimals.

Option (a) was not taken. Loosening `gradtol`, or calling a 3 with a small
gradient "certified", would change the engine's classification for every
fit to fix one test. termcode 3 is already not flagged as a failure
(`Fit.problem`). `tests/test_refactor_scale.py` passes under numpy 1.26 and
numpy 2.5.3.

## BUG-55. The C engine forecasts the MA part with STANDARDISED residuals for every series but the first — **FIXED 2026-09-27**

**Where.** The C engine only: `engines/drtran/src/drtran.c` in the atsw-gui
monorepo, `forecast_levels` (~1320) and `transfer_forecast` (~1727). The Python
port is **not** affected: `netid.residuals` calls `elf` with `atf=True`.

**What.** Both functions call `elf` with `atf = FALSE`, under a comment that
says the call is there to obtain the residuals for the MA part of the forecast.
With `atf = FALSE`, `elf` does not run `cres`. What it leaves in `a` is
η = L⁻¹a (`elfvarma.c`, block [5.2]): the conditional residuals premultiplied
by the inverse Cholesky factor of Q, **not** the residuals. `forecast_model`
then uses η in the MA part as if it were a.

In the embedded form `elf` does provide the residuals, as it should, but it
provides them standardised, and the forecast needs them on their own scale.

- Row 1 has Q₁₁ = 1 (the structural normalisation) and L₁₁ = 1, so its
  residual has the right scale. It is still the CONDITIONAL residual,
  though, not the exact one. With an MA near non-invertibility (the airline's
  SMA, Θ = 0.81) the conditional residuals converge slowly, and row 1 was off
  too, only slightly: 83.84 against 83.82 at 12/2020.
- Every other row is scaled by 1/√Qᵢᵢ and mixed with the rows above it by L.

**Reproduction** (`engines/drtran/tests/repro/bug55_ma_residuals.sh`). The
diagonal system (`-0`, no transfer) of two univariate models must forecast each
series exactly as its own model does. ES_CPI_airline has MA(1)×SMA(1)₁₂:

| 1/2020, 2/2020, 12/2020 | level forecast |
|---|---|
| fue (and drvarma's ladder) | 81.89, 81.91, 83.82 |
| drtran, airline **first**, WTI second | 81.89, 81.92, 83.84 |
| drtran, WTI first, airline **second** | **85.42, 79.97, 95.01** |

With WTI first, Q₂₂ = σ²_ES/σ²_WTI ≈ 1e-3, so the MA part is about 30 times too
large. A copy of drtran with `atf = TRUE` in those two calls forecasts
81.89, 81.91 and 83.82 with the airline second: that confirms the cause.

**What it touches.** Every forecast of the C engine (the forecast report, the
LaTeX report, the aggregates, and the recursive evaluation `-R`) for a row
whose MA part is not empty and whose Cholesky row is not the identity. Checked
against the same copy with `atf = TRUE`:

- **verified:** a series other than the first with an MA of its own (the
  reproduction above);
- **verified:** the first series, when a contemporaneous link (b = 0) moves
  its reduced Q₁₁ away from 1. ES_CPI_m10 ← WTI with `-b 0 -r 1 -s 0` gives
  82.00 / 84.18 (1/2020, 12/2020) against 82.03 / 84.26;
- **verified unaffected:** the first series with b = 1, even when its MA row
  carries a rational denominator (`-b 1 -r 1 -s 0`: 82.07 / 84.35 both ways);
- **inferred, not reproduced:** a series other than the first that receives
  a rational transfer (r > 0) inside a network (`-n`). In the embedded cast
  its MA row carries Dᵢ θᵢ, so it has an MA part even without an MA of its
  own.

A system whose rows are all pure AR (the battery's canonical case, CPI + WTI
AR(1) with r = 0) never enters the MA part. That is why nothing caught it.

**Why it was there.** The call was added so that the MA part would not use
residuals that were all ZERO (the comment says so). It did not have to
recompute anything. It had to ask `elf` for the residuals with `atf = TRUE`,
which is what drvarma's `.inp` path, its ladder, and drtran-python do.

**Fix (2026-09-27, atsw-gui).** `atf = TRUE` in both calls, which gives the
exact residuals, on their own scale. The reproduction gives 81.89 / 81.91 /
83.82 in both positions, as fue does. `test_battery.sh` §17 checks it, and
fails on the previous binary (85.42 / 95.01 second, 83.84 first).

A second symptom went with it. The ERR column of the forecast report printed
those standardised residuals for every series but the first: on the
canonical case, WTI's residuals read 0.23 where they are 7.52. The forecasts
of pure-AR systems do not change: 13 reference outputs are identical except
that column.

## BUG-56. The C engine turned a Hessian that is not positive definite into standard errors, and lost the status that said so — **FIXED 2026-09-27**

**Where.** The C engine only: `engines/drtran/src/drvmlest.c`, `est` [2b], in
the atsw-gui monorepo. drvarma's C has the same code under `est_fdhess` (the
ladder), and it is fixed the same way. The Python port (`estimate.standard_errors`)
already checks the eigenvalues and returns NaN with `ifault = 2`.

**What.** After `fdhess`, `est` factors the Hessian with `choldcp`. That is the
MODIFIED Cholesky of the optimiser: it patches a pivot that is small or
slightly negative, and only fails on a clearly negative one. So a Hessian that
is not positive definite still yields a covariance, and those standard errors
describe curvature that does not exist. When `choldcp` did fail, its status
went to `*ifault`, which block [4] then overwrote with the status of the last
`cast`/`elf`. Nobody ever saw it.

**Reproduction** (`test_battery.sh` §3d). ES_CPI_m10 ← WTI_ar1, `-b 0 -r 0 -s 1
-S` with `q[2,1] = free`: a contemporaneous transfer and a free innovation
covariance explain the same lag-0 covariance, so the likelihood has a ridge.
The estimates run to a corner (correlation −0.986). The old binary reported
omega1[0] with SE 0.0018 (t = 87) and |t(q[2,1])| > 100, and the battery
pinned that as "the pathology". At that point the Hessian is not positive
definite, so the precision was invented.

**Fix (2026-09-27, atsw-gui).**

- Before trusting `fdhess`, `est` checks it with a plain Cholesky.
- A neighbour that `objcfunc` refuses (non-invertible, non-stationary, Q not
  positive definite) means the optimum is on the boundary, where no
  unrestricted Hessian exists.
- In either case the BFGS factor that `raxopt` left is used. The report
  says so and says why: `Standard errors: bfgs (fdhess: the Hessian is not
  positive definite)` / `(… on the boundary …)`. Otherwise it reads
  `Standard errors: fdhess`.
- The `choldcp` status no longer goes through `*ifault`.
- §3d now pins the correlation and that statement: t(q[2,1]) = −0.95.

**The port, aligned (2026-09-27).** `estimate.standard_errors` now does what
the C and drvarma do:

- It counts the neighbours the likelihood refuses, which is the boundary check.
  The sentinel 1.0 alone could not be told apart from a real value.
- When fdhess cannot be used, it falls back to the BFGS Hessian `fit`
  now keeps (`Fit.bfac`, `Fit.fk`). The reason goes in
  `StdErrors.method`, and the report prints it as `Standard errors: …`.
  `ifault` is 0 then.
- It falls back only if the search built that Hessian. raxopt starts it at
  the identity, so a search that stopped at step 0 has none. Then the
  standard errors stay NaN, `ifault` is 2 (not PD) or 3 (boundary), and
  `method` starts with "none". The C engines gained the same rule
  (`EST_SE_NONE_*`).

`tests/test_stderr.py::test_ridge_falls_back_to_bfgs_and_says_why` (slow)
runs the §3d ridge.

---

## BUG-57. The per-series Ljung-Box subtracted the links' weights and the expanded orders, not the free coefficients of the series' own noise — **FIXED 2026-10-11**

**What was wrong.** `school.npar_for_series` corrected series i's Ljung-Box
by two things that are not what the C uses:

- the `cast_us` p + q, the orders after the factors are multiplied out,
  not the coefficients estimated;
- the weights (s + 1) + r of every link that feeds the series.

The C's per-series Ljung-Box became rule L1 on 2026-10-11 (atsw-gui PR #22,
drvec BUG-42, `diag_npar_ser` in `drtran.c`): only the free phi_i and
theta_i of the series' own noise count, as estimated and read off the slot
table. A slot that is fixed, shared or tied by the .cns does not count, and
neither does an ARMA that the .pre fixes. The links' weights are not
coefficients on the residual's own lags, which is why they are left out. The
same rule applies in art and fue, which subtract p + q.

**Fix.** `npar_for_series` counts the FREE slots named `phi_{i}[…]` and
`theta_{i}[…]` in `fit.slots`, or in `build_slots(cast_spec)` when the fit is
unconstrained. The fix reaches `noise_adequacy` and `plot_residuals` (MCP).

**Also from that PR, with nothing to change here.** The line search's
give-up branch now returns the objective at the point it returns (drvec
BUG-41). drtran uses `drvarma._qnewt`, which drvarma-python fixes (its
BUG-0016). The multivariate Hosking with k and Lütkepohl's JB do not apply:
the port's `.out` has no multivariate residual block.

Test: `tests/test_bank_mtram.py::test_the_noise_correction_uses_the_series_own_parameters`
now requires the count to equal the free `phi_1`/`theta_1` slots.

## BUG-65. Three CLI tests read the canonical `.pre` files without `needs_cases`, and fail wherever those files are missing — **FIXED 2026-11-13**

**What is wrong.** `tests/test_cli.py` points `CASES` at
`drtran/tests/cases` (the C repository's, next to this one), and eight of its tests carry the
`needs_cases` marker that skips them when the files are not there. Three do
not, and need the files all the same:

- `test_estwin_is_the_same_option_as_R` expects "needs a horizon", which comes
  only after the files are opened;
- `test_prewhiten_only_reports_and_does_not_estimate` and
  `test_the_report_carries_the_variation_columns_and_the_decomposition` assert
  that the run succeeds.

**How it was found.** The clean-install test of atsw 2.1.0 (2026-10-30, ten
distributions in podman, drtran 0.2.6 from PyPI): the three fail in all ten
with `drtran: cannot open …/drtran/tests/cases/ES_CPI_m10.pre`.

**What it costs.** Nothing to a user: it is the test suite, not the package.
But the suite is red on every machine but one, which hides a real failure
among three known ones.

**Fix.** `@needs_cases` on the three. The `.pre` files are not in the repo,
so they cannot ship with the tests: where they are missing the three skip, as
the other eight do.

Repro: `scripts/repro_test_cli_sin_needs_cases.py` (exits 1 while open).

---

## BUG-68. `check_scale` measures the LEVEL of the stationary series, not its spread: with d = 0 it calls a fine scale "huge" and advises a factor that would ruin it — **FIXED 2026-11-15** (0.2.7)

> Numbers 68 and 69 continue the series shared with `drvec` (its last is
> BUG-67, in atsw-gui `engines/drvec/docs/BUGS.md`).

**What is wrong.** `pre.check_scale` takes the median of |w|, `w` the
stationary series. With d = D = 0, `w` is the transformed level itself, so the
median is the level, not how much the series moves — and the docstring's own
argument (the finite-difference step against the size of the signal) is about
how much it moves. A series about 1000 in levels with `refactor = 1` moves by
~1 per period, the comfortable scale the docstring aims at, and gets:

```
NIVELES: the stationary series is huge (typical |w| = 1e+03 with refactor=1).
Rescaling UP would make it worse, which the old advice did unconditionally.
Regenerate the .pre with refactor=0.001 — DIVIDING.
```

`refactor = 0.001` would make it move by ~0.001, where the gradient stops
seeing it. The same with art's `refactor = 100` (art BUG-0257): a series about
100 in levels gets "huge, regenerate with refactor=0.01", and the diagonal fit
on the same files matches fue to −6.6e-08 in 2 iterations. With lambda = −1
and a level of 10 000 the measure says 0.01 and advises 10 000, when the
spread is 1.2e-4 and the factor that brings it to ~1 is 10⁶. And it measures
on `stationary_series`, which is not fue's Box-Cox (BUG-69).

**How it was found.** The suite review of 2026-11-15: a model built by art in
levels (lambda = 1) and loaded into mtram.

**What it costs.** The advice is wrong in both directions, and contradicts
art's convention, so the analyst gets two programs telling them opposite
things about the same file. Where it matters — lambda < 0, high levels — it
points the right way but by the wrong amount.

**Fixed (2026-11-15).** `check_scale` is `fue.scale.check_scale`: two measurements, on
fue's transform: the spread of `w` (safe band 0.1 to 1000; failures start a
decade beyond on each side) and, with d = 0, the level-to-spread ratio (marginal
at 10⁶, fails at 10⁸ whatever the factor: the advice there is to change the
series' units or to difference, not a factor). The recommended factor comes
from the same function art uses to write it (art BUG-0257), restricted to what
the file format can hold. And a third check when a system is loaded: series
that carry different factors (see the note below).

**Measured on the standard case.** Two log series with `refactor = 100`,
d = 0 and a mean — the suite's norm — get "huge (typical |w| = 461) ...
regenerate with refactor=0.1", and the same series at `refactor = 1` get no
warning: the check has it backwards on the case it was written for.

Repro: `scripts/repro_check_scale_mide_el_nivel.py` (exits 1 while open).

---

## BUG-69. `school.stationary_series` transforms with y^lambda and fue with (y^lambda − 1)/lambda: for lambda not 0 or 1 Brajín's R² comes out negative — **FIXED 2026-11-15** (0.2.7)

**What is wrong.** `r2_brajin` (A.28) is 1 − SS(a)/SS(w). The residuals are in
fue's scale, `refactor·(y^λ − 1)/λ`; `w` comes from `stationary_series`, which
uses `refactor·y^λ`. The two differ by a factor 1/λ² in variance, so with
λ = ±0.5 the denominator is four times too small and R² = 1 − 4(1 − R²):

```
lambda = 1  : R2 from 0.4999 to 0.6558
lambda = 0.5: R2 from -0.9968 to -0.3745
```

Same data, same network (Yₜ = 0.5Yₜ₋₁ + 0.4Xₜ₋₁ + aₜ in logs, about 100), same
fit otherwise: the gain, the likelihood ratio and the variance test agree
between the two runs; only the R² is wrong. With λ = 0 and λ = 1 the two
transforms differ by a constant (λ = 1: fue uses y, not y − 1), which the
differencing or the mean removes, and that is why it was never seen.

**How it was found.** The same review, looking for every place that applies
its own Box-Cox: art BUG-0259 is the same mistake in art's mu seed.

**What it costs.** mtram prints a negative R² and a "transition" between two
negative numbers for any lambda outside {0, 1}; and `check_scale` (BUG-68)
measures on this series.

**Fixed (2026-11-15).** `stationary_series` is `fue.scale.stationary`: fue's
transform (the C's), not a local one. The R² with lambda = 0.5 is 0.5008 →
0.6564, the 0.4999 → 0.6558 of lambda = 1.

Repro: `scripts/repro_stationary_series_boxcox.py` (exits 1 while open).

---

## BUG-70. mtram presents in the engine's units: the forecast's "s.e.(%)" is a percentage only at `refactor = 100` with logs, and a gain between two series carries the ratio of their factors — **FIXED 2026-11-15** (0.2.7)

**What is wrong.** Each `.pre` carries its own rescaling factor, and the joint
model is built in w = factor·BoxCox(z). What mtram prints is in those units,
whatever the factors are:

```
A: refactor Y=100, X=100:  gain = +0.449556   forecast s.e.(%) at h=1 = 0.5457
B: refactor Y=1,   X=1:    gain = +0.449556   forecast s.e.(%) at h=1 = 0.0055
C: refactor Y=100, X=1:    gain = +44.955568  forecast s.e.(%) at h=1 = 0.5457
```

The three are the same data and the same fit (the likelihood in the units of
y agrees to the third decimal). Also in engine units, with nothing saying so:
the transfer omegas and the impulse weights ("en la escala transformada"), the
mean in the equation (`Nₜ − 460.619`, and 10010.721 for a series about 100 in
levels: art BUG-0258), the "s.e.(%)" of a series in levels (54.6 for a
standard error of 0.55 units), and `school.dead_time_suspect`, which tests the
leading weight against −1 when the value the long-run restriction leaves is
−factor_Y/factor_X.

**How it was found.** The audit of the whole ladder, 2026-11-15: seven scale
scenarios through fue, mtram and sima, with the wheels' C engines and with the
pure-Python ones (the two agree).

**What it costs.** It needs no odd input: atsw-gui's GUI writes factor 1 for
every new series and art writes 100, so files of both kinds meet. An
elasticity read 100 times off, with its t-statistic intact, looks like a
result. atsw-gui's `gui/drtran` already converts (`pagina.c:27-30`: a transfer
omega by factor_X/factor_Y, deterministics and the mean by 1/factor_Y, sigma in
% only with logs, `log(var_i/var_j)` shifted); mtram is the one that does not.

**Fixed (2026-11-15).** Through `fue.scale`: the forecast's s.e. is a
percentage with logs whatever the factor, and in the transformed series' units
otherwise, and says which; when the two series of a link do not share factor
and lambda the gain is also given in each series' units, with what it is (an
elasticity, % per unit, ...), next to the engine's figure; `dead_time_suspect`
tests the weight in those units; and `load_pre` says that the files do not
share a factor. The engine's tables stay in the engine's units: they mirror
the C's `.out`.

Repro: `scripts/repro_presentacion_en_unidades_del_motor.py` (exits 1 while open).

---

# Rodaje de la práctica 7 (noviembre 2026): BUG-71 a BUG-88

Encontrados en el uso de un curso: once grupos de alumnos construyeron funciones de transferencia del WTI sobre el IPC de varios países, con mtram 0.2.7 y con el motor en C del taller ATSW. Todos los datos están en `tests/data/p07/`. Los casos de clase son copias de `ES_CPI_m10.1.pre` y `WTI_ar1.1.pre` de la raíz (`es_cpi_m10_clase.pre`, `wti_ar1_clase.pre`), porque en la raíz `*.1.pre` está ignorado y en un clon limpio no existen. Los demás son `.pre` de las entregas, copiados como datos con un nombre neutro. Los grupos se citan por número. Cada repro está en `scripts/repro_p07_*.py`, corre desde cualquier directorio y sale con 1 mientras el defecto exista, con 0 cuando está arreglado y con 2 si no puede ni correr (un fichero o el binario que faltan): un 1 por esa razón parecería un defecto abierto. Lo común va en `scripts/_p07.py`, que también busca el binario del C (`DRTRAN_C`, o `$ATSW_SRC/atsw-gui/engines/drtran/bin/drtran`, o `$ATSW_SRC/drtran/bin/drtran`).

| BUG | Paquete | Qué | Gravedad |
|---|---|---|---|
| 71 | mtram | La puerta N0 no cuadra con ifadf: `_en_muestra_comun` cuenta las pérdidas como d + D·s | alta — **FIXED** |
| 72 | mtram | `overfit` arranca de las semillas y sin el `.cns`: LR negativos y g.l. falsos | alta — **FIXED** |
| 73 | drtran, C y mtram | Los pesos fijados cuentan como g.l. en la adecuación y en el LR contra el modelo sin enlace | alta — **FIXED** |
| 74 | drtran C | La cabecera del `.out` rotula salida y entrada por el orden de los ficheros, no por la red | alta |
| 75 | drtran C (y Python) | Un `q[i,j]` fijado que deja Q no definida positiva da logL = 0, una tabla «normal» y un segfault | alta |
| 76 | mtram | `evaluate` no admite restricciones y no escribe fichero | media |
| 77 | drtran y mtram | `evaluate` recorta por posición, no por fecha, y reestima las entradas sin decirlo | media |
| 78 | mtram | BUG-70 no llegó a `impulse_response`: la ganancia sale en las unidades del motor | media |
| 79 | mtram | `write_inp` pisa su propio fichero y del modelo conjunto no queda `.out` | media |
| 80 | mtram | Aviso falso «revisa el signo» con denominador, y la ganancia rotulada «omega(1)» | media |
| 81 | mtram | `estimate` devuelve una orden dirigida a un modelo concreto («[Claude: …]») | media |
| 82 | mtram (school) | `refine_link` dice «se cortan» de pesos que no se cortan | media |
| 83 | mtram (school) | «SARIMA multiplicativo, NO ESTACIONARIA» con un AR estacional estacionario y D = 0 | baja |
| 84 | mtram | La CCF de `identify_link` llega a ±12 y el texto cita retardos hasta 24; sin `path` | baja |
| 85 | mtram | `diagnose` da una sola Q del ruido, la Q(24); la figura da otra, sin p | baja |
| 86 | drtran C | Las fechas de los residuos del `.out` son relativas (1/1) | baja |
| 87 | drtran (C y Python) | Con μ fijada a 0 en el `.pre`, ningún aviso aunque la media residual tenga t = 4,8 | baja |
| 88 | mtram | El convenio de signo de ω (Box y Jenkins) no se dice ni en las instrucciones ni en la salida: la tabla y la ecuación parecen contradecirse | media |

**No son defectos (comprobado):**
- **Los números del signo de ω.** La tabla da `omega1[1] = −0,0107` y la ecuación `+0,0107·B`, y son coherentes: drtran usa el convenio de Box y Jenkins, ω(B) = ω0 − ω1B − …, y la ecuación es el mismo polinomio desarrollado. Lo que sí es un defecto es que mtram no lo diga en ningún sitio visible: BUG-88.
- **El LR = 0 de España en `overfit` s+1 y r+1.** Con ese WTI, δ ≈ −0,01 desde cualquier semilla y con la misma ℓ: es el óptimo.
- **El «ℓ = −714 frente a 276» de un grupo.** Sale de dos sesiones con otra escala: 990,1 = 215·ln 100.
- **El cambio de la ℓ del WTI según el IPC que lo acompaña.** Es la muestra común, recortada a propósito.

**Sin reproducir:**
- **Los tiempos de espera:** `load_pre(check)` de más de 10 minutos, y `refine_link(smax=6)` y `evaluate` por encima de 60 s. En Linux todo tarda menos de 6 s, también con el `.pre` que se colgó (`scripts/repro_p07_tiempos.py`). Se sospecha la plataforma de los alumnos, Windows con las ruedas sin el motor compilado. Para confirmarlo hay que ejecutar en esa máquina `python -c "import drvarma._engine as e; print(e.engine_backend())"`. Propuesta: que `load_pre` informe del backend de fue y drvarma, y que cada herramienta diga cuánto ha tardado. **Ver BUG-91 (19-dic-2026): el cuelgue de `load_pre` en Windows era la carga de una DLL mientras el servidor lee stdin, no la rueda.**
- **El +11,4 de N0 con D = 1 y la entrada sin D (un grupo).** Tres variantes de D = 1 cuadran a 1e-7.

## BUG-71. La puerta N0 no cuadra con factores ifadf: `_en_muestra_comun` cuenta las pérdidas como d + D·s — **FIXED 2026-11-27**

**Qué es.** Desde 963c335, `_muestra_comun` cuenta bien la muestra común por el grado del polinomio de diferenciación. Pero `_en_muestra_comun` (`mcp_server.py:604-606`) sigue calculando las pérdidas como `d + D·freq`. Con ∇·(1−√3B+B²)·(1−B+B²), que tiene grado 5, cree que se pierde una observación. Recorta así la salida a 212 observaciones (207 útiles), cuando ya estaba en la muestra común de 211. Es BUG-5 reabierto por una tercera puerta.

Hay un defecto asociado en la misma salida. Cuando hay recorte, se reestima una copia (`deepcopy`), y `_certificado` compara los coeficientes del fichero consigo mismos. Por eso el bloque dice a la vez «Aquí no lo eran» (el hueco) y «reestimarlos no movió nada».

**Reproducción.** `python3 scripts/repro_p07_puerta_ifadf.py`
```
grado de diferenciación  salida=5  entrada=1
muestra común = 211;  la salida queda con 212 obs -> 207 útiles   (esperado: 211)
puerta: Diferencia con la suma: **+1.87e+00**
con la salida entera: suma fue = -737.592196  diagonal = -737.592197  dif = -3.51e-07
certificado contradictorio (hueco > 0 y 'no movió nada'): True
```

**Qué cuesta.** Todo IPC con raíces estacionales sueltas recibe un «No sigas» en N0, y hay que cambiar el univariante contra lo que dice el MEG. Pasó en tres grupos, con Italia, Portugal y Alemania; el +1,87 es exactamente la cifra de uno de ellos. El residuo de +0,524 que dejó anotado el arreglo de agosto (la ficha BUG-0017 de art) es probablemente esto mismo.

**Arreglo propuesto.**
- `perdidas = len(differencing_poly(m)) - 1` en `_en_muestra_comun`.
- Que `_certificado` compare contra el modelo reestimado.
- Ampliar `test_common_sample_counts_ifadf.py` con la identidad completa sobre `tests/data/p07/ipc_ifadf_f1f2.pre` y `WTI_ar1.1.pre`.

### Fixed (2026-11-27)

- `_en_muestra_comun` cuenta las pérdidas por el grado del polinomio de
  diferenciación (`differencing_poly`), como `_muestra_comun`. Sobre
  `ipc_ifadf_f1f2.pre` y el WTI de clase la salida queda con 216 obs (211
  útiles, la muestra común) y la puerta cuadra a −3,5e−07.
- `_certificado` compara los coeficientes del fichero con los del modelo que
  la puerta REESTIMÓ (la copia recortada, cuando la hay), no con los del
  fichero otra vez.
- `scripts/repro_p07_puerta_ifadf.py` sale con 0; `tests/test_bug71_72_p07.py`.

## BUG-72. `overfit` arranca de las semillas por defecto y sin las restricciones: LR negativos, veredictos cambiados y g.l. falsos — **FIXED 2026-11-27**

**Qué es.** `_fit_variant` (`mcp_server.py:2737-2754`) tiene dos fallos:
- construye la tabla con `build_slots(cs)`, sin las restricciones que `estimate` guardó en `_TABLES`;
- siembra con `x0_full`, que son las semillas univariantes con la transferencia a cero, y no con el óptimo actual más el parámetro nuevo a cero.

Las consecuencias son tres. Un modelo ampliado que anida al actual puede quedarse en un óptimo peor, y dar un LR negativo. Ese LR negativo se presenta como «EXPERIMENTO FALLIDO». Y con pesos fijados, la ampliación los libera todos y lee el LR con 1 g.l.

**Reproducción.** `python3 scripts/repro_p07_overfit.py`, con los datos de `tests/data/p07/`.
```
(0,1,1) logL actual = -643.064562
  overfit: logL = -644.981986   LR = -3.835  (1 g.l.)  p = 1.0000
  r+1 desde el óptimo actual: logL = -641.097219  LR = 3.935
(0,4,0) con omega1[2] = omega1[3] = 0: 19 libres
  variante s+1 de overfit: 22 libres   (overfit dice 1 g.l.)
```
Arrancando bien, r+1 da p ≈ 0,047 («aporta»), donde la herramienta dijo «fallido».

**Qué cuesta.** Formas confirmadas o rechazadas por un óptimo local, en dos grupos. Uno de ellos hizo el sobreajuste a mano al ver que no se respetaba el `.cns`.

**Arreglo propuesto.**
- Copiar las restricciones de la sesión a la tabla ampliada; los nombres de las ranuras coinciden.
- Sembrar con `f0.x` por nombre y el parámetro nuevo a 0, de modo que logL(ampliado) ≥ logL(actual) por construcción.
- Contar los g.l. como `t1.n_free − t0.n_free`.
- Si aun así sale LR < 0, decir que ha fallado el optimizador.

### Fixed (2026-11-27)

- `_fit_variant` hereda del modelo de la sesión sus restricciones (la tabla
  que `estimate` guardó en `_TABLES`, copiada por nombre: fijados,
  compartidos, productos y combinaciones) y su óptimo como semilla, con el
  parámetro nuevo a cero. El ampliado arranca en el modelo actual, así que
  logL(ampliado) >= logL(actual) por construcción.
- Los g.l. del LR son `t1.n_free − t0.n_free`, y un LR < 0 se dice como fallo
  del optimizador («EXPERIMENTO FALLIDO»), sin leerlo.
- En el repro, Italia (0,1,1): r+1 da LR = 3,935 (p = 0,047, «aporta»), donde
  daba −3,835; con `omega1[2] = omega1[3] = 0`, la variante s+1 conserva los
  dos ceros y tiene un parámetro libre más, leído con 1 g.l.
- `scripts/repro_p07_overfit.py` sale con 0; `tests/test_bug71_72_p07.py`.

## BUG-73. Los pesos fijados cuentan como grados de libertad en la Q de adecuación y en el LR contra el modelo sin enlace — **FIXED 2026-11-27**

**Qué es.** Los g.l. del enlace salen de la forma nominal, (s + 1) + r, y no de las ranuras libres. Los parámetros FIXED, ALIAS, PRODUCT y LINCOMB se descuentan como si fueran libres.

**Reproducción.** `python3 scripts/repro_p07_gl_pesos_fijados.py`, con s = 3 y `omega1[2] = omega1[3] = 0`.
```
parámetros LIBRES del enlace: 2
Q de adecuación: 25 retardos, descuenta 4 (esperado 2) -> Q(21) = 28.523, p = 0.1259
LR contra el diagonal (mtram): 4 g.l. (esperado 2)
```
El C da lo mismo: «Q(21) = 28.5233 [25 lags - 4 parameters of nu(B)]».

**Código.** `src/drtran/diagnose.py:142`, `src/drtran/mcp_server.py:1894` (el LR) y `drtran.c:910` (en los dos repos de C).

**Qué cuesta.** Un rechazo falso de la adecuación con p = 0,048 en Francia, porque la Q quedó con 13 g.l. habiendo 3 pesos libres de 12. También g.l. mal contados en Irlanda y en Italia, en dos grupos. Cuanto más se poda el numerador, que es lo que se pide, más conservador sale el LR y más liberal la adecuación.

**Arreglo propuesto.** Contar las ranuras `omega<k>[*]`/`delta<k>[*]` con `kind == FREE`, en Python, en el C y en el LR de mtram. Añadir un test con un `.cns` que fije pesos.

### Fixed (2026-11-27)

- **El C** (atsw-gui/engines/drtran, davidesg/atsw-gui#225): `link_npar_free`
  cuenta las ranuras `omega<j>[k]`/`delta<j>[k]` libres. El repo `drtran`
  está archivado y no se toca.
- **El porte:** `diagnose.link_free_params` y `transfer_free_params`, con la
  tabla de ranuras del ajuste (`Fit.slots`), en `transfer_adequacy`,
  `calibrate` y el LR de mtram contra el diagonal.
- En el caso del repro: Q(23) = 28,523, p = 0,1966 en el C y en Python
  (antes Q(21), p = 0,1259), y el LR de mtram con 2 g.l. (antes 4). Sin
  `.cns` no cambia nada. En el m6, el enlace 3 pasa de Q(13) a Q(14).
- El repro lee ahora el LR de la salida de `estimate`, no lo calcula.
  `tests/test_bug73_gl_pesos_fijados.py`.

## BUG-74. La cabecera del `.out` del C rotula «Output (Y)» al primer fichero, no a la salida de la red — **FIXED 2026-11-27**

**Qué es.** `Output (Y)` es `argv[optind]`, es decir, el primer `.pre`, y no mira el `-n .dag`. La línea `Series : 2 (1 output + 1 input(s))` tampoco tiene sentido en una red. La estimación del mismo `.out` sí es la correcta.

**Reproducción.** `python3 scripts/repro_p07_cabecera_out.py`
```
cabecera: Output (Y) = WTI_ar1.1.pre
red     : ES_CPI <- WTI
```

**Código.** `atsw-gui/engines/drtran/src/drtran.c:3962-3965` (el `.out`) y `:3820` (la consola). En el repo `drtran`, `src/drtran.c:4386` y `:4266`. El puerto Python no escribe esta cabecera.

**Qué cuesta.** Un grupo dio su caso de España por «invertido» y lo sacó de la comparación, cuando era su mejor fila (g = 0,027).

**Arreglo propuesto.** Con `-n`, que la cabecera liste la red («Network: ES_CPI <- WTI»); sin `-n`, que diga «Output (Y) = first file».

### Fixed (2026-11-27)

- **El C** (atsw-gui/engines/drtran): con `-n`, la cabecera del `.out` y la de
  la consola escriben «File k : ruta» por fichero y la red («Network : ES_CPI
  <- WTI»), y «Series : 2 (a network of 1 link(s), from red.dag)». Sin `-n` no
  cambia, porque ahí el primer fichero sí es la salida. El GUI atsw, que saca
  las rutas de esas líneas (`casos_gui.c`, `lee_cabecera`), acepta también
  «File ». La batería del C lo comprueba (sección 20).
- El puerto no escribe esta cabecera: no cambia.

## BUG-75. Un `q[i,j]` fijado en el `.cns` que deja Q no definida positiva no se rechaza: logL = 0, una tabla entera y segfault — **FIXED 2026-11-27**

**Qué es.** Q va relativa a la serie 1: Q[1,1] = 1 y Q[2,2] = var2/var1. Con el WTI como serie 1 y el IPC como serie 2, Q[2,2] ≈ 0,001, así que cualquier |q[2,1]| > 0,03 es imposible. `read_constraints` no lo comprueba. El `.out` escribe «NO CONVERGENCE AFTER 0 ITERATIONS / unknown / ifault = 1», `Log-likelihood = 0.000000` y una tabla con errores típicos 0, sigue con la IRF y muere en `File_PlotSer` (`diagnose.c:504`). El puerto Python devuelve `loglik = -inf` sin mensaje. El significado de un `q` fijado depende del orden y de la escala de los ficheros, y no está escrito.

**Reproducción.** `python3 scripts/repro_p07_q_fijada_no_definida.py`
```
q[2,1] = 1      rc =  -11  logL = 0.000000  *** NO CONVERGENCE *** AFTER 0 ITERATIONS
q[2,1] = 0.01   rc =    0  logL = -730.270862  CONVERGENCE OBTAINED AFTER 37 ITERATIONS
```

**Qué cuesta.** Tres corridas perdidas de un grupo, que el taller archivó como normales.

**Arreglo propuesto.**
- Al leer el `.cns`, comprobar que la Q inicial es definida positiva y, si no, rechazarla diciendo el rango admisible y que q es relativa a var1.
- Si la verosimilitud inicial no se puede evaluar, salir con rc ≠ 0, sin tabla.
- En el taller, tratar como fallida una corrida con `ifault` o rc ≠ 0.
- En Python, un mensaje en lugar de `-inf`.

### Fixed (2026-11-27)

- **El C** (atsw-gui/engines/drtran): `start_q_admissible` comprueba antes de
  estimar, por Cholesky, que la Q de partida es definida positiva. Si no lo es,
  escribe en el `.out` y en stderr el rango admisible de cada `q[i,j]`
  (|q| < sqrt(Q[i,i] Q[j,j])), la correlación que implica y que Q va relativa
  a la serie 1, y sale con rc = 12, sin tabla. Además, si la verosimilitud no
  se puede evaluar en el punto de partida por otra razón (`est` vuelve sin
  iterar y con `ifault`), sale también con rc = 12, sin tabla. La batería del
  C lo comprueba (sección 19).
- **El puerto**: `fit` lanza `StartNotAdmissible` (un `ValueError`) con el
  mismo texto, en lugar de devolver `loglik = -inf`.
- Con q[2,1] = 0,01, dentro del rango, los dos dan logL = −730,270862.
- **Queda fuera:** que el taller trate como fallida una corrida con rc ≠ 0 es
  del taller del curso, no de estos repos. Y las semillas de log(var_i/var_1)
  no coinciden entre el C y el puerto (BUG-89), así que el rango admisible
  que se informa difiere en el tercer decimal.

## BUG-76. `evaluate` reestima con todos los pesos libres (no admite el `.cns`) y no escribe nada — **FIXED 2026-11-27**

**Qué es.** `evaluate` (`mcp_server.py:3117-3133`) llama a `fixed_window_fit` y a `rolling_evaluation` sin `slots`, sin la tabla de `_TABLES` y sin un `cns_path`. Evalúa otro modelo que el adoptado y no lo dice. Tampoco escribe fichero, aunque `evaluate.write_rolling_csv` existe. La librería ya admite las restricciones (`slots_of=`, `slots=`).

**Reproducción.** `python3 scripts/repro_p07_evaluate_cns.py`
```
adoptado: omega1[2] = omega1[3] = 0, 19 libres
evaluate estimó: 21 libres, omega1[2] = -0.000739, omega1[3] = -0.002068
evaluate admite cns_path: False      ficheros escritos por evaluate: ninguno
```

**Qué cuesta.** La parte 3 de un grupo evaluó otro modelo para Irlanda, y ninguna evaluación de ningún grupo se puede verificar.

**Arreglo propuesto.** Usar `_TABLES[name]` por defecto, o un `cns_path`, y añadir un `path=` que escriba `write_rolling_csv` y devuelva la ruta.

### Fixed (2026-11-27)

`evaluate` evalúa el modelo adoptado: hereda las restricciones de la tabla
que guardó `estimate` (su `.cns`), o lee las de un `cns_path`. Escribe los
errores por origen con `write_rolling_csv` (en `path`, o por defecto en el
directorio temporal, como las figuras) y devuelve la ruta en el informe, que
dice también cuántos parámetros van fijados o atados.

## BUG-77. `evaluate` recorta cada serie por posición, no por fecha, y reestima las entradas sin decirlo — **FIXED 2026-11-27**

**Qué es.** `truncate(specs, n)` (`evaluate.py:37-60`) se queda con `ts.data[:n]` de cada `.pre`. Si las series empiezan en fechas distintas y acaban en la misma, como Portugal desde 2010:01 y el WTI desde 2002:01, `estimate` funciona, porque el cast alinea por el final. En cambio, las ventanas de `evaluate` terminan en fechas distintas y el cast las rechaza: «ES_CPI ends 12/2017 and WTI ends 12/2009». Dentro de `rolling_evaluation` el error se traga en cada origen (`evaluate.py:124-130`). Además, `fixed_window_fit` reestima también el modelo de la entrada en la ventana, y el informe no lo dice.

**Reproducción.** `python3 scripts/repro_p07_evaluate_ventana.py`, con ES de 2010:01 a 2019:12 frente al WTI completo: `estimate` da ℓ = −388,42 y `evaluate(window=96)` da ValueError.

**Qué cuesta.** Un grupo tuvo que escribir un CSV desde 2010 para evaluar Portugal, que es justo el caso que pide el curso.

**Arreglo propuesto.** Contar `window` sobre la salida, o sobre la muestra común, y recortar cada serie hasta esa fecha final. Que el informe diga que se reestiman las entradas y que la entrada futura se prevé.

## BUG-78. BUG-70 no llegó a `impulse_response`: la ganancia sale ×100 sin aviso cuando los factores difieren — **FIXED 2026-11-27**
### Fixed (2026-11-27)

`evaluate.truncate` corta cada serie en la FECHA de la observación `window`
de la salida (con un final común, nobs_i − (nobs_salida − window)), no en la
misma posición. Con muestras iguales, el único caso del C, no cambia nada. El
informe dice hasta qué fecha llega la ventana, que en ella se reestima todo
el modelo conjunto (también el de cada entrada) y que la entrada futura se
prevé con su modelo.

## BUG-78. BUG-70 no llegó a `impulse_response`: la ganancia sale ×100 sin aviso cuando los factores difieren

**Qué es.** `estimate` da la ganancia en las unidades de cada serie desde la 0.2.7. Pero `impulse_response` (`mcp_server.py:3004-3022`) y `plot_impulse_response` (`:1655-1670`) no pasan por `fue.scale`. La propia herramienta provoca el escenario: el aviso de `load_pre` pide factor 100 para la serie pequeña, y el taller escribe factor 1. `overfit` también imprime ω en las unidades del motor.

**Reproducción.** `python3 scripts/repro_p07_escala_irf.py`
```
estimate, en las unidades de cada serie: +0.027146
impulse_response, ganancia:              +2.714640   ¿dice en qué unidades? False
```
El repro de BUG-70 no lo ve, porque solo mira `estimate` y `forecast`.

**Qué cuesta.** Lecturas ×100 en dos grupos, justo en la herramienta donde se busca la respuesta.

**Arreglo propuesto.** La misma conversión ω·factor_X/factor_Y en `report_irf` y `plot_irf`. Ampliar `repro_presentacion_en_unidades_del_motor.py`.

### Fixed (2026-11-27)

`impulse_response` y `plot_impulse_response` aplican a nu_k, a la acumulada,
a la ganancia y a sus errores típicos el mismo factor que `estimate`
(`_cruce`, `fue.scale.display_cross`) y dicen en qué unidades van; la
ganancia coincide con la de `estimate` en las unidades de cada serie. `overfit`
dice que sus omega van en las unidades del motor y por cuánto se multiplican.

## BUG-79. `write_inp` pisa el fichero que escribió antes, y del modelo conjunto no queda `.out` — **FIXED 2026-11-27**

**Qué es.**
- **El defecto:** `next_inp_path` (`pre.py:296-314`) pone siempre el sufijo `.1`, sin mirar si el fichero existe. Dos formas candidatas, o dos países que comparten el WTI, escriben el mismo `X.1.inp`, y el segundo borra el primero.
- **La carencia:** ninguna herramienta de mtram escribe el `.out` del modelo conjunto, aunque la CLI sí lo hace (`-m NAME`, `cli.py:794`). `write_inp` tampoco guarda la red.

**Reproducción.** `python3 scripts/repro_p07_ficheros_conjunto.py`
```
escritos dos veces con contenido distinto (el segundo pisó al primero):
   ES_CPI_m10.1.1.inp   WTI_ar1.1.1.inp
¿algún fichero lleva la transferencia? False      .out del modelo conjunto: ninguno
```

**Qué cuesta.** Trabajo perdido en un grupo, y transferencias que no se pueden verificar en tres. Las cifras solo quedaron copiadas en los registros.

**Arreglo propuesto.** Buscar el primer sufijo libre, como hace fue. Añadir un `path=` en `estimate` y `diagnose`, o una herramienta `write_out`, que escriba NAME.out en el formato de la CLI. Guardar la red (`.dag` o `.json`) junto a los `.inp`.

## BUG-80. Con denominador, `estimate` avisa «revisa el signo» sin motivo y rotula la ganancia «omega(1)» — **FIXED 2026-11-27**
### Fixed (2026-11-27)

- `next_inp_path(..., free=True)` busca el primer sufijo libre, como fue:
  la segunda escritura del mismo bloque va a `.2.inp` y no pisa la primera.
  `write_inp` lo usa.
- `write_inp` deja además el modelo conjunto: `NAME.out` (la tabla de
  parámetros, la respuesta al impulso y la adecuación de cada enlace, como la
  CLI con `-m`), `NAME.dag` (la red) y `NAME.cns` (las restricciones que lo
  apartan del de defecto, `slots.write_cns`). Ninguno pisa uno anterior, y
  `drtran-py <los .pre> -n NAME.dag -c NAME.cns` reproduce la verosimilitud.

## BUG-80. Con denominador, `estimate` avisa «revisa el signo» sin motivo y rotula la ganancia «omega(1)»

**Qué es.** `_splice_transfer` (`mcp_server.py:2118-2125`) compara ω(1) con la ganancia sin mirar `lk.r`. Con r ≥ 1 la ganancia es ω(1)/δ(1), y la diferencia es la que debe haber. `_what_the_transfer_bought` (`:1829`, `:1832`) escribe «GANANCIA = omega(1)» también en ese caso.

**Reproducción.** `python3 scripts/repro_p07_aviso_denominador.py`, con España en la forma (0,0,1): ω0 = 0,0168, δ = 0,456 y una ganancia de 0,0309. Sale «⚠ la suma de los coeficientes (0.016795) no es la ganancia (0.030856): revisa el signo».

**Qué cuesta.** Dos grupos se pusieron a buscar un error de signo inexistente, en la forma que el enunciado pide comparar.

**Arreglo propuesto.** Comparar con ω(1)/δ(1), o no comprobar nada con r > 0, y rotular «omega(1)/delta(1)».

### Fixed (2026-11-27)

Con r ≥ 1 la comprobación compara la ganancia con omega(1)/delta(1), con
delta(1) = 1 − δ1 − … (convenio de Box y Jenkins), y el rótulo dice
«GANANCIA = omega(1)/delta(1)». España (0,0,1): 0,030856 = ω0/(1 − δ1), sin
aviso.

## BUG-81. `estimate` devuelve una orden dirigida a un modelo concreto: «[Claude: muestra el bloque … TAL CUAL]» — **FIXED 2026-11-27**

**Qué es.** La primera línea del valor que devuelve `estimate` (`mcp_server.py:2444-2445`, la variable `head`) es una instrucción al asistente, con su nombre, dentro del resultado de la herramienta.

**Reproducción.** `python3 scripts/repro_p07_instruccion_al_modelo.py`

**Qué cuesta.** Los asistentes guardan la salida, y la orden acaba en las entregas (tres ficheros de un grupo). Además, nombra a un asistente cuando se usan otros, y es texto dirigido al modelo dentro de un resultado, un patrón que conviene no normalizar.

**Arreglo propuesto.** Quitarla. Si hace falta, ponerla en las instrucciones del servidor sin nombrar ningún modelo.

### Fixed (2026-11-27)

`estimate` ya no empieza con una orden a un asistente: empieza por el bloque.
Que ese bloque se presente tal cual lo dice la regla 1 de las instrucciones
del servidor, sin nombrar ningún modelo.

## BUG-82. `refine_link` dice «se cortan» de pesos que no se cortan — **FIXED 2026-11-27**

**Qué es.** `school.decay_pattern` (`school.py:304-314`) solo propone denominador si los |pesos| significativos bajan estrictamente. En cualquier otro caso, `refine_link` (`mcp_server.py:1523-1531`) escribe «se cortan. Eso es un numerador finito, sin denominador». Falta el tercer caso, una cola larga con ruido.

**Reproducción.** `python3 scripts/repro_p07_refine_se_cortan.py`
- Con los pesos de Irlanda de un grupo (significativos en 0, 1, 2, 3 y 6, todos positivos), sale «se cortan», mientras `overfit` da r + 1 con t = 9,15.
- Con una cola geométrica 0,01·0,7^k y un peso movido 1,7 errores típicos, también sale «se cortan».

**Qué cuesta.** Propone r = 0 justo donde la forma está en duda.

**Arreglo propuesto.** Tres salidas: «decaen», «se cortan» (solo si no hay significativos después y el tramo es corto) y «no se lee: compara r = 0 y r = 1 con `overfit`». La regla de decaimiento tiene que tolerar el ruido, por ejemplo con la pendiente de log|ν| contra k o una monotonía dentro de un error típico.

### Fixed (2026-11-27)

`school.decay_pattern` da tres lecturas (`pattern`): «decay» (un
decaimiento que tolera el ruido: cada |peso| puede superar al anterior en su
error típico, y log|ν| baja con el retardo), «cut» (sólo un bloque contiguo
corto, de hasta cuatro pesos) y «unclear». `refine_link` dice «se cortan» sólo con
«cut»; con «unclear», que la forma no se lee y que se comparen r = 0 y r = 1
con `overfit`. Irlanda (0, 1, 2, 3, 6) sale «no se lee»; la geométrica con
ruido, denominador.

## BUG-83. «EL OUTPUT LLEVA SARIMA MULTIPLICATIVO… NO ESTACIONARIA» con un AR estacional estacionario y D = 0 — **FIXED 2026-11-27**

**Qué es.** `school.seasonality_mismatch` (`school.py:591-594`) clasifica como «sarima» todo modelo con D > 0, con `ar_s` o con `ma_s`. Un (1 − 0,3B¹²) con D = 0 y armónicos no tiene raíz unitaria estacional, y aun así el aviso (`mcp_server.py:1204-1208`) dice «es el caso peor».

**Reproducción.** `python3 scripts/repro_p07_aviso_sarima.py`

**Qué cuesta.** Avisos falsos en dos grupos. Uno tuvo que demostrar que la CCF no cambiaba.

**Arreglo propuesto.** Dejar «sarima» para D > 0 o para factores estacionales con raíz unitaria, y dar un aviso suave en el caso estacionario.

### Fixed (2026-11-27)

`seasonality_mismatch` reserva «sarima» para D > 0 o un AR estacional con
raíz unitaria (`_seasonal_ar_unit_root`). Un ARMA estacional estacionario con
D = 0 es «estacionaria»: no hay desajuste, e `identify_link` sólo da una nota
suave.

## BUG-84. La CCF de `identify_link` llega a ±12 y el texto cita retardos hasta 24; `identify_link` no acepta `path` — **FIXED 2026-11-27**

**Qué es.** La identificación usa max(10, min(n // 4, 24)) retardos y cita k = 24 («míralo en el gráfico»), pero la figura usa `ccf_default_lags(12)` = 12 (`plots.py:66-67`, llamada en `mcp_server.py:1143`). `identify_link` no tiene `path` (`mcp_server.py:1098`). La «R² (Brajín A.28)» de `mcp_server.py:1925` aparece sin decir qué mide.

**Reproducción.** `python3 scripts/repro_p07_ccf_12_frente_a_24.py`, que da «citados [0, 1, 24]; la figura llega a ±12; acepta path: False».

**Qué cuesta.** No se ven las barras de 14, −16, −22 y 24 que el texto manda mirar, y la figura de la CCF no queda guardada en la entrega.

**Arreglo propuesto.** Los mismos retardos en el texto y en la figura, un `path=`, y una línea que explique la R² y la P del pie.

### Fixed (2026-11-27)

La figura de la CCF usa los mismos retardos que la identificación
(min(n/4, 24), al menos 10) e `identify_link` se la pasa explícitamente;
`identify_link` admite `path`. El texto explica la P del pie (Hosking
bivariante, no la Q del informe) y `estimate` dice qué mide la R² de Brajín.

## BUG-85. `diagnose` da una sola Q del ruido, a 24 retardos; la figura de `plot_residuals` da otra, sin p — **FIXED 2026-11-27**

**Qué es.** Es una carencia. `diagnose(name, link_index)` no tiene argumento de retardos, y `school.noise_adequacy` (`school.py:255`) usa k = min(24, max(4, n // 5)). El pie de `plot_residuals` pone «Q(38) = 29.9» sin p-valor (`plots.py:179-205`). Los g.l. de la Q(24) son correctos (BUG-57).

**Reproducción.** `python3 scripts/repro_p07_q_del_ruido.py`

**Qué cuesta.** La escuela lee la Q a s, 2s y 3s + 3: un MA estacional que falta se ve a 12 y a 36. Un grupo acabó programando la Q en Python.

**Arreglo propuesto.** Un argumento `lags`, por defecto (s, 2s, 3s + 3), con una p para cada Q, y la p también en el pie de la figura.

## BUG-86. Las fechas de los residuos en el `.out` del C son relativas («from 1/1 to 11/18») — **FIXED 2026-11-27**
### Fixed (2026-11-27)

`diagnose(name, link_index, lags="")` lee la Q del ruido a varios retardos,
por defecto s, 2s y 3s + 3 (Q(12), Q(24), Q(39) en mensual), cada una con su
p; el veredicto lo da la peor. `plot_residuals` da en su texto la p de la Q
del pie de la figura, con los mismos retardos y la misma corrección.

## BUG-86. Las fechas de los residuos en el `.out` del C son relativas («from 1/1 to 11/18»)

**Qué es.** `diagnose.c:367-368` rellena el `Tseries` de los residuos con `begtime = 1; begyear = 1`. Lo mismo pasa en las líneas 303-304 y 412. El `_res.txt` y mtram fechan bien.

**Reproducción.** `python3 scripts/repro_p07_fechas_residuos.py`
```
215 observations: from 1/1 to 11/18   (esperado: from 2/2002 to 12/2019)
minimo at 9/7 (observation 81)       <- 10/2008
```

**Qué cuesta.** Un grupo no pudo situar los atípicos.

**Arreglo propuesto.** Pasar a `diagnose()` el inicio de la muestra estacionaria, que es el inicio en bruto más lo que se pierde al diferenciar.

### Fixed (2026-11-27)

- **El C** (atsw-gui/engines/drtran): `diagnose()` recibe la fecha del primer
  residuo, la observación 1 + ornsop de la serie 1, como `write_residuals`
  (drvarma ya los fechaba así). El repro da «215 observations: from 2/2002 to
  12/2019» y el mínimo en 10/2008. La batería del C lo comprueba (sección 20).
- El puerto y mtram ya fechaban bien: no cambian.

## BUG-87. Con μ fijada a 0 en el `.pre`, ni drtran ni mtram avisan aunque la media residual sea significativa — **FIXED 2026-11-27**

**Qué es.** Es una cuestión de política: respetar lo fijado es correcto, pero falta un aviso. El diagnóstico de residuos (`diagnose.c`, `File_StatSer`) imprime la media y su error típico, y no los compara.

**Reproducción.** `python3 scripts/repro_p07_media_fijada_sin_aviso.py`
```
mu[1]  (fixed by .pre  0.000000)
residuos del IPC: media = 0.0669, e.t. = 0.0139, t = 4.80      aviso: NINGUNO
```

**Qué cuesta.** Un grupo estimó España con un IPC sin deriva.

**Arreglo propuesto.** Con μ fijada, o sin μ, y d + D > 0, si |media/e.t.| > 2: «WARNING: mu fixed at 0 by the .pre, residual mean t = 4.8: the drift is missing». El mismo aviso en el `diagnose` de mtram.

### Fixed (2026-11-27)

- **El C** (atsw-gui/engines/drtran): tras `diagnose()`, para cada serie con
  μ fijada (por el `.pre` o con `-M`) y d + D > 0, si la media de sus residuos
  estructurales tiene |t| > 2, el `.out` y la consola escriben «WARNING:
  series 1 (ES_CPI): the residual mean is significant (0.0668886, t = 4.80)
  with mu FIXED at 0 ... the drift may be missing». No cambia el ajuste. La
  batería del C lo comprueba (sección 21).
- **El puerto**: `school.fixed_mu_drift` hace la misma cuenta (residuos
  estructurales, desviación típica con divisor n) y `report_fixed_mu_drift`
  da el mismo texto; lo escriben la CLI y el `diagnose` de mtram, que añade
  la lectura en español. Mismos números que el C.

## BUG-88. mtram no dice en ningún sitio visible que ω va en el convenio de Box y Jenkins: la tabla y la ecuación parecen contradecirse — **FIXED 2026-11-27**

**Qué es.** En la misma salida de `estimate`, la tabla del motor da `omega1[1] = −0.010747` (se almacena ω(B) = ω0 − ω1B − …, como en fue y en el C) y la ecuación da `+ 0.0107·B` (el polinomio tal como multiplica, `_omega_poly`, `mcp_server.py:1951`). Las dos cifras son correctas. Pero el convenio solo está en comentarios del código (`_omega_poly`, `cast.py:72`): ni las instrucciones del servidor, ni la tabla, ni la ecuación, ni `impulse_response` lo dicen. Un agente que ve dos signos opuestos para el mismo coeficiente concluye que hay un error y se lo traslada al analista. Que el usuario tenga que recordárselo es, en sí mismo, el defecto.

**Reproducción.** `python3 scripts/repro_p07_convenio_no_dicho.py`
```
tabla: omega1[1] = -0.010747; la ecuacion escribe +0.0107·B
convenio dicho en la salida de estimate: False
convenio dicho en las instrucciones del servidor: False
```

**Qué cuesta.** Cinco grupos leyeron mal el segundo peso (un ω1 negativo es un peso positivo al mes siguiente). Hubo ecuaciones con el signo cambiado y ganancias calculadas como diferencia en lugar de suma, y el asistente de un grupo lo llamó «inconsistencia de mtram». Revisando el rodaje, el propio revisor (un agente) lo propuso como defecto de cálculo hasta que se le recordó el convenio.

**Arreglo propuesto.**
- En las instrucciones del servidor, un párrafo: «ω(B) = ω0 − ω1B − … − ωsB^s (Box y Jenkins, como fue y el C). La tabla del motor da los ωk almacenados; la ecuación, el polinomio desarrollado. Un ω1 negativo en la tabla es un peso POSITIVO en el retardo 1. La ganancia es ω0 − ω1 − … (dividida por δ(1) si hay denominador).»
- Bajo la tabla de `estimate`, una línea: «omega en convenio Box-Jenkins: ω(B) = ω0 − ω1B − …; el peso del retardo k ≥ 1 es −omega[k]».
- En la ecuación, el rótulo «(coeficientes tal como multiplican)».
- Lo mismo en `overfit` y `refine_link` cuando impriman ω, y en `impulse_response`, cuyos ν ya van con el signo de la ecuación.

### Fixed (2026-11-27)

- Las instrucciones del servidor (regla 1) dicen el convenio: ω(B) = ω0 −
  ω1·B − …, δ(B) = 1 − δ1·B − …, la tabla da los ωk almacenados y la
  ecuación el polinomio tal como multiplica; un omega1[1] negativo es un peso
  positivo; la ganancia es ω0 − ω1 − … (entre δ(1)). Y que no es una
  inconsistencia que haya que corregir al presentar.
- `estimate` lo dice bajo la tabla, y el bloque de coeficientes lleva el
  rótulo «(coeficientes tal como multiplican)».
- `overfit` lo dice bajo sus omega/delta; `impulse_response` dice que nu_k va
  con el signo de la ecuación.

## BUG-89. Las semillas de log(var_i/var_1) no son las mismas en el C y en el puerto

**Qué es.** El C siembra la razón de varianzas con la varianza muestral de cada serie estacionaria, `log(vv[i]/vv[1])` (`drtran.c`, en `main`). El puerto la siembra con la varianza de las innovaciones del modelo univariante de cada `.pre`, evaluada con `elf` (`cast.x0_from_pre`). En el óptimo dan lo mismo, pero el punto de partida no es el mismo, y lo que depende de él tampoco: las iteraciones y el rango admisible de un `q[i,j]` fijado que se informa desde el BUG-75.

**Reproducción.** `python3 scripts/repro_semilla_razon_varianzas.py`
```
Q[2,2] de partida (WTI, ES_CPI): C 0.000993917   puerto 0.000910335
```

**Qué cuesta.** Nada en el óptimo. Rompe la regla de que el C y el puerto son el mismo programa: un q fijado entre los dos rangos lo acepta uno y lo rechaza el otro.

**Arreglo propuesto.** Decidir cuál es la semilla de la escuela. La del puerto es la razón de varianzas de las innovaciones, que es lo que Q contiene; la del C es la de las series. Cambiarla en el C mueve las iteraciones y los goldens de la batería: es un cambio de motor y va con todas las baterías.


## BUG-90. Con ventana fija y origen posterior (`-estwin E -O g`, `-O -1`) el puerto prevé desde el final de la VENTANA y lo imprime con las fechas del origen — **FIXED 2026-11-29**

**Qué es.** `-estwin E` estima una vez en 1..E y fija los parámetros; `-O g` pone el origen de la previsión en otra observación, y `-O -1` en el final actual de los datos, que es el modo de seguimiento (SPS en tiempo real: llega un dato, nuevo origen, mismos parámetros). El C reconstruye la serie estacionaria en el origen y prevé desde ahí con los parámetros y la escala de la ventana (`transfer_forecast(x, npar, H, varma1.sigma2, …)`, `drtran.c`). El puerto construía el cast cortado en el origen (`fc_cs`) y lo pasaba a `_forecast_block`, pero dentro se llamaba a `forecast(fit, …)`, que toma el cast del propio ajuste: el de la ventana. La senda que salía era la de la ventana —previsiones de E+1…E+H—, integrada sobre los niveles del origen y rotulada con sus fechas. Los agregados (`-a`) y el informe HTML (`-L`) salían también de la ventana.

**Reproducción.** `python3 scripts/repro_bug90_origen_con_ventana.py` (sale con 1 mientras esté abierto). Sobre `tests/data/passthrough`, `-b 0 -estwin 180 -O -1 -f 4`:
```
                      WTI 1/2020   variación    agregado IPC_ES + WTI, l = 1
C (main, 78fdaef)        60.94       +1.76       158.07   sd 4.7069
puerto, antes            60.59       +1.17       147.90   sd 4.1152
puerto, después          60.94       +1.76       158.07   sd 4.7069
```
La variación de +1,17 del puerto era la de 1/2017, la primera tras la ventana.

**Cómo se encontró.** Al homologar la previsión de drtran con forsil (Mauricio, 1997) sobre la red m6-3: P a un paso salía 31968,3 frente a 32000,4.

**Qué cuesta.** En el modo de seguimiento el puerto daba una previsión que no usa ninguna de las observaciones posteriores a la ventana. mtram no se ve afectado: `forecast` y `evaluate` no pasan por aquí.

### Fixed (2026-11-29)

- `forecast.forecast_at(fit, cast_spec, L, origin)`: prevé un ajuste sobre un cast que puede no ser el suyo. Con el suyo es `forecast(fit, …)`; con otro, los datos son los del origen y los parámetros y la escala los de la ventana, como en el C. `forecast` admite `sigma2` y `Forecast` lo publica.
- La CLI decide el cast del origen una vez y lo usan el informe de previsión, los agregados y `-L`. `report.build_forecast_result` pasa por `forecast_at`.
- Sin `-estwin`, o sin `-O`, no cambia nada.
- Tests: `tests/test_bug90_origen_con_ventana.py`.

**Corrección (2026-11-29, el mismo día).** La primera versión de este parte daba como referencia del C un binario instalado del 20 de septiembre, anterior a BUG-55, y anotaba «aparte» dos cosas que eran de ese binario y no del C: una diferencia de 0,02 en el IPC_ES entre el C y el puerto, y una violación de segmento con `-estwin` mayor que la muestra. Con el C de `atsw-gui` main (78fdaef) ninguna de las dos existe: el IPC_ES a un paso es 97,1225 en los dos y el agregado 158,0654 en los dos. La tabla de arriba lleva ya los números del C actual. El defecto de este parte no cambia.


## BUG-91. En Windows mtram se cuelga en la primera llamada que carga una DLL: `load_pre` no vuelve

**Qué es.** Las herramientas de mtram importan lo que usan cuando se las llama: `load_pre` llega a `fue.cast_us` (`drtran/cast.py`, `build_cast_spec`), que importa scipy, y scipy carga la DLL de sus BLAS (`scipy/linalg/blas.py`, `_fblas`). En Windows, una DLL que se carga mientras el servidor está leyendo stdin por la tubería del cliente se queda esperando, y la llamada no vuelve. En Linux y macOS no pasa.

**Cómo se encontró.** En la prueba de uso de atsw 2.2.0 desde PyPI (art-python, `atsw-suite/preflight/uso.py`, 19-dic-2026). En windows-latest, con Python 3.10 y 3.14, `mtram.load_pre` no volvió en 90 minutos. El volcado de la pila del servidor (`faulthandler`) lo dejó en la carga de `_fblas`, en el hilo principal y dentro de la llamada. Un servidor FastMCP mínimo hace lo mismo sin nada de la suite: importando `scipy.linalg` al arrancar responde en 0,8 s, y dentro de la herramienta se cuelga. Le pasa igual a sima, con `drvarma` (sima BUG-0022).

Es, casi con seguridad, «los tiempos de espera» del rodaje de la práctica 7 (más arriba): `load_pre(check)` de más de 10 minutos en las máquinas de los alumnos, con Windows. Entonces se sospechó de las ruedas sin el motor compilado; la rueda no tiene que ver.

**Reproducción.** `python3 scripts/repro_bug91_windows_stdio.py` (sale con 1 mientras esté abierto). El cuelgue sólo se ve en Windows; lo que lo evita se comprueba en cualquier sistema: arranca el `main()` de mtram con `FastMCP.run` cambiado por una comprobación de `sys.modules`.
```
antes    not loaded when the server starts reading stdin: scipy.linalg._fblas, scipy.optimize, scipy.stats, fue.cast_us
después  not loaded when the server starts reading stdin: none
```

**Qué cuesta.** mtram no se puede usar en Windows con un cliente MCP (Claude Desktop, Claude Code): la primera herramienta que estima no vuelve nunca.

**Arreglo.** `mcp_server._preload()`, llamado en `main()` antes de `mcp.run()`: importa lo que las herramientas cargan al llamarlas (scipy, fue y drvarma con sus motores en C, matplotlib con Agg, pyfug, `art.describe`), lo opcional sólo si está. Cuesta 1,3 s al arrancar. No cambia ningún número. Tests: `tests/test_bug91_preload.py`.

## BUG-92. mtram anuncia como versión la de la librería `mcp`, no la de drtran

**Qué es.** En el `initialize` del protocolo, `serverInfo.version` es la versión del paquete `mcp` (1.30.0): `FastMCP(...)` no recibe la del servidor, y su servidor de bajo nivel cae en la de la librería. Un cliente que la enseñe dice «mtram 1.30.0». Les pasa igual a art, sima y janus.

**Cómo se encontró.** En la prueba de uso de atsw (art-python, `docs/ESTUDIO-prueba-de-uso.md` §3, hallazgo 1, 19-dic-2026).

**Reproducción.** `python3 scripts/repro_bug92_93_uso.py` (sale con 1 mientras éste o el BUG-93 estén abiertos).

**Qué cuesta.** Nada se rompe; confunde a quien mira qué versión tiene conectada.

**Arreglo.** Tras crear `mcp`, `mcp._mcp_server.version = drtran.__version__`. Test: `tests/test_bug92_93_uso.py`, por el `initialize` de una sesión en memoria.

## BUG-93. `write_inp` falla si la carpeta de destino no existe

**Qué es.** `mtram.write_inp(name, outdir=D)` con una `D` que no existe termina en «No such file or directory» al abrir el primer `.inp`, en vez de crear la carpeta.

**Cómo se encontró.** En la prueba de uso de atsw (art-python, `docs/ESTUDIO-prueba-de-uso.md` §7, hallazgo 8, 19-dic-2026).

**Reproducción.** `python3 scripts/repro_bug92_93_uso.py`.

**Qué cuesta.** Un analista, o un agente, que pide escribir los bloques en una carpeta nueva recibe un error y tiene que crearla aparte.

**Arreglo.** `write_inp` crea `outdir` (con `~` expandido) antes de escribir. No cambia ningún número. Test: `tests/test_bug92_93_uso.py`.
