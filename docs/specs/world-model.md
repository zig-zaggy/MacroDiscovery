# Spec: The economic world model (long-horizon target)

**Status:** aspirational — the destination, not a plan · **Depends on:** everything · **Consumed by:** the roadmap

A continuously updated, machine-readable representation of the global economy, and models trained to learn how economic states evolve and how shocks propagate.

This document exists to make the target explicit so that near-term decisions can be checked against it. It is **not** a work plan. The data acquisition, harmonization, and linking underneath it is years of work, and most of this spec should be read as "what we are eventually aiming at", not "what we are building next". The near-term value of writing it down is that a handful of cheap decisions today — vintage separation being the clearest — are ruinously expensive to retrofit later.

## 1. The formulation

At time *t*, the global economic state is represented as:

```
S_t = { M_t, F_t, C_t, T_t, P_t, G_t, H_t, E_t, N_t }
```

| Component | Content |
| --- | --- |
| `M_t` | Market state — prices, rates, volatility |
| `F_t` | Financial and monetary state — balance sheets, credit, liquidity |
| `C_t` | Company and sector state — fundamentals, exposure |
| `T_t` | Trade and supply-chain state |
| `P_t` | Population, labour, and household state |
| `G_t` | Government and policy state |
| `H_t` | Health and human-capital state |
| `E_t` | Energy, resources, and environmental state |
| `N_t` | Network structure connecting everything |

The learning problem:

```
S_{t+1} = F(S_t, A_t, Z_t)
```

where `A_t` is decisions and policy actions, `Z_t` is external shocks, and `F` is the partially unknown transition system.

Note how closely this maps onto the ten domain layers already in `ARCHITECTURE.md` §2 — `N_t` is the knowledge graph, and the rest are layer groupings. The framework is not being redesigned for this; it is the same structure viewed dynamically rather than cross-sectionally.

## 2. Incompatible timescales

The economy operates across scales that do not reconcile:

| Scale | Examples |
| --- | --- |
| Milliseconds | Options and equity trades |
| Seconds to days | Prices, rates, FX |
| Quarters | Company financials |
| Months | Employment, prices |
| Quarters to years | GDP, trade accounts |
| Years to decades | Demographics, infrastructure |

**Forcing these into one rectangular dataset is the wrong move.** A monthly CPI print cannot inform a millisecond price move in any way the data supports; a table that implies it can manufactures precision that does not exist.

The design consequence: the framework stores observations at native frequency with an explicit `Frequency`, and alignment is always an explicit, rule-governed step (`market-data.md` §5). There is no canonical grid, and there should not be one.

Current scope stops at **daily**. Intraday is excluded — a different engineering problem, and not needed for the questions this framework asks.

## 3. Five representations

The world model needs more than a time-series store. Four of the five are partly built.

**1. Time-series store** — *built*. Observations with entity, period, value, unit, frequency, source, and — critically — `released_at` distinct from period. See §5.

**2. Event store** — *not built*. Discrete events: a rate rise, a tariff, a bank failure, a port closure. Distinct from time series because an event has a time, affected entities, a magnitude, and a surprise component (expected versus realised), and because its effects propagate through the graph rather than appearing in one series.

**3. Temporal knowledge graph** — *partly built*. Nodes and time-scoped edges are specified (`knowledge-graph.md`); the edges themselves await Comtrade and the financial-flow sources. Entity types extend to firms, banks, ports, and central banks.

**4. Document and language layer** — *not built*. Filings, speeches, legislation, news. An LLM can extract claims, expectations, and stated causal beliefs — but extracted statements must retain links to their source text, or the layer becomes an unfalsifiable summary. This is Phase 6 work by ADR-0007, and for the same reason: it is checkable only against a complete computed record.

**5. Estimated latent-state layer** — *not built*. Financial stress, supply-chain fragility, inflation expectations, policy credibility. These matter economically and are not directly observed. The hard requirement: **latent estimates must be labelled as model output, never stored as measurements.** The `Observation` type is for things a source measured; latent states need a distinct type, or the distinction erodes and a model's guess eventually gets cited as data.

## 4. The four tasks, kept separate

Everything in macroeconomics is endogenous. Equity prices influence expectations and expectations influence prices; policy reacts to inflation and inflation reacts to policy; issuance affects yields and yields affect future issuance.

A model can therefore predict well while understanding nothing causal. The framework keeps four tasks apart and refuses to let one masquerade as another:

| Task | Question | Method |
| --- | --- | --- |
| **Description** | What is happening? | Query, aggregation, network statistics |
| **Prediction** | What is likely next? | Forecasting models, evaluated out-of-sample |
| **Causal inference** | What happens under intervention? | Causal discovery, natural experiments |
| **Structural explanation** | What mechanism generated this? | Symbolic regression, ABM, theory |

**No single model is trusted to answer all four.** A model that forecasts well has demonstrated prediction and nothing more. This separation is why the module contract makes `Evidence.kind` explicit and why `support` is module-internal (`module-contract.md` §3) — it prevents a predictive score being read as causal strength.

## 5. What this target already changed

Two decisions were made early *because* of this document, and both would have been expensive later:

**`released_at` on every observation.** The distinction between when a value refers to and when it was published is what makes any predictive model honest. A Q1 GDP estimate published in April must not reach a model forecasting in March. Retrofitting this after data exists means re-fetching everything, and the failure it prevents is silent — a backtest that scores well on information that did not exist. Built (`data-model.md` §3.1, `store.as_of_panel`).

**Daily and weekly frequencies in `Period`.** Cheap now, breaking later. Built.

Deliberately *not* built yet, because they are not cheap and not yet needed: the event store, the document layer, and the latent-state layer.

## 6. A realistic first version

Modelling the whole world at once would collapse under licensing, incompatible timestamps, missing history, and false confidence. A serious first prototype models **one interconnected system**:

> United States monetary policy, Treasury financing, rates, equities, volatility, and major macro indicators.

Concretely: the Fed funds rate and balance sheet, Treasury issuance and the yield curve, inflation, employment, GDP, industrial production, S&P 500 sector indexes, VIX, the dollar index, gold, oil, and credit spreads.

This is attractive because nearly all of it is available from **FRED** — one connector, one licensing review, genuine daily-to-quarterly frequency mixing, and a system dense enough that propagation is visible. It is a real test of the world-model machinery without requiring the world.

Expansion after that: bilateral trade and currencies (Comtrade, BIS), then major foreign economies.

## 7. The honest description

> A research framework for integrating financial-market, firm-level, macroeconomic, policy, trade, and physical-economy data into a temporal representation of the global economy, supporting interpretable forecasting, network analysis, causal investigation, and computational hypothesis generation.

Scientific without claiming an oracle. The deeper idea: the economy is not a collection of isolated indicators but a **partially observed, adaptive, networked dynamical system**. Calculus describes how states change, networks describe how effects propagate, probability represents uncertainty, and AI helps infer relationships that cannot be specified reliably in advance.

## 8. Why this stays aspirational

The gap between here and there is data, not modelling ideas. Every component above depends on acquisition, harmonization, and linking that is measured in years — and the framework's value proposition rests on that groundwork being done properly rather than quickly.

The ordering discipline from ADR-0007 applies with more force here, not less: a world model that produces fluent narratives about mechanisms it has not established would be the most convincing wrong thing this project could build.
