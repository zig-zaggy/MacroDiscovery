# Spec: Market data (daily OHLCVT)

**Status:** design · **Depends on:** `data-model.md` · **Consumed by:** `world-model.md`, predictive modules

Daily bars only: open, high, low, close, volume, and — where the instrument has one — open interest. Deliberately **not** intraday quotes, order flow, or options chains. Those are a different engineering problem (millisecond timestamps, terabyte volumes, restrictive licensing) and they are not needed to answer the questions this framework exists to ask.

Daily OHLCVT is the right granularity because it is the finest resolution at which market data joins cleanly to macro data. A monthly CPI print cannot inform a millisecond price move in any way the data can support, and pretending otherwise manufactures precision.

## 1. Why market data changes the schema

Everything in Phase 1 is a country-year panel. Market data breaks three assumptions at once, and each break is worth naming because each is a schema decision rather than a connector detail.

**Entities are not countries.** A ticker, an index, and a futures contract are all entities, and they relate to countries in ways worth modelling — a listing venue, a reporting currency, a domicile. `EntityKind` gains `INSTRUMENT`, `INDEX`, and `COMMODITY`.

**Frequency is daily.** `Period` already supports `DAILY` and `WEEKLY` with a `to_date()` for ordering. The awkward part is not storage but *alignment*: joining a daily series to a quarterly one requires an explicit rule, never an implicit forward-fill.

**One entity carries several variables.** A bar is five or six numbers about the same instrument on the same day. In the observation model these are simply distinct indicators (`OPEN`, `HIGH`, `LOW`, `CLOSE`, `VOLUME`, `OPEN_INTEREST`) sharing an entity and period. No new storage shape is needed, which is the payoff of a tidy observation model.

## 2. Instruments as entities

```python
class EntityKind(Enum):
    COUNTRY = "country"
    AGGREGATE = "aggregate"
    HISTORICAL = "historical"
    INSTRUMENT = "instrument"   # A tradeable security
    INDEX = "index"             # A computed index (S&P 500, VIX, DXY)
    COMMODITY = "commodity"     # A physical commodity or its front contract
```

An instrument entity carries its ticker, exchange, currency, asset class, and — critically — links into the existing graph: `LISTED_IN` a country, `PRICED_IN` a currency, `ISSUED_BY` a firm. Those edges are what let a market series be analysed alongside the macro layers rather than beside them.

**Identifier instability is the trap.** Tickers are reused: `FB` became `META`, and a ticker retired by one company can be reassigned to another years later. A naive ticker-keyed store silently concatenates two unrelated price histories into one series, and the join looks perfectly clean. The entity registry therefore keys instruments on a stable internal id with ticker as a time-scoped attribute, reusing the same validity-interval machinery already built for historical countries.

**Survivorship bias is the other trap.** A dataset containing only currently-listed companies has quietly deleted every failure, and any backtest on it will overstate returns — a systematically optimistic error that no amount of validation catches, because the missing data is not missing at random. Delisted instruments must be retained with their delisting date. A source that only serves current listings should be recorded as having this limitation, and results derived from it caveated.

## 3. The daily bar

Six indicators, all curated from the start since their semantics are unambiguous:

| Indicator | Dimension | Aggregation | Note |
| --- | --- | --- | --- |
| `MKT.OPEN` | `currency` | `STOCK_END` | First trade of the session |
| `MKT.HIGH` | `currency` | `STOCK_END` | Session maximum |
| `MKT.LOW` | `currency` | `STOCK_END` | Session minimum |
| `MKT.CLOSE` | `currency` | `STOCK_END` | Last trade; the reference price |
| `MKT.VOLUME` | `count` | `FLOW` | Shares or contracts traded |
| `MKT.OPEN_INTEREST` | `count` | `STOCK_END` | Futures and options only |

Volume is a **flow** and price is a **stock**: aggregating a week of bars sums volume but takes the last close. Getting this backwards produces a plausible-looking number, which is exactly the class of error the `aggregation_rule` field exists to prevent.

**Adjusted versus raw close.** Corporate actions — splits, dividends — mean the raw close is discontinuous while the adjusted close is not. Both are kept as separate indicators (`MKT.CLOSE` and `MKT.CLOSE_ADJ`) rather than one silently-adjusted series, because adjustment factors are revised retroactively and an "adjusted" series changes underneath you. Which one an analysis uses is a recorded choice.

## 4. Vintage, and why market data is the easy case

Market data has no revision problem. A close printed on 15 March is the close on 15 March forever, so `released_at` is simply the session date plus a settlement lag.

That makes it the *easy half* of vintage separation and a good place to prove the machinery. The hard half is the macro side, where a Q1 GDP estimate published in April must not reach a model forecasting in March. A mixed panel is only as honest as its worst series, so `as_of_panel` applies uniformly (`data-model.md` §3.1).

One genuine subtlety: **adjustment factors are retroactive**. A split applied today rewrites every historical adjusted close. Strictly, `MKT.CLOSE_ADJ` should carry the vintage of its adjustment factor rather than the session date. Recorded here as a known limitation; correct handling needs point-in-time adjustment data, which free sources do not provide.

## 5. Frequency alignment

The load-bearing rule when market data meets macro data, and the place where lookahead bias most often sneaks back in after being excluded elsewhere.

**Down-sampling** daily to quarterly follows `aggregation_rule`: prices take the period-end close, volume sums. Mechanical and safe.

**Up-sampling** quarterly to daily is where the danger lies. Forward-filling GDP across a quarter implies the value was known throughout — but it was published weeks *after* the quarter ended. The rule: **a macro value may only be forward-filled from its `released_at` date, never from its period start.** Between quarter end and publication, the correct value is missing, not stale-but-available.

This is not a detail. It is the single most common way a well-intentioned backtest becomes dishonest, and it is why `released_at` was added to the core type before any predictive work began.

## 6. Sources

Free daily OHLCVT, in the order they are worth building:

**Stooq** — free daily bars for equities, indexes, FX, and commodities across many markets, no key, bulk CSV download. Best first connector. Coverage of delisted instruments is limited, which is a survivorship caveat to record.

**Yahoo Finance** — broad coverage including adjusted closes and splits, no official API and terms that do not clearly permit redistribution. Usable locally; treat as `RESTRICTED` in the licence gate until reviewed.

**FRED** — already planned for macro, and it carries a useful set of daily financial series (Treasury yields, spreads, exchange rates) under the same connector. The overlap makes it efficient.

**Nasdaq Data Link / Quandl free tables** — some genuinely open datasets; per-dataset licensing.

The licence gate (ADR-0008) applies unchanged: market data may be cached and analysed locally regardless, but only sources reviewed as `PERMITTED` reach `dataset/`.

## 7. Open questions

- **Trading calendars.** Markets close on different days in different countries. Whether a missing bar means "holiday" or "no data" needs a calendar per exchange; without it, missingness statistics are misleading.
- **Corporate action history.** Splits and dividends are needed to reconstruct adjusted closes point-in-time. Free sources are patchy.
- **Currency conversion for cross-market analysis.** Comparing a Tokyo close to a New York close requires an FX rate at a consistent time of day, and "the daily rate" is itself a choice.
- **Storage growth.** ~5,000 instruments × ~250 sessions × ~30 years × 6 indicators is on the order of 200M observations — two to three orders of magnitude beyond the current macro store, and enough to force the partitioning question that `knowledge-graph.md` §7 flags.
