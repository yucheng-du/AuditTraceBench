# Lexical Selector Leave-One-Source-Out Transfer

Date: 2026-07-20

Design source: `tau_airline`. Held-out: privacylens, trail. The lexical config is chosen on the design source and frozen before scoring the held-out sources. Metric: supported_answer_rate (private rule oracle).

## Budget metadata_cap (fraction 1.0)

Config selected on `tau_airline`: `ngram_cosine.n4.tw1` (lexical supported = 0.396).

| Held-out source | Lexical | QueryAware | QueryAgnostic | SeededRandom | recovered vs SeededRandom | recovered vs QueryAgnostic |
|---|---:|---:|---:|---:|---:|---:|
| privacylens | 0.111 | 0.556 | 0.500 | 0.000 | 20.0% | -700.0% |
| trail | 0.383 | 1.000 | 0.000 | 0.028 | 36.5% | 38.3% |

Pooled held-out: lexical 0.247, QueryAware 0.778; recovered vs SeededRandom 30.5%, vs QueryAgnostic -0.6%.

Transfer gap (source-local best minus transferred config): privacylens 0.000, trail 0.033

## Budget optional_capacity_050pct (fraction 0.5)

Config selected on `tau_airline`: `ngram_cosine.n4.tw1` (lexical supported = 0.396).

| Held-out source | Lexical | QueryAware | QueryAgnostic | SeededRandom | recovered vs SeededRandom | recovered vs QueryAgnostic |
|---|---:|---:|---:|---:|---:|---:|
| privacylens | 0.056 | 0.500 | 0.500 | 0.000 | 11.1% | n/a |
| trail | 0.383 | 1.000 | 0.000 | 0.028 | 36.5% | 38.3% |

Pooled held-out: lexical 0.219, QueryAware 0.750; recovered vs SeededRandom 27.9%, vs QueryAgnostic -6.2%.

Transfer gap (source-local best minus transferred config): privacylens 0.000, trail 0.033
