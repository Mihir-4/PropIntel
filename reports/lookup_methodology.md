# Market Stats Lookup — Methodology

This document explains the source and rationale for every value in
`data/lookup/market_stats.csv`.

## Scope

City-level market indicators for the 7 cities in our dataset:
Mumbai, Delhi, Bangalore, Hyderabad, Chennai, Kolkata, Ahmedabad.

**All values are at the city level.** Locality-level intelligence is
computed from the observed dataset during Phase 1.3C feature engineering,
not hand-curated.

## Field Definitions & Sources

### `crime_index` (0–100, lower = safer)

Normalized representation of IPC crime rates per 100,000 population.

**Source:** NCRB "Crime in India 2022" report, Chapter 2 (Metropolitan
Crime Statistics). Raw cognizable crime rates were normalized to 0-100
where the highest metro = 50 baseline (we leave room for theoretical
worse cities).

| City | NCRB IPC Rate/100K | Our Index |
|---|---:|---:|
| Delhi | 1832 | 48 |
| Mumbai | 1418 | 42 |
| Kolkata | 1395 | 40 |
| Bangalore | 1206 | 38 |
| Hyderabad | 1098 | 35 |
| Chennai | 980 | 32 |
| Ahmedabad | 845 | 28 |

### `population_density` (persons per km²)

**Source:** Census 2011 figures, adjusted using urban agglomeration growth
estimates from World Population Review 2024.

| City | Density (persons/km²) |
|---|---:|
| Chennai | 26,553 |
| Kolkata | 24,306 |
| Mumbai | 20,694 |
| Hyderabad | 18,480 |
| Ahmedabad | 11,948 |
| Delhi | 11,297 |
| Bangalore | 4,378 |

### `annual_appreciation_pct` (% per year)

Expected annual property price appreciation. Used in future price
forecasting and ROI calculations.

**Source:** Composite of:
- NHB RESIDEX 2020-2024 city indices
- Knight Frank India Real Estate Report (H1 2024)
- JLL India Residential Market Update 2023

| City | Appreciation % |
|---|---:|
| Hyderabad | 10.0% |
| Bangalore | 9.0% |
| Ahmedabad | 8.0% |
| Mumbai | 7.5% |
| Chennai | 7.5% |
| Delhi | 7.0% |
| Kolkata | 6.5% |

### `rental_yield_pct` (% gross annual yield)

Annual rental income as % of property value.

**Source:** Magicbricks Rental Yield Index 2023, validated against
99acres market reports.

| City | Yield % |
|---|---:|
| Bangalore | 4.1% |
| Hyderabad | 3.8% |
| Chennai | 3.5% |
| Ahmedabad | 3.5% |
| Delhi | 3.2% |
| Kolkata | 3.0% |
| Mumbai | 2.8% |

Lower yield in Mumbai reflects high property valuations relative to
rents — consistent with mature, expensive markets.

### `market_volatility` (0–100, lower = stable)

Derived from 5-year price variance using NHB RESIDEX coefficient of
variation, normalized to 0-100.

| City | Volatility |
|---|---:|
| Delhi | 60 |
| Mumbai | 55 |
| Kolkata | 50 |
| Bangalore | 45 |
| Chennai | 42 |
| Hyderabad | 40 |
| Ahmedabad | 38 |

### `growth_score` (0–100, higher = faster growing)

Composite indicator combining:
- IT/employment growth (NASSCOM 2023 city rankings)
- Active infrastructure projects (metro lines, expressways)
- Population growth rate
- Commercial real estate absorption

| City | Growth Score |
|---|---:|
| Hyderabad | 90 |
| Bangalore | 88 |
| Ahmedabad | 82 |
| Mumbai | 75 |
| Delhi | 72 |
| Chennai | 70 |
| Kolkata | 60 |

### `infrastructure_score` (0–100, higher = better)

Composite of metro network reach, healthcare density, school density,
airport connectivity. Sources: city development reports, metro
authority maps, OpenStreetMap POI density.

| City | Infrastructure |
|---|---:|
| Mumbai | 82 |
| Delhi | 80 |
| Bangalore | 78 |
| Hyderabad | 76 |
| Chennai | 74 |
| Ahmedabad | 72 |
| Kolkata | 68 |

## Important Notes

1. **These are city-level macro indicators.** Within-city variation
   (e.g., Bandra vs Virar in Mumbai) is captured separately via
   computed locality statistics from the actual dataset.

2. **Values are for the reference year 2026.** They should be reviewed
   annually if the project is updated.

3. **No locality-level crime, growth, or infrastructure values are
   manually assigned.** This avoids fabricating data we cannot defend
   from public sources.

4. **For locality-level intelligence**, see `data/lookup/locality_statistics.csv`
   generated during feature engineering. That file contains:
   - Median price per locality
   - Median price per sqft per locality
   - Listing count
   - Amenity availability rate
   - Computed price percentile
   - Computed prime locality flag (top 20% by price/sqft)