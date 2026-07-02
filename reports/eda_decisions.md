# EDA-Driven Data Decisions

Generated during Phase 1.3A — EDA on Cleaned Dataset.

## 1. MagicBricks Mumbai Dataset — EXCLUDED

**File:** `data/raw/MagicBricks Housing Dataset for mumbai/` (deleted)
**Rows:** 23,405

### Reason for Exclusion

EDA revealed this dataset contains **monthly rental listings**, not sale prices.

Evidence:
- 100% of Titles contain "for Rent" phrase
- Median Mumbai price: ₹1 lakh (vs ₹70-100L sale market reality)
- Minimum price: ₹1,800 (impossible for sale)
- Location field uniformly "Mumbai" (locality embedded in Title)
- Area column corrupted with concatenated values like "750 12800"
- Bimodal price distribution clearly showed two populations

### Impact

- Mumbai retains 6,875 rows from `metro_mumbai` (sale-only)
- Total dataset reduced from 54,002 → ~35,000 clean rows
- Still 2.3× minimum requirement, more defensible

## 2. `total_floors` Column — DROPPED

**Reason:** 100% missing across all 7 datasets. No information to retain.

## 3. Area Outlier Bounds — ADDED

**Bounds:** `100 sqft ≤ area_sqft ≤ 50,000 sqft`

**Reason:** EDA revealed max area = 750,000 sqft (data corruption).
Conservative bounds reject only obviously invalid values.

## 4. Price Outlier Bounds — NOT ADDED

**Decision:** Only reject `price <= 0`.

**Reason:** Luxury properties (Mumbai, Delhi) can legitimately exceed
₹100 Cr. Statistical outlier detection deferred to feature engineering
phase where we can review distributions per city.

## 5. Features Retained Despite High Missing %

| Column | Missing | Decision |
|---|---|---|
| bathrooms | 65% | KEEP — Metro datasets simply lack this field; not dirty data |
| year_built | 75% | KEEP — Will fill with median per city in feature engineering |
| property_type | 53% | KEEP — Models like XGBoost handle sparse features |
| amenities | 46% | KEEP — Strong price signal in Cell 10 (e.g., power_backup +37.9%) |