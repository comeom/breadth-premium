import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

def run_breadth_regression(
    df: pd.DataFrame,
    y_col: str,
    breadth_col: str,
    controls: list[str] | None = None,

    # FE columns
    sector_col: str = "GICS Sector",
    year_col: str = "Year of Appointment",
    add_sector_fe: bool = True,
    add_year_fe: bool = True,

    # Robust SE
    cov_type: str = "HC1",          # "HC1", "HC3", or "cluster"
    cluster_col: str | None = None, # required if cov_type="cluster"

    # Missing data + robustness
    dropna_strict: bool = True,
    winsorize_y: float | None = None,

    # -------------------------
    # NEW: FILTERS
    # -------------------------
    # Filter using an integer year column (recommended if you already have one)
    filter_year_col: str | None = "Year of Appointment",
    year_min: int | None = None,
    year_max: int | None = None,

    # Optional: filter using an actual date column (if you prefer)
    filter_date_col: str | None = None,   # e.g. "CEO Appointment Date"
    start_date_min: str | None = None,    # "YYYY-MM-DD"
    start_date_max: str | None = None     # "YYYY-MM-DD"
):
    """
    Runs OLS of y on breadth + controls, with optional sector/year FE, robust SE,
    and optional filtering by CEO start year or start date.
    """

    controls = controls or []
    work = df.copy()

    # -------------------------
    # 1) APPLY FILTERS
    # -------------------------
    # (A) Filter by year column (inclusive)
    if filter_year_col is not None:
        if filter_year_col not in work.columns:
            raise ValueError(f"filter_year_col '{filter_year_col}' not found in df.columns")
        work[filter_year_col] = pd.to_numeric(work[filter_year_col], errors="coerce")

        if year_min is not None:
            work = work.loc[work[filter_year_col] >= year_min]
        if year_max is not None:
            work = work.loc[work[filter_year_col] <= year_max]

    # (B) Filter by date column (inclusive)
    if filter_date_col is not None:
        if filter_date_col not in work.columns:
            raise ValueError(f"filter_date_col '{filter_date_col}' not found in df.columns")
        work[filter_date_col] = pd.to_datetime(work[filter_date_col], errors="coerce")

        if start_date_min is not None:
            work = work.loc[work[filter_date_col] >= pd.to_datetime(start_date_min)]
        if start_date_max is not None:
            work = work.loc[work[filter_date_col] <= pd.to_datetime(start_date_max)]

    # -------------------------
    # 2) BUILD VAR LIST
    # -------------------------
    vars_needed = [y_col, breadth_col] + controls
    if add_sector_fe:
        vars_needed.append(sector_col)
    if add_year_fe:
        vars_needed.append(year_col)

    # -------------------------
    # 3) COERCE TYPES
    # -------------------------
    to_numeric_cols = [y_col, breadth_col] + controls
    for c in to_numeric_cols:
        if c not in work.columns:
            raise ValueError(f"Missing column: {c}")
        work[c] = pd.to_numeric(work[c], errors="coerce")

    if add_sector_fe:
        if sector_col not in work.columns:
            raise ValueError(f"Missing column: {sector_col}")
        work[sector_col] = work[sector_col].astype("category")

    if add_year_fe:
        if year_col not in work.columns:
            raise ValueError(f"Missing column: {year_col}")
        work[year_col] = pd.to_numeric(work[year_col], errors="coerce")
        work.loc[work[year_col].notna(), year_col] = work.loc[work[year_col].notna(), year_col].astype(int)
        work[year_col] = work[year_col].astype("category")

    # -------------------------
    # 4) WINSORIZE (OPTIONAL)
    # -------------------------
    if winsorize_y is not None:
        s = work[y_col]
        lo = s.quantile(winsorize_y)
        hi = s.quantile(1 - winsorize_y)
        work[y_col] = s.clip(lo, hi)

    # -------------------------
    # 5) DROP MISSING
    # -------------------------
    if dropna_strict:
        work = work.dropna(subset=vars_needed)
    else:
        subset_min = [y_col, breadth_col]
        if add_sector_fe:
            subset_min.append(sector_col)
        if add_year_fe:
            subset_min.append(year_col)
        work = work.dropna(subset=subset_min)

    # -------------------------
    # 6) FORMULA
    # -------------------------
    formula_parts = [f'Q("{breadth_col}")'] + [f'Q("{c}")' for c in controls]
    if add_sector_fe:
        formula_parts.append(f'C(Q("{sector_col}"))')
    if add_year_fe:
        formula_parts.append(f'C(Q("{year_col}"))')

    formula = f'Q("{y_col}") ~ ' + " + ".join(formula_parts)

    # -------------------------
    # 7) FIT
    # -------------------------
    if cov_type == "cluster":
        if not cluster_col:
            raise ValueError('If cov_type="cluster", provide cluster_col (e.g., "GICS Sector").')
        if cluster_col not in work.columns:
            raise ValueError(f"cluster_col '{cluster_col}' not found.")
        model = smf.ols(formula=formula, data=work).fit(
            cov_type="cluster",
            cov_kwds={"groups": work[cluster_col]}
        )
    else:
        model = smf.ols(formula=formula, data=work).fit(cov_type=cov_type)

    # -------------------------
    # 8) OUTPUT TABLE (breadth + controls)
    # -------------------------
    key_index = [f'Q("{breadth_col}")'] + [f'Q("{c}")' for c in controls]
    coef_table = pd.DataFrame({
        "beta": model.params,
        "se": model.bse,
        "t": model.tvalues,
        "p": model.pvalues,
    }).loc[key_index].sort_values("p")

    return model, coef_table, work, formula

df = pd.read_csv("CEO coding sheet - CEO Details Filtered.csv")

model, table, used_df, formula = run_breadth_regression(
    df=df,
    y_col="1_yr_market_adj_return",
    breadth_col="New Breadth",
    controls=["Gender Code", "Total Years from First Job to CEO"],
    # year_min=2000,
    year_max=2024,              # <-- filter here
    filter_year_col="Year of Appointment",
    cov_type="HC1",
)

print("Formula:", formula)
print("Breadth calculation: Weighted average of 1. job domain distance, 2. industry distance, 3. academic breadth distance, and 4. number of educations")

print("N:", int(model.nobs), "R2:", model.rsquared)
print(table)

b25 = df["New Breadth"].quantile(0.25)
b75 = df["New Breadth"].quantile(0.75)
delta = b75 - b25

breadth_term = 'Q("New Breadth")'
beta = model.params[breadth_term]

effect_decimal = delta * beta
effect_pp = effect_decimal * 100 

print("25th percentile breadth score:", b25)
print("75th percentile breadth score:", b75)
print("difference:", delta)
print("beta:", beta)
print("percentage return increase:", effect_pp)