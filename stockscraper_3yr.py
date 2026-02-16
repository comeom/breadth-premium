import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta


CAP_DATE_STR = "2025-12-31"  # compare t3 against this date


# ------------------------------------------------------
# 1. Get closest trading day price (SAFE)
# ------------------------------------------------------
def get_closest_trading_day_price(ticker, target_date_str):
    """
    Returns (actual_trading_date_str, close_price_rounded)
    If data can't be retrieved, returns (None, None).
    """
    try:
        target = datetime.strptime(target_date_str, "%Y-%m-%d")
    except Exception:
        return None, None

    start = target - timedelta(days=5)
    end   = target + timedelta(days=5)

    try:
        df = yf.Ticker(ticker).history(
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            interval="1d"
        )
    except Exception:
        return None, None

    if df is None or df.empty:
        return None, None

    try:
        df.index = df.index.tz_localize(None)
    except Exception:
        pass

    df_after = df[df.index >= pd.Timestamp(target)]
    if not df_after.empty:
        d = df_after.index.min()
        try:
            return d.strftime("%Y-%m-%d"), round(float(df_after.loc[d]["Close"]), 2)
        except Exception:
            return None, None

    df_before = df[df.index <= pd.Timestamp(target)]
    if not df_before.empty:
        d = df_before.index.max()
        try:
            return d.strftime("%Y-%m-%d"), round(float(df_before.loc[d]["Close"]), 2)
        except Exception:
            return None, None

    return None, None


# ------------------------------------------------------
# 2. Quarterly fundamentals at t0 (SAFE)
# ------------------------------------------------------
def get_quarterly_fundamentals(ticker, t0_date_str):
    try:
        t0 = datetime.strptime(t0_date_str, "%Y-%m-%d")
    except Exception:
        return None, None

    try:
        t = yf.Ticker(ticker)
        fins = t.quarterly_financials
        bs   = t.quarterly_balance_sheet
    except Exception:
        return None, None

    if fins is None or fins.empty:
        return None, None

    best_col = None
    best_delta = None
    for c in fins.columns:
        try:
            if c <= t0:
                delta = (t0 - c).days
                if best_col is None or delta < best_delta:
                    best_col = c
                    best_delta = delta
        except Exception:
            continue

    if best_col is None:
        return None, None

    rd_intensity = None
    try:
        rd = fins.loc["Research Development", best_col]
        revenue = fins.loc["Total Revenue", best_col]
        if revenue and revenue != 0:
            rd_intensity = float(rd) / float(revenue)
    except Exception:
        rd_intensity = None

    leverage = None
    try:
        if bs is not None and not bs.empty:
            total_debt = bs.loc["Total Debt", best_col]
            total_assets = bs.loc["Total Assets", best_col]
            if total_assets and total_assets != 0:
                leverage = float(total_debt) / float(total_assets)
    except Exception:
        leverage = None

    if rd_intensity is not None:
        rd_intensity = round(rd_intensity, 4)
    if leverage is not None:
        leverage = round(leverage, 4)

    return rd_intensity, leverage


# ------------------------------------------------------
# 3. Momentum price & return (365-day lookback) (SAFE)
# ------------------------------------------------------
def get_momentum_price_and_return(ticker, t0_date_str):
    """
    Returns (price_1yr_prior_date, price_1yr_prior, momentum_return) or (None, None, None).
    """
    try:
        t0 = datetime.strptime(t0_date_str, "%Y-%m-%d")
    except Exception:
        return None, None, None

    t_minus_1yr = t0 - timedelta(days=365)

    _, p0 = get_closest_trading_day_price(ticker, t0_date_str)
    if p0 is None:
        return None, None, None

    prev_date_str = t_minus_1yr.strftime("%Y-%m-%d")
    p_prev_date, p_prev = get_closest_trading_day_price(ticker, prev_date_str)
    if p_prev is None:
        return None, None, None

    try:
        momentum_return = (p0 / p_prev) - 1
        return p_prev_date, round(p_prev, 2), round(momentum_return, 4)
    except Exception:
        return None, None, None


# ------------------------------------------------------
# Helpers
# ------------------------------------------------------
def safe_return(p_end, p_start):
    if p_end is None or p_start is None:
        return None
    try:
        return (p_end / p_start) - 1
    except Exception:
        return None

def safe_diff(a, b):
    if a is None or b is None:
        return None
    try:
        return a - b
    except Exception:
        return None

def r4(x):
    return None if x is None else round(float(x), 4)


def empty_metrics_row(ticker, sector_ticker, start_date_str, t0_date, t3_date, t3_is_present):
    """
    Return a row with all computed outputs set to None.
    """
    return {
        "Ticker": ticker,
        "GICS Sector S&P500 Ticker": sector_ticker,
        "Return Measurement start date": start_date_str,

        "t0_date": t0_date,
        "t3_date": t3_date,
        "t3_is_present": t3_is_present,

        "stock_t0": None,
        "stock_t3": None,
        "sp500_t0": None,
        "sp500_t3": None,
        "sector_t0": None,
        "sector_t3": None,

        "rd_intensity_t0": None,
        "leverage_t0": None,

        "price_1yr_prior_date": None,
        "price_1yr_prior": None,
        "momentum_return": None,
        "momentum_adj_return": None,

        "stock_return": None,
        "sp500_return": None,
        "sector_return": None,
        "sp_adj_return": None,
        "sector_adj_return": None,
    }


# ------------------------------------------------------
# 4. Full metrics for ONE row (Skip-all if stock_t0 or stock_t3 missing)
# ------------------------------------------------------
def get_full_metrics(ticker, start_date_str, sector_ticker, sp500_ticker="^GSPC"):

    # Cap date: 2025-12-31
    cap_date = datetime.strptime(CAP_DATE_STR, "%Y-%m-%d")

    # Nominal t3 date string
    try:
        start_dt = datetime.strptime(start_date_str, "%Y-%m-%d")
        t3_nominal = start_dt.replace(year=start_dt.year + 3)
    except Exception:
        t3_nominal = None

    if t3_nominal is None:
        # Can't even compute the nominal t3; return nulls
        return empty_metrics_row(ticker, sector_ticker, start_date_str, None, None, None)

    if t3_nominal > cap_date:
        t3_dt = cap_date
        t3_is_present = 1
    else:
        t3_dt = t3_nominal
        t3_is_present = 0

    t3_str = t3_dt.strftime("%Y-%m-%d")

    # --- Firm prices (required). If missing, skip everything else ---
    t0_date, stock_t0 = get_closest_trading_day_price(ticker, start_date_str)
    t3_date, stock_t3 = get_closest_trading_day_price(ticker, t3_str)

    if stock_t0 is None or stock_t3 is None:
        # If either endpoint is missing, return row with all computed null
        return empty_metrics_row(ticker, sector_ticker, start_date_str, t0_date, t3_date, t3_is_present)

    # --- Benchmarks (optional but usually available) ---
    _, sp500_t0 = get_closest_trading_day_price(sp500_ticker, start_date_str)
    _, sp500_t3 = get_closest_trading_day_price(sp500_ticker, t3_str)

    _, sector_t0 = get_closest_trading_day_price(sector_ticker, start_date_str)
    _, sector_t3 = get_closest_trading_day_price(sector_ticker, t3_str)

    # Fundamentals at t0 quarter (optional)
    rd_intensity_t0, leverage_t0 = (None, None)
    if t0_date is not None:
        rd_intensity_t0, leverage_t0 = get_quarterly_fundamentals(ticker, t0_date)

    # Returns
    stock_return  = safe_return(stock_t3, stock_t0)
    sp500_return  = safe_return(sp500_t3, sp500_t0)
    sector_return = safe_return(sector_t3, sector_t0)

    sp_adj_return     = safe_diff(stock_return, sp500_return)
    sector_adj_return = safe_diff(stock_return, sector_return)

    # Momentum (optional; if can't compute, leave nulls)
    prev_date, p_prev, momentum_return = (None, None, None)
    momentum_adj_return = None
    if t0_date is not None:
        prev_date, p_prev, momentum_return = get_momentum_price_and_return(ticker, t0_date)
        momentum_adj_return = safe_diff(stock_return, momentum_return)

    return {
        "Ticker": ticker,
        "GICS Sector S&P500 Ticker": sector_ticker,
        "Return Measurement start date": start_date_str,

        "t0_date": t0_date,
        "t3_date": t3_date,
        "t3_is_present": t3_is_present,

        "stock_t0": stock_t0,
        "stock_t3": stock_t3,
        "sp500_t0": sp500_t0,
        "sp500_t3": sp500_t3,
        "sector_t0": sector_t0,
        "sector_t3": sector_t3,

        "rd_intensity_t0": rd_intensity_t0,
        "leverage_t0": leverage_t0,

        "price_1yr_prior_date": prev_date,
        "price_1yr_prior": p_prev,
        "momentum_return": r4(momentum_return),
        "momentum_adj_return": r4(momentum_adj_return),

        "stock_return": r4(stock_return),
        "sp500_return": r4(sp500_return),
        "sector_return": r4(sector_return),
        "sp_adj_return": r4(sp_adj_return),
        "sector_adj_return": r4(sector_adj_return),
    }


# ------------------------------------------------------
# 5. MAIN: Read input.csv → compute → save output.csv
# ------------------------------------------------------
if __name__ == "__main__":
    input_df = pd.read_csv("inputdeckon.csv")
    results = []

    for _, row in input_df.iterrows():
        ticker = row["Ticker"]
        sector_ticker = row["GICS Sector S&P500 Ticker"]
        start_date = row["Return Measurement Start Date"]

        print(f"Processing {ticker}...")
        metrics = get_full_metrics(
            ticker=ticker,
            start_date_str=start_date,
            sector_ticker=sector_ticker,
            sp500_ticker="^GSPC"
        )
        results.append(metrics)

    output_df = pd.DataFrame(results)
    output_df.to_csv("output.csv", index=False)

    print("\nSaved to output.csv")
    print(output_df)
