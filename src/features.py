"""Derived features, organised in approved blocks.

Conventions
- Months: m1 = most recent, m6 = oldest. "Chronological" order is m6 -> m1.
- Inflow / outflow use `total_value` only (the most reliable metric; volumes and
  counterparty counts are internally inconsistent, see DATA.md 5.1).
- Ratios with a zero denominator are NaN (undefined), not 0 or inf.
  LightGBM handles NaN natively.

Block 1 (cash-flow health) and block 2 (liquidity buffer) approved 2026-12-18.
Blocks 3-6 (trend, income quality, obligations, red flags) approved 2026-12-18.
Block 7 (finer trends: windows, channel trends, activity trends) approved 2026-12-18.
Definitions and status: docs/FEATURES.md.
"""
import numpy as np
import pandas as pd

MONTHS = range(1, 7)
INFLOW_CHANNELS = ["received", "deposit", "transfer_from_bank"]
OUTFLOW_CHANNELS = ["withdraw", "mm_send", "paybill", "merchantpay"]


def _safe_div(num, den):
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    out = np.full(num.shape, np.nan)
    np.divide(num, den, out=out, where=den != 0)
    return out


def monthly_flows(df):
    """Inflow, outflow and average daily balance per month, as (n_rows x 6) arrays (column 0 = m1)."""
    inflow = np.column_stack([df[[f"m{k}_{c}_total_value" for c in INFLOW_CHANNELS]].sum(axis=1) for k in MONTHS])
    outflow = np.column_stack([df[[f"m{k}_{c}_total_value" for c in OUTFLOW_CHANNELS]].sum(axis=1) for k in MONTHS])
    balance = df[[f"m{k}_daily_avg_bal" for k in MONTHS]].to_numpy(dtype=float)
    return inflow, outflow, balance


def block1_cash_flow(df):
    """Block 1: cash-flow health (29 features).

    Per month k:  inflow_m{k}, outflow_m{k}, net_flow_m{k} = inflow - outflow,
                  out_in_ratio_m{k} = outflow / inflow (NaN if no inflow)
    Over 6 months: inflow_6m, outflow_6m, net_flow_6m (cumulative),
                   out_in_ratio_6m = outflow_6m / inflow_6m, neg_net_months (count of months with net < 0)
    """
    inflow, outflow, _ = monthly_flows(df)
    net = inflow - outflow
    feats = {}
    for i, k in enumerate(MONTHS):
        feats[f"inflow_m{k}"] = inflow[:, i]
        feats[f"outflow_m{k}"] = outflow[:, i]
        feats[f"net_flow_m{k}"] = net[:, i]
        feats[f"out_in_ratio_m{k}"] = _safe_div(outflow[:, i], inflow[:, i])
    feats["inflow_6m"] = inflow.sum(axis=1)
    feats["outflow_6m"] = outflow.sum(axis=1)
    feats["net_flow_6m"] = net.sum(axis=1)
    feats["out_in_ratio_6m"] = _safe_div(outflow.sum(axis=1), inflow.sum(axis=1))
    feats["neg_net_months"] = (net < 0).sum(axis=1)
    return pd.DataFrame(feats, index=df.index)


def block2_liquidity_buffer(df):
    """Block 2: liquidity buffer (10 features).

    Per month k:  runway_m{k} = balance_m{k} / outflow_m{k} (months of spending covered; NaN if no outflow)
    Over 6 months: runway_6m = mean balance / mean outflow,
                   bal_min = lowest monthly balance,
                   bal_max_drawdown = largest fall from an earlier peak, as a fraction of that peak (m6 -> m1),
                   bal_cv = std / mean of the 6 balances (population std)
    """
    _, outflow, balance = monthly_flows(df)
    feats = {}
    for i, k in enumerate(MONTHS):
        feats[f"runway_m{k}"] = _safe_div(balance[:, i], outflow[:, i])
    feats["runway_6m"] = _safe_div(balance.mean(axis=1), outflow.mean(axis=1))
    feats["bal_min"] = balance.min(axis=1)
    chrono = balance[:, ::-1]                      # m6, m5, ..., m1
    running_peak = np.maximum.accumulate(chrono, axis=1)
    feats["bal_max_drawdown"] = ((running_peak - chrono) / running_peak).max(axis=1)
    feats["bal_cv"] = balance.std(axis=1) / balance.mean(axis=1)
    return pd.DataFrame(feats, index=df.index)


# ---------------------------------------------------------------------------
# Blocks 3-6 (approved 2026-12-18), framed by the four stress drivers:
# income, spending vs. income, buffer, direction. See docs/FEATURES.md.
# R = recent months m1-m3, O = older months m4-m6 (array columns 0-2 and 3-5).
# ---------------------------------------------------------------------------
R, O = slice(0, 3), slice(3, 6)


def _channel(df, channel):
    """total_value of one channel per month, (n_rows x 6), column 0 = m1."""
    return df[[f"m{k}_{channel}_total_value" for k in MONTHS]].to_numpy(dtype=float)


def _sum(a, months):
    return a[:, months].sum(axis=1)


def _trend(a):
    """(recent - older) / (recent + older), in [-1, 1]; NaN if both are 0."""
    return _safe_div(_sum(a, R) - _sum(a, O), _sum(a, R) + _sum(a, O))


def _streak(mask):
    """Number of consecutive True months starting at m1 (column 0)."""
    padded = np.column_stack([mask, np.zeros(len(mask), dtype=bool)])
    return np.argmin(padded, axis=1)


def _parts(df):
    inflow, outflow, balance = monthly_flows(df)
    ch = {c: _channel(df, c) for c in INFLOW_CHANNELS + OUTFLOW_CHANNELS}
    ext_income = ch["received"] + ch["transfer_from_bank"]
    spend = ch["paybill"] + ch["merchantpay"] + ch["mm_send"]
    return inflow, outflow, balance, ch, ext_income, spend


def block3_trend(df):
    """Block 3: trend / deterioration, recent m1-3 vs. older m4-6 (16 features)."""
    inflow, outflow, balance, ch, ext_income, spend = _parts(df)
    net = inflow - outflow
    feats = {
        "inflow_trend": _trend(inflow),
        "ext_income_trend": _trend(ext_income),
        "deposit_trend": _trend(ch["deposit"]),
        "outflow_trend": _trend(outflow),
        "cashout_trend": _trend(ch["withdraw"]),
        "spend_trend": _trend(spend),
        "out_in_ratio_rec3": _safe_div(_sum(outflow, R), _sum(inflow, R)),
        "out_in_ratio_old3": _safe_div(_sum(outflow, O), _sum(inflow, O)),
    }
    feats["out_in_ratio_change"] = feats["out_in_ratio_rec3"] - feats["out_in_ratio_old3"]
    feats["net_flow_change"] = _safe_div(_sum(net, R) - _sum(net, O), inflow.sum(axis=1))
    feats["bal_trend"] = _trend(balance)
    feats["bal_m1_vs_old3"] = balance[:, 0] / balance[:, O].mean(axis=1)      # balances are always > 0
    feats["bal_m1_vs_max"] = balance[:, 0] / balance.max(axis=1)
    chrono = balance[:, ::-1]                                                  # m6 ... m1
    t = np.arange(6) - 2.5
    slope = ((chrono - chrono.mean(axis=1, keepdims=True)) * t).sum(axis=1) / (t ** 2).sum()
    feats["bal_slope_norm"] = slope / chrono.mean(axis=1)
    feats["deficit_months_rec3"] = (net[:, R] < 0).sum(axis=1)
    feats["deficit_streak"] = _streak(net < 0)
    return pd.DataFrame(feats, index=df.index)


def block4_income_quality(df):
    """Block 4: income quality (5 features)."""
    inflow, *_ = _parts(df)
    feats = {
        "inflow_cv": _safe_div(inflow.std(axis=1), inflow.mean(axis=1)),
        "zero_inflow_months": (inflow == 0).sum(axis=1),
        "zero_inflow_months_rec3": (inflow[:, R] == 0).sum(axis=1),
        "inflow_max_month_share": _safe_div(inflow.max(axis=1), inflow.sum(axis=1)),
        "inflow_m1_vs_avg": _safe_div(inflow[:, 0], inflow.mean(axis=1)),
    }
    return pd.DataFrame(feats, index=df.index)


def block5_obligations(df):
    """Block 5: obligations and cash-out relative to inflow (7 features)."""
    inflow, _, balance, ch, *_ = _parts(df)
    pay = ch["paybill"]
    feats = {
        "cashout_to_inflow_rec3": _safe_div(_sum(ch["withdraw"], R), _sum(inflow, R)),
        "cashout_to_inflow_6m": _safe_div(ch["withdraw"].sum(axis=1), inflow.sum(axis=1)),
        "send_to_inflow_rec3": _safe_div(_sum(ch["mm_send"], R), _sum(inflow, R)),
        "paybill_burden_rec3": _safe_div(_sum(pay, R), _sum(inflow, R)),
        "paybill_burden_6m": _safe_div(pay.sum(axis=1), inflow.sum(axis=1)),
        "paybill_new_recent": ((_sum(pay, R) > 0) & (_sum(pay, O) == 0)).astype(int),
        "bal_to_inflow_rec3": _safe_div(balance[:, 0], inflow[:, R].mean(axis=1)),
    }
    return pd.DataFrame(feats, index=df.index)


def block6_red_flags(df):
    """Block 6: 10 binary red flags with thresholds fixed in advance from finance practice
    (not tuned on the target), plus their count (11 features)."""
    inflow, outflow, balance, ch, *_ = _parts(df)
    net = inflow - outflow
    in_r, out_r = _sum(inflow, R), _sum(outflow, R)
    pay = ch["paybill"]
    flags = {
        "flag_dissaving": out_r > in_r,                                       # outflow > inflow, m1-3
        "flag_persistent_deficit": (net[:, R] < 0).sum(axis=1) >= 2,          # >= 2 of m1-3 in deficit
        "flag_income_shock": in_r < 0.7 * _sum(inflow, O),                    # inflow fell > 30%
        "flag_expense_surge": out_r > 1.3 * _sum(outflow, O),                 # outflow rose > 30%
        "flag_balance_erosion": balance[:, 0] < 0.7 * balance[:, O].mean(axis=1),  # balance fell > 30%
        "flag_balance_6m_low": balance[:, 0] <= balance.min(axis=1),          # m1 is the lowest month
        "flag_debt_service": _sum(pay, R) > 0.4 * in_r,                       # bills > 40% of inflow
        "flag_new_obligations": (_sum(pay, R) > 0) & (_sum(pay, O) == 0),     # bills only in m1-3
        "flag_hand_to_mouth": _sum(ch["withdraw"], R) > 0.9 * in_r,           # cash-out > 90% of inflow
        "flag_income_gap": (inflow[:, R] == 0).any(axis=1),                   # a month with no inflow
    }
    feats = pd.DataFrame({k: v.astype(int) for k, v in flags.items()}, index=df.index)
    feats["red_flag_count"] = feats.sum(axis=1)
    return feats


# ---------------------------------------------------------------------------
# Block 7 (approved 2026-12-18): finer trend features, in three sub-blocks.
#   sym(a, b) = (a - b) / (a + b), in [-1, 1]; NaN if both are 0.
#   Windows: m1 vs m2 (latest month change), m1 vs mean(m2..m6),
#            "2v4" = mean(m1, m2) vs mean(m3..m6), and normalised slopes.
# ---------------------------------------------------------------------------
ALL_CHANNELS = INFLOW_CHANNELS + OUTFLOW_CHANNELS
COUNTERPARTY = {"received": "senders", "deposit": "agents", "transfer_from_bank": "banks",
                "withdraw": "agents", "mm_send": "recipients", "paybill": "companies",
                "merchantpay": "merchants"}


def _sym(a, b):
    return _safe_div(a - b, a + b)


def _norm_slope(a):
    """Least-squares slope over time (oldest -> newest) divided by the mean; a has column 0 = most recent."""
    chrono = a[:, ::-1]
    t = np.arange(chrono.shape[1]) - (chrono.shape[1] - 1) / 2
    slope = ((chrono - chrono.mean(axis=1, keepdims=True)) * t).sum(axis=1) / (t ** 2).sum()
    return _safe_div(slope, chrono.mean(axis=1))


def _windows(a):
    return {"m1_vs_m2": _sym(a[:, 0], a[:, 1]),
            "m1_vs_rest": _sym(a[:, 0], a[:, 1:].mean(axis=1)),
            "2v4": _sym(a[:, :2].mean(axis=1), a[:, 2:].mean(axis=1))}


def block7a_windows(df):
    """B7a: finer time windows for inflow, outflow, balance, burn rate and net flow (17 features)."""
    inflow, outflow, balance, *_ = _parts(df)
    net = inflow - outflow
    feats = {}
    for name, a in [("inflow", inflow), ("outflow", outflow), ("bal", balance)]:
        for w, v in _windows(a).items():
            feats[f"{name}_{w}"] = v
        feats[f"{name}_slope_rec3"] = _norm_slope(a[:, :3])          # m3 -> m1
        if name != "bal":                                             # bal_slope_norm is already in B3
            feats[f"{name}_slope6"] = _norm_slope(a)
    feats["out_in_ratio_m1_minus_old3"] = (_safe_div(outflow[:, 0], inflow[:, 0])
                                           - _safe_div(_sum(outflow, O), _sum(inflow, O)))
    feats["out_in_ratio_2v4"] = (_safe_div(outflow[:, :2].sum(axis=1), inflow[:, :2].sum(axis=1))
                                 - _safe_div(outflow[:, 2:].sum(axis=1), inflow[:, 2:].sum(axis=1)))
    feats["net_flow_2v4"] = _safe_div(net[:, :2].mean(axis=1) - net[:, 2:].mean(axis=1), inflow.mean(axis=1))
    return pd.DataFrame(feats, index=df.index)


def block7b_channel_trends(df):
    """B7b: value trends for every channel (19 features; deposit and withdraw 3v3 trends are already in B3)."""
    feats = {}
    for c in ALL_CHANNELS:
        a = _channel(df, c)
        if c not in ("deposit", "withdraw"):
            feats[f"{c}_trend"] = _trend(a)
        w = _windows(a)
        feats[f"{c}_2v4"] = w["2v4"]
        feats[f"{c}_m1_vs_rest"] = w["m1_vs_rest"]
    return pd.DataFrame(feats, index=df.index)


def block7c_activity_trends(df):
    """B7c: trends (m1-3 vs m4-6) in transaction counts and counterparties, per channel and in total (16 features)."""
    feats, vol_total, cp_total = {}, 0, 0
    for c in ALL_CHANNELS:
        vol = df[[f"m{k}_{c}_volume" for k in MONTHS]].to_numpy(dtype=float)
        cp = df[[f"m{k}_{c}_{COUNTERPARTY[c]}" for k in MONTHS]].to_numpy(dtype=float)
        feats[f"{c}_vol_trend"] = _trend(vol)
        feats[f"{c}_cp_trend"] = _trend(cp)
        vol_total, cp_total = vol_total + vol, cp_total + cp
    feats["volume_trend"] = _trend(vol_total)
    feats["counterparty_trend"] = _trend(cp_total)
    return pd.DataFrame(feats, index=df.index)


BLOCKS = {"B1_cash_flow": block1_cash_flow, "B2_liquidity_buffer": block2_liquidity_buffer,
          "B3_trend": block3_trend, "B4_income_quality": block4_income_quality,
          "B5_obligations": block5_obligations, "B6_red_flags": block6_red_flags,
          "B7a_windows": block7a_windows, "B7b_channel_trends": block7b_channel_trends,
          "B7c_activity_trends": block7c_activity_trends}

# Current kept feature set (user decision 2026-12-18): raw + these blocks.
KEPT_BLOCKS = ["B1_cash_flow", "B3_trend", "B4_income_quality", "B5_obligations"]


def add_blocks(df, blocks):
    """Return df with the named feature blocks appended as new columns."""
    return pd.concat([df] + [BLOCKS[b](df) for b in blocks], axis=1)
