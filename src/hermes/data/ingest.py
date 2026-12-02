"""BaoStock -> adjusted parquet data lake: daily-bar ingestion utilities.

`pull_universe` pulls forward-adjusted daily bars for a list of codes into data/parquet/daily/.
The survivorship-bias fix (point-in-time HS300 membership and the union of all names
ever in the index) lives in hermes.data.membership; the union it produces is the
universe pulled here. There is intentionally no current-membership pull -- that would
reintroduce survivorship bias.
"""
from __future__ import annotations

import time

import pandas as pd

from ..io import atomic_to_parquet
from ..paths import PARQUET_DIR, RAW_DIR, ensure_dirs
from .sources import baostock_source as bss

BACKTEST_START = "2015-01-01"
BACKTEST_END = "2025-12-31"

# Per-board daily price-limit magnitude (price limit, daily ±10%/±20% limit) -- needed
# by the friction-faithful backtest gate (orders at the limit must not fill).
PRICE_LIMIT_PCT = {"Main": 0.10, "STAR": 0.20, "ChiNext": 0.20, "BSE": 0.30}


def board_of(code: str) -> str:
    """Map a BaoStock code ('sh.600000') to its board, for price-limit rules."""
    num = code.split(".")[-1]
    if num.startswith("688"):
        return "STAR"          # STAR Market ±20%
    if num.startswith(("300", "301")):
        return "ChiNext"       # ChiNext ±20%
    if num.startswith(("4", "8", "920")):
        return "BSE"           # Beijing Stock Exchange ±30%
    return "Main"              # Main Board ±10%


def pull_universe(codes, start: str = BACKTEST_START, end: str = BACKTEST_END) -> pd.DataFrame:
    """Pull forward-adjusted daily bars per code -> data/parquet/daily/<code>.parquet.

    Manages its own BaoStock session. Records per-symbol status and continues on
    error. Returns a summary DataFrame (code, rows, status).
    """
    ensure_dirs()
    out = PARQUET_DIR / "daily"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    n = len(codes)
    with bss.session():
        for i, code in enumerate(codes, 1):
            try:
                df = _checked_bars(code, start, end)
                if not df.empty:
                    write_full_series(df, out / f"{code.replace('.', '_')}.parquet")
                results.append({"code": code, "rows": len(df), "status": "ok",
                                "basis_breaks": basis_breaks(df)})
            except Exception as exc:  # noqa: BLE001 -- record and keep the batch going
                results.append({"code": code, "rows": 0, "status": f"error: {exc}"})
            if i % 25 == 0 or i == n:
                print(f"  ...{i}/{n} pulled")
            time.sleep(0.2)          # pace the batch: hammering triggers server-side throttling
                                     # (observed as a 1000200x cascade, eventually at login itself)
    return pd.DataFrame(results)


class LakeWriteRefused(RuntimeError):
    """A full-series write would have dropped bars the lake already holds."""


def write_full_series(df: pd.DataFrame, path) -> None:
    """Atomically replace one code's file with a freshly pulled FULL series, but only if the
    replacement still contains every date the stored file holds. A pull with an earlier `end` (the
    research builders default to BACKTEST_END = 2025-12-31), a later `start`, or a vendor gap would
    otherwise overwrite a current series with a shorter one. Raises LakeWriteRefused and writes
    nothing in that case; the batch loops record it as a per-code error."""
    if path.exists():
        old = pd.read_parquet(path)
        stored = pd.to_datetime(old["date"])
        lost = sorted(set(stored) - set(pd.to_datetime(df["date"])))
        if not lost and "amount" in old.columns and "amount" in df.columns:
            # identity: the unadjusted traded value must agree on the overlap (a vendor serving another
            # security, or a corrupted response, cannot pass; dividends and splits never change it)
            a = old.assign(date=stored).drop_duplicates("date").set_index("date")["amount"].astype(float)
            b = df.assign(date=pd.to_datetime(df["date"])).drop_duplicates("date").set_index("date")["amount"]
            b = b.astype(float).reindex(a.index)
            off = ((a - b).abs() > 1e-6 * a.abs().clip(lower=1.0)) & a.notna() & b.notna()
            if off.mean() > 0.01:
                raise LakeWriteRefused(f"refused: traded amount differs from the stored series on "
                                       f"{int(off.sum())} of {len(a)} overlapping bars")
        if lost:
            raise LakeWriteRefused(
                f"refused: the pulled series lacks {len(lost)} stored bar(s) "
                f"({lost[0].date()} .. {lost[-1].date()}); stored series ends {stored.max().date()}, "
                f"pulled series ends {pd.to_datetime(df['date']).max().date()}")
    atomic_to_parquet(df, path, index=False)


def _daily_bars_reloginning(code: str, start: str, end: str, attempts: int = 4) -> pd.DataFrame:
    """daily_bars, recovering from a degraded connection by re-logging in and retrying.

    Two failure families surface in large serial batches, and both poison every SUBSEQUENT query
    until the connection is re-established: a server-side session drop ("10001001 用户未登录")
    and the transport-error family ("1000200x", e.g. 网络接收错误 -- observed to fail 800 straight
    names once it starts). Without recovery the batch runner records the cascade as per-name
    errors while still exiting 0 (a surviving CSI500 pull summary shows one such run: 28 ok of
    886). The proven danger: a study run against the resulting PARTIAL lake does not merely
    degrade -- at 35% coverage the A6 backtest INVERTED its verdict (CSI500 value Calmar printed
    0.32 against the true 0.10). Re-login (which also re-pins the server IP and rebuilds the
    socket) with a growing pause, then retry."""
    for attempt in range(attempts):
        try:
            return bss.daily_bars(code, start, end, adjustflag="2")
        except Exception as exc:  # noqa: BLE001 -- retry only the known recoverable families
            msg = str(exc)
            recoverable = bss.is_session_error(msg) or bss.is_transport_error(msg)
            if attempt + 1 >= attempts or not recoverable:
                raise
            time.sleep(2.0 ** attempt)                    # 1s, 2s, 4s
            bss.relogin()
    raise AssertionError("unreachable")


class SeriesIntegrityError(RuntimeError):
    """A vendor response failed a completeness or identity check; nothing was written."""


CALENDAR_START = "2000-01-01"
_CALENDARS: dict[str, pd.DatetimeIndex] = {}


def _trade_calendar(end: str) -> pd.DatetimeIndex:
    """Exchange trading days from CALENDAR_START through `end` (BaoStock query_trade_dates; call
    inside session()). Cached per `end`, so a batch costs one query."""
    if end not in _CALENDARS:
        rs = bss.bs.query_trade_dates(start_date=CALENDAR_START, end_date=end)
        if rs.error_code != "0":
            raise RuntimeError(f"BaoStock trade calendar failed: {rs.error_code} {rs.error_msg}")
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        cal = pd.DataFrame(rows, columns=rs.fields)
        days = pd.DatetimeIndex(pd.to_datetime(cal.loc[cal["is_trading_day"] == "1", "calendar_date"]))
        if days.empty:
            raise RuntimeError("BaoStock trade calendar is empty")
        _CALENDARS[end] = days.sort_values()
    return _CALENDARS[end]


def check_series(df: pd.DataFrame, code: str, end: str) -> None:
    """Raise SeriesIntegrityError unless a freshly pulled daily series is complete and is `code`'s.

    BaoStock pages results 500 rows at a time and has silently dropped later pages (three union
    series stopped years early on a 500-row boundary; R24, 2026-12-02) and once served another
    code's rows. Row counts are not evidence either way, so the checks are against the exchange
    calendar: BaoStock serves suspended days as zero-volume rows (0 of 1,567 union series has a
    trading day missing between its first and last bar), so
      * every row must carry `code`, with unique, increasing dates;
      * every trading day between the first and last returned bar must be present;
      * if the series stops before the last trading day on or before `end`, a separate request for
        the days after it must come back empty (a delisting, or a bar not yet published); any bar
        there means the first response was cut short."""
    if df.empty:
        return
    if "code" in df.columns and (df["code"].astype(str) != code).any():
        raise SeriesIntegrityError(f"{code}: response holds rows of {sorted(set(df['code'].astype(str)) - {code})[:3]}")
    d = pd.DatetimeIndex(pd.to_datetime(df["date"]))
    if d.has_duplicates or not d.is_monotonic_increasing:
        raise SeriesIntegrityError(f"{code}: duplicate or unordered dates")
    cal = _trade_calendar(end)
    missing = cal[(cal >= d[0]) & (cal <= d[-1])].difference(d)
    if len(missing):
        raise SeriesIntegrityError(f"{code}: {len(missing)} trading day(s) missing inside the series, "
                                   f"first {missing[0].date()}")
    later = cal[(cal > d[-1]) & (cal <= pd.Timestamp(end))]
    if len(later):
        tail = _daily_bars_reloginning(code, later[0].strftime("%Y-%m-%d"), end)
        if not tail.empty:
            raise SeriesIntegrityError(f"{code}: series ends {d[-1].date()} but the vendor serves "
                                       f"{len(tail)} later bar(s): truncated response")


def _checked_bars(code: str, start: str, end: str, attempts: int = 2) -> pd.DataFrame:
    """_daily_bars_reloginning plus check_series; one more request after a failed check, then raise."""
    for attempt in range(attempts):
        df = _daily_bars_reloginning(code, start, end)
        try:
            check_series(df, code, end)
            return df
        except SeriesIntegrityError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(5.0)
    raise AssertionError("unreachable")


BASIS_TOL = 1e-3


def basis_breaks(df: pd.DataFrame, since: pd.Timestamp | None = None) -> int:
    """Days (dated `since` or later) on which the forward-adjusted close-to-close return disagrees
    with the exchange's own % change by more than BASIS_TOL. BaoStock's adjusted returns match
    pctChg to ~1e-6 on 1,556 of 1,567 union series; a break is a dividend or split recorded as a
    price move (a stale factor) or a corrupt bar. Reported, not blocking: a late factor on many
    names at once would otherwise stop the paper run, and the REBASE_WINDOW_BARS re-check already
    re-pulls the series once the vendor applies the factor."""
    if df.empty or "pctChg" not in df.columns or len(df) < 2:
        return 0
    s = df.assign(date=pd.to_datetime(df["date"])).sort_values("date")
    r = s["close"].astype(float) / s["close"].astype(float).shift(1) - 1
    bad = (r - s["pctChg"].astype(float) / 100).abs() > BASIS_TOL
    if since is not None:
        bad &= s["date"] >= since
    return int(bad.iloc[1:].sum())


def _is_rebased(old_close: float, new_close: float, rtol: float = 1e-4) -> bool:
    """A forward-adjusted series RE-BASES on a dividend/split: every prior bar's close rescales.
    So if a previously-stored bar's close changes when re-pulled, the series re-based and its whole
    history must be re-pulled; if it is unchanged (within float noise), the new bars are on the same
    basis and can be appended. Errs toward re-pull -- a real re-base shifts the overlap by >> rtol,
    so there are no false negatives (only harmless false positives)."""
    return abs(new_close - old_close) > max(1e-6, abs(old_close) * rtol)


REBASE_WINDOW_BARS = 60   # stored bars re-checked per code on every incremental refresh


def _window_rebased(stored: pd.DataFrame, fresh: pd.DataFrame, since: pd.Timestamp) -> bool:
    """True if any stored bar dated `since` or later differs from the freshly pulled `fresh` window
    (both frames carry datetime `date` and `close`), or is no longer served at all.

    One overlap bar is not enough. BaoStock can publish an ex-date bar before it applies that
    dividend's factor to the earlier history; the next refresh then compares a bar on or after the
    ex-date, which the factor never touches, and appends onto a stale basis for good. The
    2026-10-24 audit found 346 of 643 HS300-union series in that state, each dividend recorded as a
    price drop. Re-checking the last REBASE_WINDOW_BARS stored bars catches a factor that lands up
    to REBASE_WINDOW_BARS - 2 trading days after its ex-date bar was stored (the window must still
    hold the bar before the ex-date). Two NaN closes count as equal; NaN against a number does not."""
    s = stored.loc[stored["date"] >= since].drop_duplicates("date").set_index("date")["close"]
    f = fresh.drop_duplicates("date").set_index("date")["close"]
    if not s.index.isin(f.index).all():
        return True
    for old, new in zip(s.to_numpy(dtype=float), f.reindex(s.index).to_numpy(dtype=float)):
        if pd.isna(old) and pd.isna(new):
            continue
        if pd.isna(old) or pd.isna(new) or _is_rebased(old, new):
            return True
    return False


def pull_universe_incremental(codes, start: str = BACKTEST_START, end: str = BACKTEST_END) -> pd.DataFrame:
    """Forward-adjusted daily bars, refreshed INCREMENTALLY -- the cheap daily path (the full
    `pull_universe` is for the initial build). Per code: re-pull a window starting at the
    REBASE_WINDOW_BARS-th last stored bar and append only the new bars, unless the forward-adjusted
    series re-based (dividend/split: any stored bar in the window changed -- see `_window_rebased`),
    in which case that one code is re-pulled in full. Every code is checked on every run: there is no
    "already current" shortcut, because the one it replaced took the latest date from a single
    reference stock (a stale or suspended reference silently froze the whole universe) and also hid a
    late factor from a same-day re-run. Same return shape as `pull_universe` (code, rows, status)
    plus a diagnostic `mode`; manages its own session."""
    ensure_dirs()
    out = PARQUET_DIR / "daily"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    n = len(codes)
    with bss.session():
        for i, code in enumerate(codes, 1):
            path = out / f"{code.replace('.', '_')}.parquet"
            try:
                if not path.exists():                                       # new name -> full pull
                    df = _checked_bars(code, start, end)
                    if not df.empty:
                        atomic_to_parquet(df, path, index=False)
                    results.append({"code": code, "rows": len(df), "status": "ok", "mode": "full:new",
                                    "basis_breaks": basis_breaks(df)})
                    continue
                existing = pd.read_parquet(path)
                ex_dates = pd.to_datetime(existing["date"])
                last = ex_dates.max()
                since = ex_dates.sort_values().iloc[-min(REBASE_WINDOW_BARS, len(ex_dates))]
                win = _checked_bars(code, since.strftime("%Y-%m-%d"), end)
                if win.empty:
                    results.append({"code": code, "rows": len(existing), "status": "ok", "mode": "no-new"})
                    continue
                win_dates = pd.to_datetime(win["date"])
                in_range = ex_dates <= pd.Timestamp(end)      # bars after `end` are out of this pull's scope
                rebased = _window_rebased(pd.DataFrame({"date": ex_dates[in_range],
                                                        "close": existing["close"][in_range]}),
                                          pd.DataFrame({"date": win_dates, "close": win["close"]}),
                                          since)
                if rebased:                                                 # dividend/split -> full re-pull
                    df = _checked_bars(code, start, end)
                    if not df.empty:
                        write_full_series(df, path)
                    results.append({"code": code, "rows": len(df), "status": "ok", "mode": "full:rebased",
                                    "basis_breaks": basis_breaks(df, since)})
                    continue
                add = win.loc[win_dates > last]                             # same basis -> safe append
                if not add.empty:
                    combined = (pd.concat([existing, add], ignore_index=True)
                                .drop_duplicates("date", keep="last").reset_index(drop=True))
                    atomic_to_parquet(combined, path, index=False)
                breaks = basis_breaks(pd.concat([existing.tail(1), add], ignore_index=True),
                                      pd.to_datetime(add["date"]).min() if not add.empty else None)
                results.append({"code": code, "rows": len(existing) + len(add), "status": "ok",
                                "mode": f"append:+{len(add)}", "basis_breaks": breaks})
            except Exception as exc:  # noqa: BLE001 -- record and keep the batch going
                results.append({"code": code, "rows": 0, "status": f"error: {exc}", "mode": "error"})
            if i % 50 == 0 or i == n:
                print(f"  ...{i}/{n} ({sum(r['status'] == 'ok' for r in results)} ok)")
    return pd.DataFrame(results)


def write_pull_summary(summary: pd.DataFrame, name: str = "pull") -> None:
    """Persist a pull summary CSV to data/raw/ and print the error rows, if any."""
    ensure_dirs()
    summary.to_csv(RAW_DIR / f"{name}_pull_summary.csv", index=False)
    ok = int((summary["status"] == "ok").sum())
    print(f"pulled {ok}/{len(summary)} symbols -> {PARQUET_DIR / 'daily'}")
    if "basis_breaks" in summary.columns and (summary["basis_breaks"].fillna(0) > 0).any():
        flagged = summary.loc[summary["basis_breaks"].fillna(0) > 0, ["code", "basis_breaks"]]
        print(f"WARNING: {len(flagged)} symbol(s) with adjusted returns that disagree with the exchange "
              f"% change (a stale dividend factor or a corrupt bar; re-checked on the next refresh):")
        print(flagged.to_string(index=False))
    errors = summary[summary["status"] != "ok"]
    if not errors.empty:
        print("symbols with errors (likely never-traded / unlisted codes):")
        print(errors.to_string(index=False))
