"""Vendor responses are checked against the exchange calendar and the requested code before any
write: a response that lost its later pages, has a hole, or carries another code's rows is refused
(after one retry) and leaves the lake untouched; a genuinely delisted series passes. A full
rewrite whose traded amounts disagree with the stored series is refused. Adjusted returns that
disagree with the exchange % change are counted, not blocked."""
from contextlib import nullcontext

import pandas as pd
import pytest

from hermes.data import ingest

CAL = pd.bdate_range("2026-06-01", periods=12)
RAW = [10.0 + 0.1 * i for i in range(12)]
CODE = "sh.600141"


def _bars(dates, closes=None, code=CODE, amount=None):
    closes = closes if closes is not None else RAW[:len(dates)]
    pct = [0.0] + [(b / a - 1) * 100 for a, b in zip(closes[:-1], closes[1:])]
    return pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in dates], "code": code, "close": closes,
                         "volume": 100.0, "amount": amount if amount is not None else 1000.0, "pctChg": pct})


def _lake(monkeypatch, tmp_path, responses, stored=None):
    """`responses`: list of callables (start, end) -> frame, consumed in order for full pulls; the
    tail probe (start after the first call's last bar) is answered by the last callable."""
    daily = tmp_path / "daily"
    daily.mkdir()
    path = daily / "sh_600141.parquet"
    if stored is not None:
        stored.to_parquet(path, index=False)
    calls = []

    def pull(code, start, end):
        calls.append(start)
        f = responses[min(len(calls) - 1, len(responses) - 1)]
        return f(start, end)

    monkeypatch.setattr(ingest, "PARQUET_DIR", tmp_path)
    monkeypatch.setattr(ingest, "ensure_dirs", lambda: None)
    monkeypatch.setattr(ingest.bss, "session", nullcontext)
    monkeypatch.setattr(ingest, "_daily_bars_reloginning", pull)
    monkeypatch.setattr(ingest, "_trade_calendar", lambda end: pd.DatetimeIndex(CAL))
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    return path, calls


def _window(frame):
    def f(start, end):
        d = pd.to_datetime(frame["date"])
        return frame[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))].reset_index(drop=True)
    return f


FULL = _bars(CAL)
CUT = _bars(CAL[:5])                      # later pages lost


def test_truncated_response_is_refused_and_nothing_is_written(tmp_path, monkeypatch):
    # every full request comes back cut at 5 bars; the tail probe shows the vendor has more
    path, calls = _lake(monkeypatch, tmp_path, [_window(CUT), _window(FULL), _window(CUT), _window(FULL)])
    s = ingest.pull_universe([CODE], "2026-06-01", "2026-06-30")
    assert "truncated response" in s["status"].iloc[0]
    assert not path.exists()


def test_truncation_that_clears_on_retry_is_written_in_full(tmp_path, monkeypatch):
    path, calls = _lake(monkeypatch, tmp_path, [_window(CUT), _window(FULL), _window(FULL)])
    s = ingest.pull_universe([CODE], "2026-06-01", "2026-06-30")
    assert s["status"].tolist() == ["ok"]
    pd.testing.assert_frame_equal(pd.read_parquet(path), FULL)


def test_delisted_series_passes(tmp_path, monkeypatch):
    path, calls = _lake(monkeypatch, tmp_path, [_window(CUT)])      # the vendor has nothing later
    s = ingest.pull_universe([CODE], "2026-06-01", "2026-06-30")
    assert s["status"].tolist() == ["ok"]
    assert calls == ["2026-06-01", CAL[5].strftime("%Y-%m-%d")]     # one tail probe, empty
    pd.testing.assert_frame_equal(pd.read_parquet(path), CUT)


def test_hole_inside_the_series_is_refused(tmp_path, monkeypatch):
    hole = FULL.drop(index=[6, 7]).reset_index(drop=True)
    path, calls = _lake(monkeypatch, tmp_path, [_window(hole)])
    s = ingest.pull_universe([CODE], "2026-06-01", "2026-06-30")
    assert "2 trading day(s) missing inside the series" in s["status"].iloc[0] and not path.exists()


def test_rows_of_another_code_are_refused(tmp_path, monkeypatch):
    mixed = pd.concat([FULL.iloc[:6], _bars(CAL[6:], RAW[6:], code="sh.600142")], ignore_index=True)
    path, calls = _lake(monkeypatch, tmp_path, [_window(mixed)])
    s = ingest.pull_universe([CODE], "2026-06-01", "2026-06-30")
    assert "rows of ['sh.600142']" in s["status"].iloc[0] and not path.exists()


def test_incremental_window_is_checked_too(tmp_path, monkeypatch):
    stored = _bars(CAL[:8])
    hole = FULL.drop(index=[9]).reset_index(drop=True)
    path, calls = _lake(monkeypatch, tmp_path, [_window(hole)], stored=stored)
    before = path.read_bytes()
    s = ingest.pull_universe_incremental([CODE], "2026-06-01", "2026-06-30")
    assert s["mode"].tolist() == ["error"] and path.read_bytes() == before


def test_full_rewrite_with_different_traded_amounts_is_refused(tmp_path, monkeypatch):
    path, calls = _lake(monkeypatch, tmp_path, [_window(_bars(CAL, amount=2000.0))], stored=_bars(CAL[:8]))
    before = path.read_bytes()
    s = ingest.pull_universe([CODE], "2026-06-01", "2026-06-30")
    assert "traded amount differs" in s["status"].iloc[0] and path.read_bytes() == before


@pytest.mark.parametrize("since, expected", [(None, 1), (CAL[3], 1), (CAL[6], 0)])
def test_basis_breaks_count_a_dividend_recorded_as_a_price_drop(since, expected):
    df = _bars(CAL)
    df.loc[5:, "close"] = df.loc[5:, "close"] * 0.95      # a 5% dividend from bar 5 on, history not rescaled:
    #                                                       one break, at bar 5 (the exchange % ignores it)
    assert ingest.basis_breaks(df, since) == expected


def test_clean_series_has_no_basis_breaks():
    assert ingest.basis_breaks(_bars(CAL)) == 0
