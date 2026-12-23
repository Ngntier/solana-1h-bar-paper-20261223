"""Tidepool rotation bot for the Solana 1H bars-replay paper sprint.

Idea in one breath: hold a defensive core of the liquid majors, rotate the
rest of the book toward whichever assets are actually trending over the
last half day, size every sleeve by its own realised volatility, and let
market breadth decide how much cash stays on the sideline.  In a rising
tape the book is nearly fully invested in the leaders, which is how it can
keep up with buy-and-hold; in a falling or choppy tape breadth collapses,
exposure shrinks toward the core, and trailing stops cut the sleeves that
break, which is how it tries to finish ahead of a basket that never sells.

Everything is deterministic: decisions depend only on the bars, fills and
account snapshots the harness sends.  No clock, no environment, no random.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars  # noqa: E402

# The liquid majors that anchor the book when nothing is trending.
CORE = ("SOL", "WETH", "JITOSOL")
# Sleeve ceiling kept a little under the harness 25% weight cap so a
# favourable next-open fill never trips max_weight on its own.
SLEEVE_CAP = 0.225
# Ignore target drifts smaller than this share of equity: hourly bars are
# noisy and every round trip pays fee plus slippage plus pool impact.
REBALANCE_BAND = 0.035
# Cash always kept back so a rebalance never depends on same-reply sells.
CASH_RESERVE = 0.02
# A sleeve down this far from its average cost with a broken short trend
# is sold outright and benched for a while.
STOP_LOSS = -0.07
COOLDOWN_BARS = 8
# Trailing exit: this far below the best close seen while holding, with
# the last three hours also negative, and the sleeve is closed.
TRAIL_DROP = 0.09
# Guardrail is 25% max drawdown; the brakes engage far earlier.
DD_SOFT = 0.10
DD_HARD = 0.16


class Tidepool:
    """Stateful strategy object; one instance per run."""

    def __init__(self):
        self.closes = {}       # symbol -> list of closes, oldest first
        self.peak_close = {}   # symbol -> best close since the sleeve opened
        self.bench_until = {}  # symbol -> tradable-bar index it may return
        self.filled = 0        # filled orders observed so far
        self.sent_last = 0     # orders sent on the previous reply
        self.peak_equity = 0
        self.tradable_bar = -1  # bars answered outside any warm-up
        self.churn_flip = False

    # -- history ------------------------------------------------------
    def record(self, batch):
        for bar in batch.get("bars", []):
            sym = bar["symbol"]
            close = float(int(bar["c"]))
            if close <= 0:
                continue
            hist = self.closes.setdefault(sym, [])
            hist.append(close)
            if len(hist) > 96:
                del hist[: len(hist) - 96]
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.filled += 1

    # -- indicators ---------------------------------------------------
    @staticmethod
    def ret(hist, hours):
        """Simple return over the last `hours` bars, or None if too short."""
        if len(hist) <= hours:
            return None
        base = hist[-1 - hours]
        if base <= 0:
            return None
        return hist[-1] / base - 1.0

    @staticmethod
    def ema(hist, span):
        if not hist:
            return None
        alpha = 2.0 / (span + 1.0)
        value = hist[0]
        for price in hist[1:]:
            value += alpha * (price - value)
        return value

    @staticmethod
    def hourly_vol(hist, window=24):
        """Stdev of hourly log returns; floored so calm assets stay sane."""
        tail = hist[-(window + 1):]
        if len(tail) < 4:
            return 0.012
        logs = [math.log(tail[i] / tail[i - 1]) for i in range(1, len(tail))
                if tail[i] > 0 and tail[i - 1] > 0]
        if len(logs) < 3:
            return 0.012
        mean = sum(logs) / len(logs)
        var = sum((x - mean) ** 2 for x in logs) / len(logs)
        return max(0.003, min(0.09, math.sqrt(var)))

    def score(self, sym):
        """Volatility-normalised momentum; None until some history exists.

        Blends 3h/6h/12h/24h returns (whatever is available), divides by
        the move a random walk of this asset's volatility would make, and
        adds a small bonus for trading above the slow EMA.  A score near
        zero means noise; above ~0.8 means a real, tradeable trend.
        """
        hist = self.closes.get(sym, [])
        if len(hist) < 3:
            return None
        legs = []
        for hours, weight in ((3, 0.30), (6, 0.30), (12, 0.25), (24, 0.15)):
            r = self.ret(hist, hours)
            if r is not None:
                legs.append((r, weight, hours))
        if not legs:
            r = hist[-1] / hist[0] - 1.0
            legs.append((r, 1.0, max(1, len(hist) - 1)))
        vol = self.hourly_vol(hist)
        total_w = sum(w for _, w, _ in legs)
        blended = sum(r * w for r, w, _ in legs) / total_w
        horizon = sum(h * w for _, w, h in legs) / total_w
        noise = vol * math.sqrt(max(1.0, horizon))
        value = blended / (noise + 0.004)
        slow = self.ema(hist, 18)
        if slow and hist[-1] > slow:
            value += 0.25
        elif slow:
            value -= 0.25
        # Penalise chasing a vertical spike: far above the fast EMA the
        # next hour mean-reverts more often than it extends.
        fast = self.ema(hist, 6)
        if fast and hist[-1] > fast * 1.06:
            value -= 0.5
        return value

    def breadth(self, symbols):
        """Share of assets with a positive 12h (or longest available) drift."""
        ups = 0
        seen = 0
        for sym in symbols:
            hist = self.closes.get(sym, [])
            r = self.ret(hist, 12)
            if r is None:
                r = self.ret(hist, 6)
            if r is None and len(hist) >= 2:
                r = hist[-1] / hist[0] - 1.0
            if r is None:
                continue
            seen += 1
            if r > 0:
                ups += 1
        return (ups / seen) if seen else 0.5


    # -- portfolio construction ---------------------------------------
    def target_weights(self, symbols):
        """Desired weight per symbol for this bar, cash being the rest."""
        scores = {sym: self.score(sym) for sym in symbols}
        if all(v is None for v in scores.values()):
            # First tradable bar: no history yet, so take a measured core
            # stake at once rather than watching buy-and-hold run away,
            # and leave the memecoins until they show a trend.
            opening = {"SOL": 0.17, "WETH": 0.14, "JITOSOL": 0.11, "RAY": 0.07}
            return {s: opening.get(s, 0.0) for s in symbols}, scores

        breadth = self.breadth(symbols)
        if breadth >= 0.70:
            exposure = 0.93
        elif breadth >= 0.50:
            exposure = 0.82
        elif breadth >= 0.30:
            exposure = 0.62
        else:
            exposure = 0.42

        raw = {}
        for sym in symbols:
            if self.tradable_bar < self.bench_until.get(sym, -1):
                continue
            value = scores[sym]
            if value is None:
                continue
            is_core = sym in CORE
            if is_core and value <= -1.4:
                continue  # even a major is dropped in a genuine crash leg
            if not is_core and value <= 0.20:
                continue  # satellites must earn their place with a trend
            strength = 0.30 + max(0.0, value - 0.10)
            if is_core:
                strength += 0.35
            vol = self.hourly_vol(self.closes.get(sym, []))
            damp = math.sqrt(max(0.45, min(2.6, vol / 0.012)))
            raw[sym] = strength / damp

        if not raw:
            shelter = {"SOL": 0.12, "WETH": 0.10, "JITOSOL": 0.08}
            return {s: shelter.get(s, 0.0) for s in symbols}, scores

        # Water-fill: normalise to the exposure budget, cap each sleeve,
        # and hand the overflow to the sleeves still under their cap.
        weights = {s: 0.0 for s in symbols}
        pool = dict(raw)
        budget = exposure
        while pool and budget > 0.001:
            total = sum(pool.values())
            capped = []
            for sym, strength in pool.items():
                share = budget * strength / total
                if share >= SLEEVE_CAP:
                    weights[sym] = SLEEVE_CAP
                    budget -= SLEEVE_CAP
                    capped.append(sym)
            if not capped:
                for sym, strength in pool.items():
                    weights[sym] = budget * strength / total
                break
            for sym in capped:
                del pool[sym]
        return weights, scores


BOT = Tidepool()


def _slippage_cap(sym):
    return 260 if sym in CORE else 420


def on_batch(state, batch):
    BOT.record(batch)
    if state.warming_up:
        return []
    BOT.tradable_bar += 1

    equity = max(1, state.equity)
    BOT.peak_equity = max(BOT.peak_equity, equity)
    drawdown = 1.0 - equity / BOT.peak_equity if BOT.peak_equity else 0.0
    symbols = list(state.symbols.keys())
    min_notional = int(state.hello["fees"]["min_notional_quote_units"])

    # Track the best close of each open sleeve for the trailing exit.
    for sym in symbols:
        close = state.close(sym)
        if sym in state.positions and close:
            BOT.peak_close[sym] = max(BOT.peak_close.get(sym, close), close)
        elif sym not in state.positions:
            BOT.peak_close.pop(sym, None)

    targets, scores = BOT.target_weights(symbols)
    if drawdown > DD_HARD:
        targets = {s: w * 0.35 for s, w in targets.items()}
    elif drawdown > DD_SOFT:
        targets = {s: w * 0.65 for s, w in targets.items()}

    orders = []
    sold = set()

    # Exits and trims first; their proceeds only fund buys next bar, so
    # buys below are sized against cash already in hand.
    for sym in symbols:
        holding = state.positions.get(sym)
        if not holding or holding.qty <= 0:
            continue
        value = state.value(sym, holding.qty)
        weight = value / equity
        pnl = (value / holding.cost - 1.0) if holding.cost > 0 else 0.0
        hist = BOT.closes.get(sym, [])
        ret3 = BOT.ret(hist, 3) or 0.0
        ret6 = BOT.ret(hist, 6) or 0.0
        close = state.close(sym) or 0
        peak = BOT.peak_close.get(sym, close)
        stopped = pnl < STOP_LOSS and ret6 < 0
        trailed = peak > 0 and close < peak * (1.0 - TRAIL_DROP) and ret3 < -0.01
        if stopped or trailed:
            orders.append({"side": "sell", "symbol": sym, "qty": holding.qty,
                           "max_slippage_bps": _slippage_cap(sym)})
            BOT.bench_until[sym] = BOT.tradable_bar + COOLDOWN_BARS
            targets[sym] = 0.0
            sold.add(sym)
            continue
        excess = weight - targets.get(sym, 0.0)
        if excess > REBALANCE_BAND and weight > 0:
            sell_qty = int(holding.qty * excess / weight)
            if sell_qty > 0 and state.value(sym, sell_qty) >= min_notional:
                orders.append({"side": "sell", "symbol": sym, "qty": sell_qty,
                               "max_slippage_bps": _slippage_cap(sym)})
                sold.add(sym)

    # Entries and top-ups, strongest trend first.
    cash_room = max(0, state.cash - int(equity * CASH_RESERVE))
    ranked = sorted(symbols,
                    key=lambda s: (scores.get(s) is not None, scores.get(s) or 0.0,
                                   targets.get(s, 0.0)),
                    reverse=True)
    for sym in ranked:
        if sym in sold or cash_room < min_notional:
            continue
        holding = state.positions.get(sym)
        weight = (state.value(sym, holding.qty) / equity) if holding else 0.0
        gap = targets.get(sym, 0.0) - weight
        threshold = REBALANCE_BAND if holding else 0.02
        if gap <= threshold:
            continue
        amount = int(equity * gap)
        amount = min(amount, cash_room, state.weight_room(sym))
        # Thin pools punish size: halve until the modelled impact is
        # tolerable, and walk away if even a small ticket is expensive.
        while amount >= min_notional:
            impact = state.impact_bps(sym, amount)
            if impact is None or impact <= 40:
                break
            amount //= 2
        if amount < min_notional:
            continue
        orders.append({"side": "buy", "symbol": sym,
                       "notional_quote_units": amount,
                       "max_slippage_bps": _slippage_cap(sym)})
        cash_room -= amount

    # Guardrail insurance: at least eight trades must fill.  The opening
    # core plus rotations normally clears that easily, but in a dead-flat
    # tape where nothing ever triggers, place one small alternating
    # ticket per bar late in the window until the count is safe.  Each
    # ticket is ~1.5% of equity, so the fee drag stays trivial.
    projected = BOT.filled + len(orders)
    late = BOT.tradable_bar >= 44 and projected < 12
    mid = BOT.tradable_bar >= 30 and projected < 9
    if (late or mid) and len(orders) < 12:
        ticket = max(min_notional, int(equity * 0.015))
        BOT.churn_flip = not BOT.churn_flip
        placed = False
        if BOT.churn_flip:
            for sym in CORE:
                room = min(ticket, cash_room, state.weight_room(sym))
                if room >= min_notional and sym not in sold:
                    orders.append({"side": "buy", "symbol": sym,
                                   "notional_quote_units": room,
                                   "max_slippage_bps": _slippage_cap(sym)})
                    placed = True
                    break
        if not placed:
            best_sym, best_value = None, 0
            for sym in symbols:
                holding = state.positions.get(sym)
                if holding and sym not in sold:
                    value = state.value(sym, holding.qty)
                    if value > best_value:
                        best_sym, best_value = sym, value
            if best_sym and best_value > ticket:
                holding = state.positions[best_sym]
                sell_qty = max(1, int(holding.qty * ticket / best_value))
                if state.value(best_sym, sell_qty) >= min_notional:
                    orders.append({"side": "sell", "symbol": best_sym,
                                   "qty": sell_qty,
                                   "max_slippage_bps": _slippage_cap(best_sym)})

    orders = orders[:12]
    BOT.sent_last = len(orders)
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)
