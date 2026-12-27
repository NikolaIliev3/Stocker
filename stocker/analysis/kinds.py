"""Which rules fit a company, from its SEC industry number (SIC)."""
from __future__ import annotations

from ..financials import Financials

REGULAR, BANK, INSURER, PROPERTY, UNPROFITABLE = "regular", "bank", "insurer", "property", "unprofitable"

# SIC ranges -> sector key used for the economy page and portfolio spread.
_SECTORS = [
    (100, 999, "materials"), (1000, 1299, "materials"), (1300, 1399, "energy"), (1400, 1499, "materials"),
    (1500, 1799, "industrial"), (2000, 2199, "staples"), (2200, 2399, "consumer"), (2400, 2499, "materials"),
    (2500, 2599, "consumer"), (2600, 2699, "materials"), (2700, 2799, "communication"),
    (2830, 2836, "health"), (2840, 2844, "staples"), (2800, 2899, "materials"), (2900, 2999, "energy"),
    (3000, 3099, "materials"), (3100, 3199, "consumer"), (3200, 3399, "materials"), (3400, 3499, "industrial"),
    (3570, 3579, "technology"), (3500, 3599, "industrial"), (3630, 3659, "consumer"), (3660, 3679, "technology"),
    (3600, 3699, "industrial"), (3710, 3716, "consumer"), (3751, 3751, "consumer"), (3700, 3799, "industrial"),
    (3820, 3829, "technology"), (3840, 3859, "health"), (3800, 3899, "industrial"), (3900, 3999, "consumer"),
    (4000, 4799, "industrial"), (4800, 4899, "communication"), (4900, 4999, "utilities"),
    (5122, 5122, "health"), (5140, 5159, "staples"), (5170, 5179, "energy"), (5000, 5199, "industrial"),
    (5411, 5411, "staples"), (5331, 5331, "staples"), (5912, 5912, "health"), (5200, 5999, "consumer"),
    (6000, 6499, "financial"), (6500, 6599, "property"), (6798, 6798, "property"), (6700, 6799, "financial"),
    (7000, 7299, "consumer"), (7310, 7319, "communication"), (7370, 7379, "technology"), (7300, 7399, "industrial"),
    (7500, 7699, "consumer"), (7800, 7999, "communication"), (8000, 8099, "health"), (8200, 8299, "consumer"),
    (8731, 8734, "health"), (8700, 8799, "industrial"),
]


def sector(sic: int | None) -> str:
    if sic:
        for low, high, name in _SECTORS:
            if low <= sic <= high:
                return name
    return "other"


def kind(data: Financials) -> str:
    sic = data.sic or 0
    if 6020 <= sic <= 6199 or sic in (6211, 6712):
        # Lenders and brokers: borrowed money is their raw material.
        if data.line("deposits") or 6020 <= sic <= 6099 or 6110 <= sic <= 6199 or sic == 6211:
            return BANK
    if 6300 <= sic <= 6399 and sic != 6324:
        return INSURER
    if sic == 6798:
        return PROPERTY
    if _never_profitable(data):
        return UNPROFITABLE
    return REGULAR


def _never_profitable(data: Financials) -> bool:
    """Losing money now and in most recent years, so earnings say nothing yet."""
    now = data.line("net_income")
    if now is None or now > 0:
        return False
    operating = data.line("operating_income")
    if operating is not None and operating > 0:
        return False
    recent = [v for _, v in data.series("net_income")[-4:]]
    return sum(v <= 0 for v in recent) >= max(1, len(recent) - 1)


def cik_group(sic: int | None, digits: int) -> int | None:
    return None if not sic else sic // 10 ** (4 - digits)
