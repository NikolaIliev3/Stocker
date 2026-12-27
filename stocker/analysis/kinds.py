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
    (3021, 3021, "consumer"), (3000, 3099, "materials"),
    (3100, 3199, "consumer"), (3200, 3399, "materials"), (3400, 3499, "industrial"),
    (3570, 3579, "technology"), (3500, 3599, "industrial"), (3630, 3659, "consumer"), (3660, 3679, "technology"),
    (3600, 3699, "industrial"), (3710, 3716, "consumer"), (3751, 3751, "consumer"), (3700, 3799, "industrial"),
    (3820, 3829, "technology"), (3840, 3859, "health"), (3800, 3899, "industrial"), (3900, 3999, "consumer"),
    (4000, 4799, "industrial"), (4800, 4899, "communication"), (4900, 4999, "utilities"),
    (5122, 5122, "health"), (5140, 5159, "staples"), (5170, 5179, "energy"), (5000, 5199, "industrial"),
    (5411, 5411, "staples"), (5331, 5331, "staples"), (5912, 5912, "health"), (5200, 5999, "consumer"),
    (6324, 6324, "health"),
    (6000, 6499, "financial"), (6500, 6599, "property"), (6798, 6798, "property"), (6700, 6799, "financial"),
    (7000, 7299, "consumer"), (7310, 7319, "communication"), (7370, 7379, "technology"), (7300, 7399, "industrial"),
    (7500, 7699, "consumer"), (7800, 7999, "communication"), (8000, 8099, "health"), (8200, 8299, "consumer"),
    (8731, 8734, "health"), (8700, 8799, "industrial"),
]


# Makers that lend to their own buyers: Ford, General Motors, Caterpillar, Deere,
# Paccar, Harley-Davidson, Textron, CNH and CarMax. Most of their debt pays for those
# loans, and their operating profit is already counted after that interest.
LENDING_ARMS = {37996, 1467858, 18230, 315189, 75362, 793952, 217346, 1567094, 1170010}


def has_lending_arm(data: Financials) -> bool:
    return data.cik in LENDING_ARMS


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
    if sic == 6798 and not _taxed_as_usual(data):
        # Mortgage trusts lend money and own almost no buildings that wear out.
        wear, assets = data.line("depreciation"), data.line("assets")
        return BANK if assets and (wear or 0) < 0.005 * assets else PROPERTY
    if _never_profitable(data):
        return UNPROFITABLE
    return REGULAR


def _taxed_as_usual(data: Financials) -> bool:
    """Property trusts pay almost no income tax. A company that does pay it has
    given the status up, as CoreCivic did, whatever number the SEC still shows."""
    rows = [(p.get("income_tax"), p.get("net_income")) for p in data.years[-3:]]
    rows = [(tax, income + tax) for tax, income in rows if tax is not None and income is not None]
    before = sum(b for _, b in rows)
    return len(rows) >= 2 and before > 0 and sum(tax for tax, _ in rows) > 0.15 * before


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


# Yahoo's industry names -> the closest SIC number, for companies the SEC does not number.
YAHOO_INDUSTRIES = {
    "agricultural-inputs": 2870, "building-materials": 3270, "chemicals": 2800, "specialty-chemicals": 2890,
    "lumber-wood-production": 2421, "paper-paper-products": 2621, "aluminum": 3334, "copper": 1000,
    "other-industrial-metals-mining": 1000, "gold": 1040, "silver": 1040, "other-precious-metals-mining": 1040,
    "coking-coal": 1220, "steel": 3312, "apparel-manufacturing": 2300, "footwear-accessories": 3021,
    "luxury-goods": 2300, "textile-manufacturing": 2200, "apparel-retail": 5651, "department-stores": 5311,
    "home-improvement-retail": 5211, "internet-retail": 5961, "specialty-retail": 5990, "auto-manufacturers": 3711,
    "auto-parts": 3714, "auto-truck-dealerships": 5500, "recreational-vehicles": 3790,
    "furnishings-fixtures-appliances": 2510, "residential-construction": 1531, "packaging-containers": 2650,
    "personal-services": 7200, "restaurants": 5812, "gambling": 7990, "resorts-casinos": 7011, "lodging": 7011,
    "leisure": 3949, "travel-services": 4700, "banks-diversified": 6021, "banks-regional": 6022,
    "mortgage-finance": 6162, "asset-management": 6282, "capital-markets": 6211,
    "financial-data-stock-exchanges": 6200, "credit-services": 6141, "financial-conglomerates": 6199,
    "insurance-life": 6311, "insurance-property-casualty": 6331, "insurance-diversified": 6331,
    "insurance-reinsurance": 6331, "insurance-specialty": 6351, "insurance-brokers": 6411,
    "real-estate-development": 6552, "real-estate-services": 6531, "real-estate-diversified": 6512,
    "reit-healthcare-facilities": 6798, "reit-hotel-motel": 6798, "reit-industrial": 6798, "reit-office": 6798,
    "reit-residential": 6798, "reit-retail": 6798, "reit-specialty": 6798, "reit-diversified": 6798,
    "reit-mortgage": 6798, "beverages-brewers": 2082, "beverages-wineries-distilleries": 2085,
    "beverages-non-alcoholic": 2086, "confectioners": 2060, "farm-products": 100, "household-personal-products": 2840,
    "packaged-foods": 2000, "education-training-services": 8200, "discount-stores": 5331, "food-distribution": 5140,
    "grocery-stores": 5411, "tobacco": 2111, "biotechnology": 2836, "drug-manufacturers-general": 2834,
    "drug-manufacturers-specialty-generic": 2834, "healthcare-plans": 6324, "medical-care-facilities": 8062,
    "pharmaceutical-retailers": 5912, "health-information-services": 7374, "medical-devices": 3845,
    "medical-instruments-supplies": 3841, "diagnostics-research": 8071, "medical-distribution": 5122,
    "utilities-regulated-electric": 4911, "utilities-regulated-gas": 4924, "utilities-regulated-water": 4941,
    "utilities-diversified": 4931, "utilities-independent-power-producers": 4911, "utilities-renewable": 4911,
    "advertising-agencies": 7311, "publishing": 2711, "broadcasting": 4833, "entertainment": 7812,
    "internet-content-information": 7370, "electronic-gaming-multimedia": 7372, "telecom-services": 4813,
    "oil-gas-integrated": 2911, "oil-gas-e-p": 1311, "oil-gas-drilling": 1381, "oil-gas-equipment-services": 1389,
    "oil-gas-midstream": 4922, "oil-gas-refining-marketing": 2911, "thermal-coal": 1220, "uranium": 1090,
    "aerospace-defense": 3760, "specialty-business-services": 7389, "consulting-services": 8742,
    "rental-leasing-services": 7350, "security-protection-services": 7380, "staffing-employment-services": 7363,
    "conglomerates": 3490, "engineering-construction": 1600, "infrastructure-operations": 4900,
    "building-products-equipment": 3430, "farm-heavy-construction-machinery": 3523, "industrial-distribution": 5080,
    "business-equipment-supplies": 3570, "specialty-industrial-machinery": 3560, "metal-fabrication": 3440,
    "pollution-treatment-controls": 3560, "tools-accessories": 3420, "electrical-equipment-parts": 3600,
    "airports-air-services": 4581, "airlines": 4512, "railroads": 4011, "marine-shipping": 4412, "trucking": 4213,
    "integrated-freight-logistics": 4210, "waste-management": 4953, "information-technology-services": 7370,
    "software-application": 7372, "software-infrastructure": 7372, "communication-equipment": 3663,
    "computer-hardware": 3571, "consumer-electronics": 3651, "electronic-components": 3670,
    "electronics-computer-distribution": 5045, "scientific-technical-instruments": 3825, "semiconductors": 3674,
    "semiconductor-equipment-materials": 3559, "solar": 3674,
}


def industry_group(sic: int | None, digits: int) -> int | None:
    return None if not sic else sic // 10 ** (4 - digits)
