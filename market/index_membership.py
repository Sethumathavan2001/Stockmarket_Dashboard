"""
Which NSE indices a stock belongs to (shown on the Paper Trading page next to the stock's name).

  GET /api/market/stock-indices/<code>/  ->  {"code", "symbol", "indices": [{name, group, key}], "as_of", "source"}
  GET /api/market/index-stocks/?name=NIFTY 50  ->  the stocks inside one index (the Index Analysis page's popup):
      {"name", "known", "stocks": [{symbol, company, industry, code, leverage, five_x}], "count", "as_of", "source"}

Constituent lists are the official CSV files on niftyindices.com (NSE Indices Ltd.), downloaded once a
day and kept in logs/index_constituents.json, so a restart doesn't re-download them.  `key` links an
index to the live strip / popup chart above the navbar (indices.CHART_SYMBOLS) when there is one.
SENSEX (a BSE index) is not covered - BSE publishes no comparable list.
"""
import csv
import io
import json
import logging
import threading
from datetime import datetime, timedelta
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse
from django.views.decorators.http import require_GET

from prediction.market_time import IST

logger = logging.getLogger(__name__)

STORE = Path(settings.BASE_DIR) / "logs" / "index_constituents.json"
MAX_AGE = timedelta(days=1)
BASE_URL = "https://www.niftyindices.com/IndexConstituent/{}.csv"
# (label, niftyindices file, group, key of the live strip / popup chart or None)
INDICES = [
    ("NIFTY 50", "ind_nifty50list", "broad", "nifty50"),
    ("NIFTY NEXT 50", "ind_niftynext50list", "broad", None),
    ("NIFTY MIDCAP 100", "ind_niftymidcap100list", "broad", "midcap100"),
    ("NIFTY SMALLCAP 100", "ind_niftysmallcap100list", "broad", "smallcap100"),
    ("NIFTY MIDCAP SELECT", "ind_niftymidcapselect_list", "broad", None),
    ("NIFTY 500", "ind_nifty500list", "broad", None),
    ("NIFTY BANK", "ind_niftybanklist", "sector", "banknifty"),
    ("NIFTY FIN SERVICE", "ind_niftyfinancelist", "sector", "finnifty"),
    ("NIFTY IT", "ind_niftyitlist", "sector", "niftyit"),
    ("NIFTY AUTO", "ind_niftyautolist", "sector", None),
    ("NIFTY PHARMA", "ind_niftypharmalist", "sector", None),
    ("NIFTY HEALTHCARE", "ind_niftyhealthcarelist", "sector", None),
    ("NIFTY FMCG", "ind_niftyfmcglist", "sector", None),
    ("NIFTY METAL", "ind_niftymetallist", "sector", None),
    ("NIFTY ENERGY", "ind_niftyenergylist", "sector", None),
    ("NIFTY OIL & GAS", "ind_niftyoilgaslist", "sector", None),
    ("NIFTY REALTY", "ind_niftyrealtylist", "sector", None),
    ("NIFTY PSU BANK", "ind_niftypsubanklist", "sector", None),
    ("NIFTY MEDIA", "ind_niftymedialist", "sector", None),
    ("NIFTY CONSUMER DURABLES", "ind_niftyconsumerdurableslist", "sector", None),
]
_lock = threading.Lock()
_mem = {"data": None}


def _download():
    from curl_cffi import requests as cr

    s = cr.Session(impersonate="chrome")
    members, details, failed = {}, {}, []
    for label, f, _group, _key in INDICES:
        try:
            r = s.get(BASE_URL.format(f), timeout=20)
            text = r.text.strip()
            if r.status_code != 200 or not text.startswith("Company Name"):
                raise ValueError(f"HTTP {r.status_code}")
            rows = [{k.strip(): (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(io.StringIO(text))]
            rows = [row for row in rows if row.get("Symbol")]
            members[label] = sorted({row["Symbol"] for row in rows})
            for row in rows:
                details[row["Symbol"]] = [row.get("Company Name", ""), row.get("Industry", "")]
        except Exception as exc:                      # one missing list must not stop the rest
            logger.warning("index constituents %s failed: %s", label, exc)
            failed.append(label)
    return {"as_of": datetime.now(IST).isoformat(), "members": members, "details": details, "failed": failed}


def constituents():
    """{index label: [symbols]} - from memory, the file on disk, or a fresh download (at most once a day)."""
    with _lock:
        data = _mem["data"]
        if data is None and STORE.exists():
            try:
                data = json.loads(STORE.read_text(encoding="utf-8"))
            except ValueError:
                data = None
        fresh = data and datetime.now(IST) - datetime.fromisoformat(data["as_of"]) < MAX_AGE
        if fresh and ("details" not in data or any(i[0] not in data["members"] and i[0] not in data.get("failed", [])
                                                   for i in INDICES)):
            fresh = False                             # saved before an index or the company names were kept
        if not fresh:
            new = _download()
            if new["members"]:
                if data and new["failed"]:            # keep yesterday's list for an index that failed today
                    for label in new["failed"]:
                        if label in data.get("members", {}):
                            new["members"][label] = data["members"][label]
                    new["details"] = {**data.get("details", {}), **new["details"]}
                data = new
                STORE.parent.mkdir(exist_ok=True)
                STORE.write_text(json.dumps(data), encoding="utf-8")
        _mem["data"] = data
        return data or {"as_of": None, "members": {}, "failed": [i[0] for i in INDICES]}


def indices_for(code):
    symbol = code.upper().removesuffix(".NS").removesuffix(".BO")
    data = constituents()
    out = [{"name": label, "group": group, "key": key}
           for label, _f, group, key in INDICES if symbol in data["members"].get(label, ())]
    return {"code": code, "symbol": symbol, "indices": out, "as_of": data["as_of"], "source": "niftyindices.com"}


@require_GET
def stock_indices_api(request, code):
    return JsonResponse(indices_for(code))


NO_LIST = {"SENSEX": "BSE publishes no constituent list that can be read here.",
           "BANKEX": "BSE publishes no constituent list that can be read here.",
           "INDIA VIX": "India VIX is a volatility index worked out from NIFTY options - it holds no stocks."}


def stocks_in(name):
    """The stocks inside one index, with company, industry and the dashboard's own record of each (leverage)."""
    from .models import LEVERAGE_MIN, Company

    label = name.strip().upper()
    if label not in {i[0] for i in INDICES}:
        return {"name": name, "known": False, "stocks": [], "count": 0,
                "reason": NO_LIST.get(label, "No constituent list is kept for this index.")}
    data = constituents()
    symbols = data["members"].get(label)
    if symbols is None:
        return {"name": label, "known": False, "stocks": [], "count": 0,
                "reason": "niftyindices.com could not be read for this index today - try again later."}
    details = data.get("details", {})
    ours = {c.code.removesuffix(".NS"): c for c in Company.objects.filter(code__in=[f"{s}.NS" for s in symbols])}
    stocks = []
    for sym in symbols:
        company, industry = details.get(sym, ["", ""])
        c = ours.get(sym)
        stocks.append({"symbol": sym, "company": company or (c.name if c else ""), "industry": industry or (c.sector if c else ""),
                       "code": c.code if c else None, "leverage": c.leverage if c else None,
                       "five_x": bool(c and c.leverage and c.leverage >= LEVERAGE_MIN)})
    return {"name": label, "known": True, "stocks": stocks, "count": len(stocks), "as_of": data["as_of"], "source": "niftyindices.com"}


@require_GET
def index_stocks_api(request):
    return JsonResponse(stocks_in(request.GET.get("name") or ""))
