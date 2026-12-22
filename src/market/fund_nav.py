"""Mutual-fund NAV rankings from TigZig's public AMFI-derived API.

NAVs are unadjusted for unit splits and face-value changes.  This provider
excludes suspicious series rather than attempting to infer an adjustment.
"""

from collections import Counter
from datetime import date, timedelta
import json
import math
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class FundNAVError(Exception):
    """The requested universe cannot be resolved or the provider failed."""

class FundNAVCategoryError(FundNAVError):
    """The user must choose a single available category."""

    def __init__(self, message: str, choices: list[str]):
        super().__init__(message)
        self.choices = choices


class FundNAVProvider:
    BASE_URL = "https://api.tigzig.com/mf/v1"
    SOURCE_URL = "https://www.tigzig.com/apis/mf-nav"
    # Bound both remote response size and pagination; never return a partial universe.
    MAX_RESPONSE_BYTES = 25 * 1024 * 1024
    MAX_SCHEMES = 100_000

    def __init__(self, request=None, as_of=None):
        """Optionally inject a JSON request callable and a fixed as-of date."""
        if as_of is not None and not isinstance(as_of, date):
            raise ValueError("as_of must be a date")
        self._request = request
        self._as_of = as_of

    def _get(self, endpoint, params):
        if self._request is not None:
            try:
                result = self._request(endpoint, params)
            except FundNAVError:
                raise
            except Exception as exc:
                raise FundNAVError(f"TigZig {endpoint} request failed: {exc}") from exc
            if not isinstance(result, dict) or result.get("error"):
                raise FundNAVError(f"TigZig {endpoint} returned an error or invalid response: {result}")
            return result
        url = f"{self.BASE_URL}/{endpoint}?{urlencode(params)}"
        try:
            request = Request(url, headers={"Accept": "application/json", "User-Agent": "InvestmentAssistant/1.0"})
            with urlopen(request, timeout=30) as response:
                raw = response.read(self.MAX_RESPONSE_BYTES + 1)
            if len(raw) > self.MAX_RESPONSE_BYTES:
                raise FundNAVError(f"TigZig {endpoint} response exceeds the safety limit")
            result = json.loads(raw)
        except HTTPError as exc:
            raise FundNAVError(f"TigZig {endpoint} request failed: HTTP {exc.code} {exc.reason}") from exc
        except (URLError, OSError, ValueError) as exc:
            raise FundNAVError(f"TigZig {endpoint} request failed: {exc}") from exc
        if not isinstance(result, dict) or result.get("error"):
            raise FundNAVError(f"TigZig {endpoint} returned an error or invalid response: {result}")
        return result

    def _search(self, category):
        rows = []
        categories = set()
        total = None
        while True:
            page = self._get("search", {"category": category, "plan": "direct", "option": "growth", "active": "true", "limit": 100, "offset": len(rows)})
            results = page.get("results")
            count = page.get("total_matches")
            matched = page.get("matched_categories")
            if not isinstance(results, list) or not isinstance(count, int) or count < 0 or not isinstance(matched, list):
                raise FundNAVError("TigZig search returned an invalid pagination response")
            if count > self.MAX_SCHEMES:
                raise FundNAVError("TigZig search universe exceeds the safety limit")
            if total is not None and count != total:
                raise FundNAVError("TigZig search changed during pagination; no partial ranking was produced")
            total = count
            if any(not isinstance(item, dict) for item in results):
                raise FundNAVError("TigZig search returned invalid scheme metadata")
            categories.update(value.strip() for value in matched if isinstance(value, str) and value.strip())
            rows.extend(results)
            if len(rows) > total or (not results and len(rows) < total):
                raise FundNAVError("TigZig search returned incomplete pagination")
            if len(rows) == total:
                break
        codes = [str(row.get("scheme_code", "")) for row in rows]
        if len(codes) != len(set(codes)):
            raise FundNAVError("TigZig search returned duplicate schemes during pagination")
        exact = [name for name in categories if name.casefold() == category.casefold()]
        matches = exact if exact else sorted(categories, key=str.casefold)
        if len(matches) != 1:
            options = sorted(categories, key=str.casefold)
            choices = ", ".join(options) or "none"
            raise FundNAVCategoryError(f"Category '{category}' is {'ambiguous' if matches else 'not found'}; matched categories: {choices}", options)
        return matches[0], rows

    def _nav_batch(self, codes, since, until):
        payload = self._get("nav", {"schemes": ",".join(codes), "since": since.isoformat(), "to": until.isoformat()})
        schemes = payload.get("schemes")
        missing = payload.get("not_found")
        if not isinstance(schemes, list) or not isinstance(missing, list):
            raise FundNAVError("TigZig NAV returned an invalid bulk response")
        found = {}
        for item in schemes:
            if not isinstance(item, dict) or not isinstance(item.get("data"), list):
                raise FundNAVError("TigZig NAV returned invalid scheme history")
            code = str(item.get("scheme_code", ""))
            if code not in codes or code in found:
                raise FundNAVError("TigZig NAV returned unexpected or duplicate scheme codes")
            found[code] = item["data"]
        missing_codes = {str(code) for code in missing}
        if not missing_codes.issubset(set(codes)) or set(found) & missing_codes or set(found) | missing_codes != set(codes):
            raise FundNAVError("TigZig NAV returned an incomplete bulk response")
        return found, missing_codes

    def rank(self, category: str, years: int, limit: int, *, calendar_year: int | None = None) -> dict:
        if not isinstance(category, str) or not category.strip() or "," in category:
            raise FundNAVError("Specify one nonempty mutual-fund category")
        if isinstance(years, bool) or not isinstance(years, int) or years < 1 or years > 30:
            raise FundNAVError("Years must be an integer from 1 to 30")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise FundNAVError("Limit must be a positive integer")
        today = date.today()
        as_of = self._as_of or today
        if calendar_year is not None:
            if (isinstance(calendar_year, bool) or not isinstance(calendar_year, int)
                    or calendar_year < 2 or calendar_year >= min(today.year, as_of.year)):
                raise FundNAVError("Calendar year must be a completed year from 2 onward")
            start = date(calendar_year - 1, 12, 31)
            end = date(calendar_year, 12, 31)
            period_kind = "calendar"
        else:
            end = as_of
            if end.year - years < 1:
                raise FundNAVError("Trailing period exceeds the supported date range")
            try:
                start = end.replace(year=end.year - years)
            except ValueError:  # February 29 in a non-leap target year
                start = end.replace(year=end.year - years, day=28)
            if (start - date.min).days < 7:
                raise FundNAVError("Trailing period exceeds the supported date range")
            period_kind = "trailing"
        category = re.sub(r"\bmid[\s-]*cap\b", "Mid Cap", category.strip(), flags=re.IGNORECASE)
        if category.casefold() in {"mid cap", "mid cap funds"}:
            category = "Mid Cap Fund"
        resolved, rows = self._search(category)
        excluded = []
        candidates = []
        for row in rows:
            code = str(row.get("scheme_code", ""))
            name = row.get("scheme_name")
            if not code.isdigit() or not isinstance(name, str) or not name.strip():
                raise FundNAVError("TigZig search returned a scheme without a valid code or name")
            reason = None
            if str(row.get("category_sub") or "").strip().casefold() != resolved.casefold():
                reason = "category mismatch or missing category"
            elif str(row.get("plan") or "").strip().casefold() != "direct" or str(row.get("option") or "").strip().casefold() != "growth":
                reason = "ambiguous or mismatched plan/option"
            elif row.get("is_active") is not True:
                reason = "inactive or ambiguous active status"
            if reason:
                excluded.append({"code": code, "name": name, "reason": reason})
            else:
                candidates.append({"scheme_code": code, "name": name, "category": resolved, "plan": "Direct", "option": "Growth"})

        # Request bounded date windows, but inspect every observation across the
        # whole return period; endpoint-only checks cannot detect intervening splits.
        states = {item["scheme_code"]: {"points": [], "reason": None} for item in candidates}
        for offset in range(0, len(candidates), 50):
            codes = [item["scheme_code"] for item in candidates[offset:offset + 50]]
            window_start = start - timedelta(days=7)
            while window_start <= end:
                window_end = window_start + timedelta(days=min(365, (end - window_start).days))
                histories, missing = self._nav_batch(codes, window_start, window_end)
                for code in missing:
                    states[code]["reason"] = "scheme not found in NAV data"
                for code, history in histories.items():
                    for point in history:
                        try:
                            if not isinstance(point, dict):
                                raise ValueError("invalid row")
                            day = date.fromisoformat(point["date"])
                            raw_nav = point["nav"]
                            if isinstance(raw_nav, bool):
                                raise ValueError("invalid NAV")
                            nav = float(raw_nav)
                            if not math.isfinite(nav) or nav <= 0 or not window_start <= day <= window_end:
                                raise ValueError("invalid NAV or date")
                        except (KeyError, TypeError, ValueError, OverflowError):
                            states[code]["reason"] = "invalid NAV or date in history"
                            continue
                        states[code]["points"].append((day, nav))
                if window_end == end:
                    break
                window_start = window_end + timedelta(days=1)

        inputs = []
        for item in candidates:
            state = states[item["scheme_code"]]
            points = sorted(state["points"])
            reason = state["reason"]
            if not reason and len({day for day, _ in points}) != len(points):
                reason = "duplicate NAV dates in history"
            start_points = [point for point in points if point[0] <= start]
            end_points = [point for point in points if point[0] <= end]
            if not reason and (not start_points or not end_points):
                reason = "incomplete history at a target date"
            if not reason:
                first, last = start_points[-1], end_points[-1]
                if (start - first[0]).days > 7 or (end - last[0]).days > 7:
                    reason = "stale NAV at a target date (more than 7 days)"
                else:
                    interval = [point for point in points if first[0] <= point[0] <= last[0]]
                    for previous, current in zip(interval, interval[1:]):
                        if current[1] > 2 * previous[1] or previous[1] > 2 * current[1]:
                            reason = f"possible unit split/face-value anomaly between {previous[0]} and {current[0]} (>2x NAV move)"
                            break
                        if (current[0] - previous[0]).days > 7:
                            reason = f"incomplete NAV history between {previous[0]} and {current[0]}"
                            break
            if reason:
                excluded.append({"code": item["scheme_code"], "name": item["name"], "reason": reason})
                continue
            inputs.append({**item, "start_date": first[0].isoformat(), "start_nav": first[1], "end_date": last[0].isoformat(), "end_nav": last[1], "return_pct": (last[1] / first[1] - 1) * 100})
        inputs.sort(key=lambda item: (-item["return_pct"], item["name"].casefold(), item["scheme_code"]))
        return {
            "category": resolved, "years": years, "start_target": start.isoformat(), "end_target": end.isoformat(),
            "period_kind": period_kind, "calendar_year": calendar_year,
            "ranked": inputs[:limit], "inputs": inputs, "excluded": excluded, "total": len(rows),
            "excluded_counts": dict(Counter(item["reason"] for item in excluded)),
            "source": "TigZig mutual fund NAV API (AMFI-derived; Amar Harolikar)",
            "source_url": self.SOURCE_URL, "as_of": as_of.isoformat(),
            "method": (
                ("Calendar-year NAV return using the last NAV on or before December 31 "
                 "of the previous year and the last NAV on or before December 31 of the requested year"
                 if period_kind == "calendar" else
                 "Trailing cumulative NAV return, not annualized")
                + "; direct growth active schemes only. NAV is unadjusted for splits and face-value changes; "
                "suspicious >2x moves are excluded. Active-only selection has survivorship bias."
            ),
        }
