import time
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from types import SimpleNamespace as NS
from unittest import mock

from django.core.cache import cache, caches
from django.test import TestCase

from market.models import Company

from . import fetch

RSS = b"""<?xml version="1.0" encoding="UTF-8"?><rss><channel>
<item><title>Coal India Q2 profit jumps 20%</title><link>https://example.com/a</link>
  <description>&lt;p&gt;Strong &lt;b&gt;offtake&lt;/b&gt;&lt;/p&gt;</description><pubDate>Thu, 15 Oct 2026 09:30:00 +0530</pubDate></item>
<item><title>RBI keeps rates unchanged</title><link>https://example.com/b</link><pubDate>Thu, 15 Oct 2026 10:00:00 +0530</pubDate></item>
<item><title>Bad link</title><link>javascript:alert(1)</link></item>
</channel></rss>"""

GOOGLE = b"""<?xml version="1.0" encoding="UTF-8"?><rss><channel>
<item><title>Coal India\xe2\x80\x99s offtake rises - Moneycontrol</title><link>https://news.google.com/x</link>
  <source url="https://moneycontrol.com">Moneycontrol</source><pubDate>Wed, 14 Oct 2026 08:00:00 GMT</pubDate></item>
</channel></rss>"""

NSE = [
    {"symbol": "COALINDIA", "sm_name": "Coal India Limited", "desc": "Outcome of Board Meeting",
     "attchmntText": "Results for the quarter", "an_dt": "15-Oct-2026 16:05:00",
     "attchmntFile": "https://nsearchives.nseindia.com/x.pdf", "smIndustry": "Mining"},
    {"symbol": "OTHERCO", "sm_name": "Other Co", "desc": "Copy of Newspaper Publication",
     "attchmntText": "Order of the court", "an_dt": "15-Oct-2026 11:00:00", "attchmntFile": ""},
]


class FetchTests(TestCase):
    def setUp(self):
        cache.clear()
        caches["shared"].clear()
        Company.objects.create(name="Coal India Limited", code="COALINDIA.NS", exchange="NSE", sector="Energy")
        Company.objects.create(name="Larsen & Toubro Limited", code="LT.NS", exchange="NSE")

    def test_parse_rss_cleans_and_drops_unsafe_links(self):
        items = fetch.parse_rss(RSS, "ET")
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["summary"], "Strong offtake")
        self.assertTrue(items[0]["time"].startswith("2026-10-15T09:30"))

    def test_google_news_publisher_and_encoding(self):
        it = fetch.parse_rss(GOOGLE, "Google News")[0]
        self.assertEqual(it["source"], "Moneycontrol")
        self.assertEqual(it["title"], "Coal India’s offtake rises")
        self.assertTrue(it["time"].startswith("2026-10-14T13:30"))          # GMT -> IST

    def test_short_names_keep_india(self):
        self.assertEqual(fetch._short_name("Coal India Limited"), "Coal India")
        self.assertEqual(fetch._short_name("Bharat Electronics Ltd."), "Bharat Electronics")

    def test_mentions(self):
        self.assertEqual(fetch.mentions("Coal India and Larsen & Toubro gain"), ["COALINDIA.NS", "LT.NS"])
        self.assertEqual(fetch.mentions("RBI policy: what it means"), [])

    def test_market_news_survives_a_dead_feed(self):
        def fake_get(url, **kw):
            if "moneycontrol" in url:
                raise fetch.SourceError("HTTP 503")
            return NS(content=RSS)
        with mock.patch.object(fetch, "_get", side_effect=fake_get):
            out = fetch.market_news()
        self.assertEqual(len(out["items"]), 2)                               # duplicates across feeds removed
        self.assertEqual(out["items"][0]["title"], "RBI keeps rates unchanged")  # newest first
        self.assertEqual(out["items"][1]["mentions"], ["COALINDIA.NS"])
        down = [s for s in out["sources"] if not s["ok"]]
        self.assertEqual([s["name"] for s in down], ["Moneycontrol"])

    def test_announcements_flag_importance_by_category(self):
        with mock.patch.object(fetch, "_nse_json", return_value=NSE):
            out = fetch.announcements(1)
        coal, other = out["items"]
        self.assertTrue(coal["important"])
        self.assertEqual(coal["code"], "COALINDIA.NS")
        self.assertFalse(other["important"])                                 # "order" in the text is not enough
        self.assertIsNone(other["code"])

    def test_stock_news_reports_partial_failure(self):
        c = Company.objects.get(code="COALINDIA.NS")
        with mock.patch.object(fetch, "_nse_json", side_effect=fetch.SourceError("NSE refused")), \
                mock.patch.object(fetch, "_get", return_value=NS(content=GOOGLE)):
            out = fetch.stock_news(c)
        self.assertEqual(len(out["news"]), 1)
        self.assertEqual(out["announcements"], [])
        self.assertIn("NSE announcements", out["errors"][0])


class GoogleNewsTests(TestCase):
    """Google News refuses bursts (HTTP 429): results are shared, requests spaced, and a 429 pauses them all."""

    def setUp(self):
        cache.clear()
        caches["shared"].clear()
        self.coal = Company.objects.create(name="Coal India Limited", code="COALINDIA.NS", exchange="NSE")
        self.lt = Company.objects.create(name="Larsen & Toubro Limited", code="LT.NS", exchange="NSE")
        patcher = mock.patch.object(fetch.time, "sleep")
        self.sleep = patcher.start()
        self.addCleanup(patcher.stop)

    def refused(self, retry_after=None):
        return fetch.SourceError("HTTP 429", status=429, retry_after=retry_after)

    def test_results_are_shared_between_processes(self):
        with mock.patch.object(fetch, "_nse_json", return_value=[]), \
                mock.patch.object(fetch, "_get", return_value=NS(content=GOOGLE)) as get:
            fetch.stock_news(self.coal)
            cache.clear()                                                    # another process: its own memory
            out = fetch.stock_news(self.coal)
        self.assertEqual(get.call_count, 1)
        self.assertEqual(out["news"][0]["source"], "Moneycontrol")
        self.assertEqual(out["errors"], [])

    def test_a_429_pauses_every_request_and_serves_the_last_copy(self):
        with mock.patch.object(fetch, "_get", return_value=NS(content=GOOGLE)):
            items, _ = fetch.google_news(self.coal)
        key = "news:google:COALINDIA.NS"
        caches["shared"].set(key, {**caches["shared"].get(key), "at": time.time() - fetch.GOOGLE_FRESH - 1})
        with mock.patch.object(fetch, "_get", side_effect=self.refused()) as get, \
                mock.patch.object(fetch, "_nse_json", return_value=[]), \
                self.assertLogs("news.fetch", "WARNING") as logs:
            old, note = fetch.google_news(self.coal)                         # Google refuses: the last copy
            with self.assertRaises(fetch.RateLimited):
                fetch.google_news(self.lt)                                   # paused: nothing sent, no copy
            out = fetch.stock_news(self.lt)
        self.assertEqual(old, items)
        self.assertIn("HTTP 429", note)
        self.assertIn("showing the copy from", note)
        self.assertEqual(get.call_count, 1)                                  # only the first request went out
        self.assertEqual(len(logs.records), 1)                               # one line, not one per stock
        self.assertIn("paused until", out["errors"][-1])

    def test_the_pause_follows_retry_after_and_doubles_when_refused_again(self):
        began, until = fetch._google_refused(None)
        self.assertTrue(began)
        self.assertAlmostEqual(until - time.time(), fetch.GOOGLE_PAUSE, delta=5)
        self.assertFalse(fetch._google_refused(None)[0])                     # already paused
        state = caches["shared"].get(fetch.GOOGLE_STATE)
        caches["shared"].set(fetch.GOOGLE_STATE, {**state, "paused_until": time.time() - 1})
        _, until = fetch._google_refused(None)
        self.assertAlmostEqual(until - time.time(), 2 * fetch.GOOGLE_PAUSE, delta=5)
        caches["shared"].clear()
        _, until = fetch._google_refused(120)
        self.assertAlmostEqual(until - time.time(), 120, delta=5)

    def test_requests_are_spaced(self):
        fetch._google_turn()
        self.sleep.assert_not_called()
        fetch._google_turn()
        self.assertEqual(self.sleep.call_count, 1)
        self.assertTrue(0 < self.sleep.call_args[0][0] <= fetch.GOOGLE_GAP)

    def test_retry_after_header(self):
        self.assertEqual(fetch._retry_after("120"), 120)
        later = datetime.now(timezone.utc) + timedelta(minutes=5)
        self.assertAlmostEqual(fetch._retry_after(format_datetime(later, usegmt=True)), 300, delta=5)
        self.assertIsNone(fetch._retry_after(None))
        self.assertIsNone(fetch._retry_after("soon"))


class ViewTests(TestCase):
    def setUp(self):
        cache.clear()
        Company.objects.create(name="Coal India Limited", code="COALINDIA.NS", exchange="NSE")

    def test_page_and_api(self):
        r = self.client.get("/news/")
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "NSE announcements")
        with mock.patch.object(fetch, "_get", return_value=NS(content=RSS)):
            self.assertEqual(len(self.client.get("/api/news/market/").json()["items"]), 2)
        with mock.patch.object(fetch, "_nse_json", side_effect=fetch.SourceError("down")):
            self.assertEqual(self.client.get("/api/news/announcements/?days=x").status_code, 502)
        self.assertEqual(self.client.get("/api/news/stock/NOPE/").status_code, 404)


class SentimentTests(TestCase):
    def label(self, text):
        from .sentiment import score
        return score(text)["label"]

    def test_direction_rules(self):
        self.assertEqual(self.label("L&T Finance Q2 net profit rises 33% to Rs 975 crore"), "positive")
        self.assertEqual(self.label("Jio Financial Q2: PAT drops 51% YoY"), "negative")
        self.assertEqual(self.label("Loss narrows to Rs 40 crore"), "positive")          # bad metric falling
        self.assertEqual(self.label("Net loss widens to Rs 200 crore"), "negative")
        self.assertEqual(self.label("Current account deficit narrows in August"), "positive")
        self.assertEqual(self.label("AI stock selloff eases as investors buy on dips"), "positive")

    def test_events_and_routine_phrases(self):
        self.assertEqual(self.label("Brokerage upgrades Infosys to buy, raises target"), "positive")
        self.assertEqual(self.label("MSCI weighs downgrade of Indonesia"), "negative")
        self.assertEqual(self.label("ED raid at company offices"), "negative")
        self.assertEqual(self.label("Stock split record date: last day to buy"), "neutral")
        self.assertEqual(self.label("Top stocks to watch today: Reliance, Wipro"), "neutral")
        self.assertEqual(self.label("Sebi revises settlement methodology"), "neutral")

    def test_negation_and_reasons(self):
        from .sentiment import score
        self.assertEqual(self.label("No downgrade expected for the bank"), "positive")
        r = score("Infosys profit jumps 20%")
        self.assertTrue(any("profit jumps" in c for c in r["cues"]))

    def test_feeds_carry_sentiment_and_mood(self):
        with mock.patch.object(fetch, "_get", return_value=NS(content=RSS)):
            out = fetch.market_news(refresh=True)
        self.assertTrue(all("sentiment" in it for it in out["items"]))
        self.assertEqual(out["mood"]["total"], 2)
        with mock.patch.object(fetch, "_nse_json", return_value=NSE):
            ann = fetch.announcements(1, refresh=True)
        self.assertIn("mood", ann)
