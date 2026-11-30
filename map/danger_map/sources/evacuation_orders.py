"""Official evacuation orders in effect (county emergency management). Context, not scored.

Leon County Emergency Management publishes evacuation orders on its web pages and through alerts,
not as a machine-readable feed, so this source is replay-only
(live_enabled = False): in live mode the app says it does not know, instead of claiming "no order".
NWS alerts with "Evacuation" in the event name are checked separately by the official-picture
endpoint.

Raw payload (fixtures): {"source", "updated_at" (ISO), "orders": [{"id", "zone", "level"
(mandatory | voluntary), "area_desc", "issued_at", "expires_at", "url"}]}
Normalized value: {"orders": [...same, times in UTC...], "updated_at", "source"}
"""
from __future__ import annotations

from typing import Any

from .base import Context, Source, SourceError, iso_time


class EvacuationOrders(Source):
    name = "evacuation_orders"
    title = "Evacuation orders (county emergency management)"
    url = "https://www.leoncountyfl.gov/ei/"
    poll_seconds = 300
    kind = "context"
    live_enabled = False

    async def fetch_raw(self, client, ctx: Context) -> Any:
        raise SourceError("no machine-readable evacuation-order feed for Leon County; replay only")

    def parse(self, raw: Any, ctx: Context) -> dict:
        if not isinstance(raw, dict) or not isinstance(raw.get("orders"), list):
            raise SourceError("expected {'orders': [...]}")
        orders = []
        for o in raw["orders"]:
            if not isinstance(o, dict):
                continue
            orders.append({**o, "issued_at": iso_time(o.get("issued_at")), "expires_at": iso_time(o.get("expires_at"))})
        return {"orders": orders, "updated_at": iso_time(raw.get("updated_at")), "source": raw.get("source")}


def make() -> Source:
    return EvacuationOrders()
