"""
zone_manager.py – Simple station metadata store.

In the multi-camera architecture each camera covers exactly ONE station,
so zone hit-testing is no longer needed.  This module just provides
a convenient lookup by station ID.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional

from config import STATIONS


@dataclass
class Station:
    id: int
    name: str
    color: tuple   # BGR


class ZoneManager:
    """Lightweight station registry — no pixel geometry needed."""

    def __init__(self) -> None:
        self._map: Dict[int, Station] = {
            cfg.id: Station(id=cfg.id, name=cfg.name, color=cfg.color)
            for cfg in STATIONS
        }
        self.stations: List[Station] = list(self._map.values())

    def get_station_by_id(self, station_id: int) -> Optional[Station]:
        return self._map.get(station_id)
