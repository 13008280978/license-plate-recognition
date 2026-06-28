from __future__ import annotations

from app.config import resolve_project_path
from app.utils.geometry import bbox_center, point_in_polygon
from app.utils.io_utils import load_text_set
from app.utils.text_utils import normalize_plate_text


class RuleEngine:
    def __init__(self, config: dict):
        self.config = config
        self.blacklist: set[str] = set()
        self.whitelist: set[str] = set()
        self.reload_lists()

    def reload_lists(self) -> None:
        rules = self.config.get("rules", {})
        blacklist_cfg = rules.get("plate_blacklist", {})
        whitelist_cfg = rules.get("plate_whitelist", {})

        if blacklist_cfg.get("enabled", False):
            self.blacklist = load_text_set(resolve_project_path(self.config, blacklist_cfg.get("path", "")))
        else:
            self.blacklist = set()

        if whitelist_cfg.get("enabled", False):
            self.whitelist = load_text_set(resolve_project_path(self.config, whitelist_cfg.get("path", "")))
        else:
            self.whitelist = set()

    def evaluate(self, detections: list[dict], plates: list[dict], image_shape=None) -> list[dict]:
        rules = self.config.get("rules", {})
        alerts: list[dict] = []

        person_count = sum(1 for item in detections if item.get("category") == "person")
        animal_count = sum(1 for item in detections if item.get("category") == "animal")

        if rules.get("animal_intrusion", {}).get("enabled", False) and animal_count > 0:
            alerts.append(
                {
                    "type": "animal_intrusion",
                    "level": "medium",
                    "message": f"检测到动物入侵，共 {animal_count} 个目标。",
                }
            )

        crowd_cfg = rules.get("crowding", {})
        threshold = int(crowd_cfg.get("person_threshold", 5))
        if crowd_cfg.get("enabled", False) and person_count > threshold:
            alerts.append(
                {
                    "type": "crowding",
                    "level": "medium",
                    "message": f"人员聚集预警：当前人数 {person_count}，超过阈值 {threshold}。",
                }
            )

        zone_cfg = rules.get("restricted_zone", {})
        if zone_cfg.get("enabled", False):
            monitored = set(zone_cfg.get("monitored_categories", []))
            polygon = zone_cfg.get("polygon", [])
            zone_hits = [
                det for det in detections if det.get("category") in monitored and point_in_polygon(bbox_center(det.get("bbox", [0, 0, 0, 0])), polygon)
            ]
            if zone_hits:
                involved = sorted({item.get("category_label", item.get("category", "目标")) for item in zone_hits})
                alerts.append(
                    {
                        "type": "restricted_zone",
                        "level": "high",
                        "message": f"限制区域闯入：{ '、'.join(involved) }。",
                    }
                )

        for plate in plates:
            plate_text = normalize_plate_text(plate.get("text", ""))
            if not plate_text:
                continue
            if self.blacklist and plate_text in self.blacklist:
                alerts.append(
                    {
                        "type": "blacklist_plate",
                        "level": "high",
                        "message": f"检测到黑名单车辆：{plate_text}。",
                    }
                )
            if self.whitelist and plate_text not in self.whitelist:
                alerts.append(
                    {
                        "type": "non_whitelist_plate",
                        "level": "medium",
                        "message": f"检测到非白名单车辆：{plate_text}。",
                    }
                )

        deduped: list[dict] = []
        seen_messages: set[str] = set()
        for alert in alerts:
            msg = alert.get("message", "")
            if msg in seen_messages:
                continue
            seen_messages.add(msg)
            deduped.append(alert)
        return deduped
