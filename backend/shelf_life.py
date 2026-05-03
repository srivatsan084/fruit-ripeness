import logging
from typing import Dict, Tuple

try:
    from .config import DEFAULT_SHELF_LIFE
except ImportError:
    from config import DEFAULT_SHELF_LIFE

logger = logging.getLogger(__name__)

FRIDGE_TEMP = 4
ROOM_TEMP_LOW = 15
ROOM_TEMP_HIGH = 25
HIGH_HUMIDITY = 80
HUMIDITY_PENALTY = 0.1
MIN_MULTIPLIER = 0.1
MAX_MULTIPLIER = 1.0
COOL_MULTIPLIER = 0.75
ROOM_MULTIPLIER = 0.5
HOT_MULTIPLIER = 0.3

SHELF_LIFE_TABLE: Dict[str, Dict[str, Dict[str, int]]] = {
    "apple": {"fresh": {"fridge": 42, "room_temp": 10, "freezer": 240}, "early_rot": {"fridge": 14, "room_temp": 4, "freezer": 90}, "rotten": {"fridge": 0, "room_temp": 0, "freezer": 0}},
    "banana": {"fresh": {"fridge": 7, "room_temp": 5, "freezer": 90}, "early_rot": {"fridge": 3, "room_temp": 2, "freezer": 30}, "rotten": {"fridge": 0, "room_temp": 0, "freezer": 0}},
    "mango": {"fresh": {"fridge": 10, "room_temp": 5, "freezer": 180}, "early_rot": {"fridge": 4, "room_temp": 2, "freezer": 60}, "rotten": {"fridge": 0, "room_temp": 0, "freezer": 0}},
    "grape": {"fresh": {"fridge": 14, "room_temp": 3, "freezer": 240}, "early_rot": {"fridge": 6, "room_temp": 1, "freezer": 90}, "rotten": {"fridge": 0, "room_temp": 0, "freezer": 0}},
    "orange": {"fresh": {"fridge": 28, "room_temp": 10, "freezer": 180}, "early_rot": {"fridge": 10, "room_temp": 4, "freezer": 75}, "rotten": {"fridge": 0, "room_temp": 0, "freezer": 0}},
    "strawberry": {"fresh": {"fridge": 5, "room_temp": 1, "freezer": 180}, "early_rot": {"fridge": 2, "room_temp": 1, "freezer": 60}, "rotten": {"fridge": 0, "room_temp": 0, "freezer": 0}},
    "tomato": {"fresh": {"fridge": 10, "room_temp": 7, "freezer": 90}, "early_rot": {"fridge": 4, "room_temp": 3, "freezer": 30}, "rotten": {"fridge": 0, "room_temp": 0, "freezer": 0}},
}


def get_condition_multiplier(temperature: float, humidity: float) -> float:
    """Return a shelf-life adjustment multiplier from temperature and humidity.

    Args:
        temperature: Storage temperature in Celsius.
        humidity: Relative humidity percentage.

    Returns:
        Multiplier clamped between MIN_MULTIPLIER and MAX_MULTIPLIER.
    """
    if temperature < FRIDGE_TEMP:
        multiplier = MAX_MULTIPLIER
    elif temperature < ROOM_TEMP_LOW:
        multiplier = COOL_MULTIPLIER
    elif temperature <= ROOM_TEMP_HIGH:
        multiplier = ROOM_MULTIPLIER
    else:
        multiplier = HOT_MULTIPLIER

    if humidity > HIGH_HUMIDITY:
        multiplier -= HUMIDITY_PENALTY

    return max(MIN_MULTIPLIER, min(MAX_MULTIPLIER, multiplier))


def calculate_shelf_life(fruit: str, freshness: str, conditions: dict) -> dict:
    """Calculate shelf life for fridge, room temperature, and freezer storage.

    Args:
        fruit: Detected fruit name.
        freshness: Freshness label such as fresh, early_rot, or rotten.
        conditions: Dict with temp, humidity, and type keys.

    Returns:
        Dict containing fridge, room_temp, and freezer day estimates.
    """
    fruit_key = fruit.lower().strip()
    freshness_key = freshness.lower().strip()
    storage_type = str(conditions.get("type", "room_temp")).strip()
    storage_type = "room_temp" if storage_type == "room" else storage_type
    temp = float(conditions.get("temp", ROOM_TEMP_HIGH))
    humidity = float(conditions.get("humidity", 0))

    table = SHELF_LIFE_TABLE.get(fruit_key, DEFAULT_SHELF_LIFE)
    baselines = table.get(freshness_key, table.get("fresh", DEFAULT_SHELF_LIFE["fresh"]))
    multiplier = get_condition_multiplier(temp, humidity)
    result = dict(baselines)

    if storage_type in result:
        result[storage_type] = max(0, round(result[storage_type] * multiplier))
    result["fridge"] = max(result["fridge"], result["room_temp"])
    result["freezer"] = max(result["freezer"], result["fridge"])

    logger.debug("Shelf life for %s/%s: %s", fruit_key, freshness_key, result)
    return result


def get_fruit_list() -> list[str]:
    """Return supported fruit names.

    Args:
        None.

    Returns:
        Sorted list of fruits in SHELF_LIFE_TABLE.
    """
    return sorted(SHELF_LIFE_TABLE)
