import math
from datetime import date, datetime, timedelta, timezone

import numpy as np

EARTH_RADIUS_M = 6_371_000.0
GRAVITY = 9.81


class LocalProjection:
    def __init__(self, latitude, longitude):
        self.latitude, self.longitude = float(latitude), float(longitude)
        self.kx = math.radians(1.0) * EARTH_RADIUS_M * math.cos(math.radians(self.latitude))
        self.ky = math.radians(1.0) * EARTH_RADIUS_M

    def to_xy(self, latitude, longitude):
        x = (np.asarray(longitude, dtype=float) - self.longitude) * self.kx
        y = (np.asarray(latitude, dtype=float) - self.latitude) * self.ky
        return x, y

    def to_latlon(self, x, y):
        return (self.latitude + np.asarray(y, dtype=float) / self.ky,
                self.longitude + np.asarray(x, dtype=float) / self.kx)


def wrap_deg(angle):
    return (np.asarray(angle, dtype=float) + 180.0) % 360.0 - 180.0


def compass_unit(heading_deg):
    radians = np.radians(heading_deg)
    return np.sin(radians), np.cos(radians)


def compass_heading(dx, dy):
    return np.degrees(np.arctan2(dx, dy)) % 360.0


def bank_angle_deg(speed_ms, turn_deg_s):
    return np.degrees(np.arctan(np.asarray(speed_ms) * np.radians(turn_deg_s) / GRAVITY))


def _solar_terms(day_of_year, hour_utc):
    gamma = 2.0 * math.pi / 365.0 * (day_of_year - 1 + (hour_utc - 12.0) / 24.0)
    equation_of_time = 229.18 * (0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
                                 - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma))
    declination = (0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma) - 0.006758 * math.cos(2 * gamma)
                   + 0.000907 * math.sin(2 * gamma) - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma))
    return equation_of_time, declination


def solar_to_utc(day, solar_hour, longitude):
    day_of_year = day.timetuple().tm_yday
    equation_of_time, _ = _solar_terms(day_of_year, solar_hour - longitude / 15.0)
    hour_utc = solar_hour - longitude / 15.0 - equation_of_time / 60.0
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(hours=hour_utc)


def _solar_gamma(moment_utc_seconds):
    seconds = np.asarray(moment_utc_seconds, dtype=float)
    moments = np.floor(seconds).astype("int64").astype("datetime64[s]")
    day_of_year = (moments.astype("datetime64[D]") - moments.astype("datetime64[Y]").astype("datetime64[D]")).astype(float) + 1.0
    hour_utc = (seconds % 86400.0) / 3600.0
    return hour_utc, 2.0 * np.pi / 365.0 * (day_of_year - 1.0 + (hour_utc - 12.0) / 24.0)


def solar_hour_of(moment_utc_seconds, longitude):
    hour_utc, gamma = _solar_gamma(moment_utc_seconds)
    equation_of_time = 229.18 * (0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
                                 - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma))
    return (hour_utc + np.asarray(longitude, dtype=float) / 15.0 + equation_of_time / 60.0) % 24.0


def sun_direction(moment_utc_seconds, latitude, longitude):
    _, gamma = _solar_gamma(moment_utc_seconds)
    declination = (0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma) - 0.006758 * np.cos(2 * gamma)
                   + 0.000907 * np.sin(2 * gamma) - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma))
    hour_angle = np.radians(15.0 * (solar_hour_of(moment_utc_seconds, longitude) - 12.0))
    lat = np.radians(np.asarray(latitude, dtype=float))
    east = -np.cos(declination) * np.sin(hour_angle)
    north = np.cos(lat) * np.sin(declination) - np.sin(lat) * np.cos(declination) * np.cos(hour_angle)
    up = np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(declination) * np.cos(hour_angle)
    return np.broadcast_arrays(east, north, up)


def sun_position(day, solar_hour, latitude, longitude):
    if isinstance(day, datetime):
        day = day.date()
    day_of_year = date(day.year, day.month, day.day).timetuple().tm_yday
    _, declination = _solar_terms(day_of_year, solar_hour - longitude / 15.0)
    hour_angle = math.radians(15.0 * (solar_hour - 12.0))
    lat = math.radians(latitude)
    sin_elevation = math.sin(lat) * math.sin(declination) + math.cos(lat) * math.cos(declination) * math.cos(hour_angle)
    elevation = math.asin(max(-1.0, min(1.0, sin_elevation)))
    cos_azimuth = (math.sin(declination) - math.sin(elevation) * math.sin(lat)) / max(math.cos(elevation) * math.cos(lat), 1e-9)
    azimuth = math.degrees(math.acos(max(-1.0, min(1.0, cos_azimuth))))
    if hour_angle > 0:
        azimuth = 360.0 - azimuth
    return {"elevation_deg": round(math.degrees(elevation), 2), "azimuth_deg": round(azimuth, 2)}
