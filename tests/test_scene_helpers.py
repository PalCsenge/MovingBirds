from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

from movingbirds.blender import scene


def playback_scale():
    arguments = SimpleNamespace(vertical_exaggeration=20.0, bird_size=None)
    return scene.SceneScale({"scene": {"origin": {"latitude": 40.0, "longitude": 5.0}, "meters_per_unit": 1000.0,
                                       "extent": {"min": [-1000.0, -1500.0], "max": [1000.0, 1500.0]}}}, arguments)


def test_playback_window_maps_dates_to_days_and_clamps():
    prediction = {"start_date": "2017-01-01", "days": 365}
    assert scene.playback_window(prediction) == (0, 364)
    assert scene.playback_window(prediction, date(2017, 8, 1), date(2017, 10, 31)) == (212, 303)
    assert scene.playback_window(prediction, date(2016, 5, 1), date(2019, 1, 1)) == (0, 364)
    assert scene.playback_window(prediction, date(2017, 9, 1), date(2017, 3, 1)) == (243, 243)


def test_points_are_projected_like_the_scene_and_gaps_stay_empty():
    scale = playback_scale()
    projected = scene.project_points(scale, [[48.0, 9.0], None])
    assert projected[0] == pytest.approx(scale.project(48.0, 9.0))
    assert np.isnan(projected[1]).all()


def test_headings_point_along_the_next_flight_and_rest_days_are_not_travel():
    track = np.array([[[0.0, 0.0], [0.0, 0.0], [0.0, -100.0], [-100.0, -100.0], [-100.0, -100.0]],
                      [[5.0, 5.0]] * 5])
    headings, travelling = scene.travel_headings(track, threshold=30.0)
    assert travelling.tolist() == [[0.0, 1.0, 1.0, 0.0, 0.0], [0.0] * 5]
    assert headings[0].tolist() == [[0.0, -1.0], [0.0, -1.0], [-1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]]
    assert headings[1].tolist() == [[0.0, -1.0]] * 5


def test_trails_break_at_gaps_and_remember_the_day():
    track = np.array([[[0.0, 0.0], [1.0, 0.0], [np.nan, np.nan], [3.0, 0.0], [4.0, 0.0]]])
    points, edges, day = scene.trail_segments(track)
    assert points.tolist() == [[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
    assert edges.tolist() == [[0, 1], [2, 3]]
    assert day.tolist() == [0, 1, 3, 4]


def test_playback_tracks_follow_the_medoid_member_inside_the_window():
    line = [[48.0 - 0.5 * day, 9.0] for day in range(6)]
    prediction = {"tracks": [{"medoid": 1, "members": [[[40.0, 0.0]] * 6, line], "actual": [line[0], None, *line[2:]]}]}
    tracks = scene.playback_tracks(prediction, playback_scale(), 1, 4)
    assert tracks["members"].shape == (1, 2, 4, 2) and tracks["actual"].shape == (1, 4, 2)
    assert tracks["medoid"][0, 0] == pytest.approx(playback_scale().project(47.5, 9.0))
    assert np.isnan(tracks["actual"][0, 0]).all() and np.isfinite(tracks["actual"][0, 1:]).all()


def test_top_down_camera_fits_wide_and_tall_scenes():
    assert scene.top_down_scale(1000.0, 500.0, 2.0) == pytest.approx(1050.0)
    assert scene.top_down_scale(1000.0, 1500.0, 2.0) == pytest.approx(3150.0)
    assert scene.top_down_scale(1000.0, 1500.0, 0.75) == pytest.approx(1575.0)


def test_smoothing_keeps_the_length_and_the_mean_of_a_line():
    line = np.column_stack([np.arange(30.0), np.zeros(30), np.full(30, 500.0)])
    smooth = scene.smooth_path(line, 10)
    assert smooth.shape == line.shape
    assert smooth[15] == pytest.approx(line[15], abs=0.6)
    assert smooth[0, 0] > line[0, 0] - 1e-9


def test_chase_camera_stays_behind_and_above_the_followed_bird():
    centre = np.column_stack([np.zeros(40), 12.0 * np.arange(40), np.full(40, 600.0)])
    eye, target = scene.camera_path(centre, "chase")
    assert eye[20] == pytest.approx(target[20] + [0.0, -25.0, 6.0], abs=0.5)
    side, _ = scene.camera_path(centre, "side")
    assert side[20, 0] == pytest.approx(30.0, abs=0.5)
    top, _ = scene.camera_path(centre, "top", spread=200.0)
    assert top[20, 2] - target[20, 2] == 400.0


def test_the_camera_follows_the_bird_closest_to_the_middle_of_the_flock():
    t = np.arange(20, dtype=float)
    birds = np.stack([np.column_stack([np.full(20, x), 12.0 * t, np.full(20, 600.0)]) for x in (0.0, 30.0, 45.0, 200.0)])
    assert scene.focus_bird(birds) == 2
    assert scene.flock_spread(birds) == pytest.approx(np.sqrt(np.mean((np.array([0, 30, 45, 200]) - 68.75) ** 2)))


def test_frames_follow_the_playback_speed_and_the_clock_reads_local_time():
    assert scene.flight_frame(10.0, 0.0, 24, 1.0) == 241.0
    assert scene.flight_frame(10.0, 4.0, 24, 2.0) == 73.0
    assert scene.clock(11.0, 65.0) == "11:01:05"
    assert scene.clock(23.999, 10.0) == "00:00:06"


def test_sun_direction_points_toward_the_sun():
    assert scene.sun_direction(90.0, 0.0) == pytest.approx((0.0, 0.0, 1.0), abs=1e-9)
    assert scene.sun_direction(0.0, 90.0) == pytest.approx((1.0, 0.0, 0.0), abs=1e-9)
    assert scene.sun_direction(30.0, 180.0) == pytest.approx((0.0, -np.cos(np.radians(30)), 0.5), abs=1e-9)


def test_journey_camera_stays_behind_the_flock_core_backs_off_for_a_loose_flock_and_keeps_its_heading_while_circling():
    straight = np.column_stack([12.0 * np.arange(60), np.zeros(60), np.full(60, 800.0)])
    eyes, targets, heading = scene.follow_camera(straight, np.full(60, 10.0), 0, (0.0, 1.0))
    back, side, up = scene.JOURNEY_CAMERA
    assert heading == pytest.approx((1.0, 0.0))
    assert eyes[40] == pytest.approx(targets[40] + [back, 0.0, up])
    assert targets[40] == pytest.approx(straight[33:41].mean(axis=0))
    loose, _, _ = scene.follow_camera(straight, np.full(60, 2.0 * scene.CAMERA_SPREAD_M), 0, (0.0, 1.0))
    assert loose[40] == pytest.approx(targets[40] + [2.0 * back, 0.0, 2.0 * up])
    angle = np.radians(18.0 * np.arange(60))
    circle = np.column_stack([30.0 * np.cos(angle), 30.0 * np.sin(angle), np.full(60, 800.0)])
    eyes, targets, heading = scene.follow_camera(circle, np.zeros(60), 30, (1.0, 0.0))
    assert len(eyes) == 30 and heading == pytest.approx((1.0, 0.0))
    assert eyes[:, 0] - targets[:, 0] == pytest.approx(np.full(30, back))


def test_flock_core_ignores_stragglers():
    birds = np.array([[[0.0, 0.0, 500.0]], [[10.0, 0.0, 500.0]], [[20.0, 0.0, 500.0]], [[5000.0, 0.0, 900.0]]]).transpose(1, 0, 2)
    core, spread = scene.flock_core(birds)
    assert core[0] == pytest.approx((15.0, 0.0, 500.0)) and spread[0] == pytest.approx(10.0)


def test_height_field_interpolates_between_pixel_centres_like_the_image_texture():
    heights = np.array([[0.0, 100.0], [200.0, 300.0]])
    assert scene.bilinear(heights, 0.25, 0.25) == pytest.approx(0.0)
    assert scene.bilinear(heights, 0.75, 0.75) == pytest.approx(300.0)
    assert scene.bilinear(heights, 0.5, 0.5) == pytest.approx(150.0)
    assert scene.bilinear(heights, np.array([0.5, -1.0]), np.array([0.25, 2.0])).tolist() == pytest.approx([50.0, 200.0])


def test_waiting_storks_stand_close_around_the_roost_facing_every_way():
    points, yaw = scene.waiting_storks((500.0, -200.0), 40, 0)
    assert points.shape == (40, 3) and yaw.shape == (40,)
    assert np.hypot(points[:, 0] - 500.0, points[:, 1] + 200.0).max() <= scene.WAITING_SPREAD_M
    assert (points[:, 2] == 0.0).all() and yaw.std() > 1.0
    assert np.array_equal(scene.waiting_storks((500.0, -200.0), 40, 0)[0], points)


def test_journey_frames_run_in_real_time_and_the_status_reads_minutes_and_kilometres():
    assert scene.journey_frame(0.0) == 1.0 and scene.journey_frame(10.0) == 1.0 + 10 * scene.JOURNEY_FPS
    text = scene.journey_status({"second": 125, "distance_m": 4321.0, "agl_m": 412.4})
    assert text == "2 perc 05 mp, a cél 4.3 km-re, 412 m a talaj felett"


def test_journey_status_counts_the_storks_in_the_air_and_on_the_ground():
    phases = {"ground": 3, "takeoff": 2, "air": 5, "landing": 0, "landed": 0}
    text = scene.journey_status({"second": 65, "distance_m": 1500.0, "agl_m": 120.4, "phases": phases})
    assert text == "1 perc 05 mp, a cél 1.5 km-re, 7 a levegőben (120 m a talaj felett), 3 a földön"
    landed = {"ground": 10, "takeoff": 0, "air": 0, "landing": 0, "landed": 10}
    assert scene.journey_status({"second": 600, "distance_m": 20.0, "agl_m": 0.0, "phases": landed}).endswith(", 10 a földön")
    arriving = {"ground": 4, "takeoff": 0, "air": 2, "landing": 4, "landed": 4}
    text = scene.journey_status({"second": 900, "distance_m": 80.0, "agl_m": 95.0, "phases": arriving})
    assert text.endswith(", 6 a levegőben (95 m a talaj felett, 4 leszállóban), 4 a földön")
    assert scene.compass_to_yaw([90.0, 0.0, 180.0]) == pytest.approx([0.0, np.pi / 2, -np.pi / 2])
