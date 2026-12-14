import csv
import math

import pytest

from unity_slam_example.station_navigation import (FIELDS, check_session, empty_stations,
                                                   load_stations, open_results, pose_errors,
                                                   save_stations, summarize, validate_stations)


def test_station_recordings_round_trip_and_reject_invalid_pose(tmp_path):
    path = tmp_path / 'stations.yaml'
    data = load_stations(path)
    assert all(p is None for p in data['stations'].values())
    data['session_id'] = 'session-1'
    data['stations']['station_a'] = {'x': 1.25, 'y': -2.0, 'yaw': math.pi / 2}
    save_stations(path, data)
    assert load_stations(path) == data
    data['stations']['station_a']['x'] = float('nan')
    with pytest.raises(ValueError):
        save_stations(path, data)
    assert math.isfinite(load_stations(path)['stations']['station_a']['x'])


@pytest.mark.parametrize('pose', [dict(x=True, y=0, yaw=0), dict(x='1', y=0, yaw=0),
                                 dict(x=1, y=float('inf'), yaw=0), dict(x=1, y=2)])
def test_station_files_reject_bad_coordinates(pose):
    data = empty_stations()
    data['stations']['station_a'] = pose
    with pytest.raises(ValueError):
        validate_stations(data)


def test_wrong_frame_and_old_session_are_rejected():
    data = empty_stations()
    with pytest.raises(ValueError, match='session'):
        check_session(data, 'new')
    data['session_id'] = 'old'
    with pytest.raises(ValueError, match='session'):
        check_session(data, 'new')
    check_session(data, 'old')
    data['frame_id'] = 'odom'
    with pytest.raises(ValueError, match='map'):
        validate_stations(data)


def test_error_measurement_wraps_goal_heading():
    actual = dict(x=0, y=0, yaw=math.pi - 0.1)
    target = dict(x=3, y=4, yaw=-math.pi + 0.1)
    assert pose_errors(actual, target) == pytest.approx((5, 0.2))


def test_csv_appends_and_summary_counts_timeouts_as_failures(tmp_path, capsys):
    path = tmp_path / 'results.csv'
    for status, success, sim, wall in [('SUCCEEDED', 1, 10, 12), ('TIMEOUT', 0, 20, 30),
                                        ('SUCCEEDED', 1, 20, 24)]:
        stream, writer = open_results(path)
        with stream:
            writer.writerow(dict(station='station_a', status=status, success=success,
                                 sim_seconds=sim, wall_seconds=wall))
    with path.open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == FIELDS
        assert len(list(reader)) == 3
    summarize(path)
    output = capsys.readouterr().out
    assert '2/3 succeeded (66.7%)' in output
    assert '15.00 / 18.00 s' in output


def test_incompatible_csv_is_rejected_without_modification(tmp_path):
    path = tmp_path / 'results.csv'
    path.write_text('old,header\n')
    with pytest.raises(ValueError, match='header'):
        open_results(path)
    assert path.read_text() == 'old,header\n'


def test_results_file_cannot_be_used_by_two_routes_at_once(tmp_path):
    path = tmp_path / 'results.csv'
    stream, _ = open_results(path)
    with stream:
        with pytest.raises(BlockingIOError):
            open_results(path)
