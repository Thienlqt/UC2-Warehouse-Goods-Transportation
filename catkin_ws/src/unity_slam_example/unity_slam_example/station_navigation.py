"""Record named map poses, run move_base goals, and log navigation trials.

ROS imports are deferred so listing stations and summarizing CSVs work offline.
Timeouts use wall time so pausing Unity cannot leave a command waiting forever.
"""

import argparse
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time

import yaml


DEFAULT_DIR = Path.home() / '.ros' / 'uc2'
FIELDS = ['started_utc', 'session_id', 'station', 'status', 'success',
          'sim_seconds', 'wall_seconds', 'start_x', 'start_y', 'start_yaw',
          'goal_x', 'goal_y', 'goal_yaw', 'final_x', 'final_y', 'final_yaw',
          'position_error_m', 'yaw_error_rad', 'message']
TERMINAL = {2: 'PREEMPTED', 3: 'SUCCEEDED', 4: 'ABORTED', 5: 'REJECTED',
            8: 'RECALLED', 9: 'LOST'}


def empty_stations():
    return {'frame_id': 'map', 'session_id': None,
            'stations': dict.fromkeys(('storage', 'station_a', 'station_b', 'station_c'))}


def station_name(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', value):
        raise ValueError('Station names must use lowercase letters, digits and underscores.')
    return value


def validate_stations(data):
    if not isinstance(data, dict) or data.get('frame_id') != 'map':
        raise ValueError('Station file must declare frame_id: map.')
    if not isinstance(data.get('stations'), dict):
        raise ValueError('Station file must contain a stations mapping.')
    if data.get('session_id') is not None and not isinstance(data['session_id'], str):
        raise ValueError('session_id must be a string or null.')
    for name, pose in data['stations'].items():
        station_name(name)
        if pose is None:
            continue
        if not isinstance(pose, dict) or set(pose) != {'x', 'y', 'yaw'}:
            raise ValueError('%s needs x, y and yaw.' % name)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in pose.values()):
            raise ValueError('%s contains a non-finite or non-numeric coordinate.' % name)
    return data


def load_stations(path):
    if not path.exists():
        return empty_stations()
    with path.open() as stream:
        return validate_stations(yaml.safe_load(stream))


def save_stations(path, data):
    validate_stations(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.stations-', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w') as stream:
            yaml.safe_dump(data, stream, sort_keys=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def check_session(data, session_id):
    if not session_id or data.get('session_id') != session_id:
        raise ValueError('Station poses belong to another ROS session or are unrecorded. '
                         'Re-record them: record storage --new-session, then the other stations. '
                         'Live SLAM coordinates must not be reused after restarting ROS.')


def pose_errors(actual, goal):
    return (math.hypot(actual['x'] - goal['x'], actual['y'] - goal['y']),
            abs(math.atan2(math.sin(actual['yaw'] - goal['yaw']),
                           math.cos(actual['yaw'] - goal['yaw']))))


def open_results(path):
    """Check logging works before sending any motion goal; don't mix CSV schemas."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a+', newline='')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        header = next(csv.reader(stream), None)
        if header is not None and header != FIELDS:
            raise ValueError('Results CSV has a different header; select a new --log file.')
        stream.seek(0, os.SEEK_END)
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if header is None:
            writer.writeheader()
            stream.flush()
        return stream, writer
    except BaseException:
        stream.close()
        raise


def summarize(path):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError('Unrecognized navigation results CSV.')
        rows = list(reader)
    groups = [('ALL', rows)] + [(name, [r for r in rows if r['station'] == name])
                                for name in sorted({r['station'] for r in rows})]
    for name, runs in groups:
        successful = [r for r in runs if r['success'] == '1']
        rate = 100.0 * len(successful) / len(runs) if runs else 0.0
        sim = [float(r['sim_seconds']) for r in successful if r['sim_seconds'] != '']
        wall = [float(r['wall_seconds']) for r in successful]
        print('%s: %d/%d succeeded (%.1f%%); successful mean sim/wall time: %s / %s s'
              % (name, len(successful), len(runs), rate,
                 '%.2f' % (sum(sim) / len(sim)) if sim else 'n/a',
                 '%.2f' % (sum(wall) / len(wall)) if wall else 'n/a'))


class Navigator:
    def __init__(self):
        import rospy
        import tf2_ros
        self.ros = rospy
        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer)
        self.transform_error = tf2_ros.TransformException

    def pose(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        while not self.ros.is_shutdown():
            try:
                tf = self.buffer.lookup_transform('map', 'base_link', self.ros.Time(0))
                age = (self.ros.Time.now() - tf.header.stamp).to_sec()
                if -0.05 <= age <= 1.0 and self.ros.Time.now().to_sec() > 0:
                    p, q = tf.transform.translation, tf.transform.rotation
                    pose = {'x': p.x, 'y': p.y,
                            'yaw': math.atan2(2 * (q.w * q.z + q.x * q.y),
                                              1 - 2 * (q.y * q.y + q.z * q.z))}
                    if all(math.isfinite(v) for v in pose.values()):
                        return pose
            except self.transform_error:
                pass
            if time.monotonic() >= deadline:
                raise ValueError('No fresh map -> base_link pose. Start ROS and Unity Play; '
                                 'wait for the map and scan in RViz.')
            time.sleep(0.05)
        raise ValueError('ROS shut down while waiting for the robot pose.')

    def connect(self):
        import actionlib
        from move_base_msgs.msg import MoveBaseAction
        self.client = actionlib.SimpleActionClient('/move_base', MoveBaseAction)
        ready = threading.Event()

        def wait():
            if self.client.wait_for_server():
                ready.set()

        threading.Thread(target=wait, daemon=True).start()
        deadline = time.monotonic() + 10.0
        while not ready.wait(0.05):
            if self.ros.is_shutdown() or time.monotonic() >= deadline:
                raise ValueError('move_base action server unavailable. Start the navigation stack.')

    def cancel(self):
        self.client.cancel_goal()  # Only this tool's goal, not every goal on the server.
        deadline = time.monotonic() + 2.0
        while not self.ros.is_shutdown() and time.monotonic() < deadline:
            if self.client.get_state() in TERMINAL:
                return
            time.sleep(0.05)

    def go(self, name, target, session_id, timeout, writer, stream):
        from move_base_msgs.msg import MoveBaseGoal
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = 'map'
        goal.target_pose.pose.position.x = target['x']
        goal.target_pose.pose.position.y = target['y']
        goal.target_pose.pose.orientation.z = math.sin(target['yaw'] / 2)
        goal.target_pose.pose.orientation.w = math.cos(target['yaw'] / 2)
        start = self.pose()
        goal.target_pose.header.stamp = self.ros.Time.now()
        row = {'started_utc': datetime.now(timezone.utc).isoformat(),
               'session_id': session_id, 'station': name, 'success': 0}
        row.update(('start_' + key, value) for key, value in start.items())
        row.update(('goal_' + key, value) for key, value in target.items())
        wall_start, sim_start = time.monotonic(), self.ros.get_time()
        previous_sim = sim_start
        status, message = 'ERROR', ''
        self.client.send_goal(goal)
        try:
            while True:
                sim_now = self.ros.get_time()
                if sim_now < previous_sim:
                    status, message = 'CLOCK_RESET', 'Unity clock reset; restart ROS and re-record poses.'
                    break
                previous_sim = sim_now
                state = self.client.get_state()
                if state in TERMINAL:
                    status, message = TERMINAL[state], self.client.get_goal_status_text()
                    break
                if self.ros.is_shutdown():
                    status, message = 'INTERRUPTED', 'ROS shutdown.'
                    break
                if time.monotonic() - wall_start >= timeout:
                    status, message = 'TIMEOUT', 'Wall-time goal limit exceeded; cancellation requested.'
                    break
                time.sleep(0.05)
        except KeyboardInterrupt:
            status, message = 'INTERRUPTED', 'Ctrl+C; cancellation requested.'
        finally:
            # Measure to completion/timeout, excluding the wait for cancellation acknowledgement.
            wall_seconds = time.monotonic() - wall_start
            sim_seconds = self.ros.get_time() - sim_start
            if status not in TERMINAL.values():
                self.cancel()
            row.update(status=status, message=message, success=int(status == 'SUCCEEDED'),
                       wall_seconds=round(wall_seconds, 3),
                       sim_seconds=round(sim_seconds, 3) if sim_seconds >= 0 and status != 'CLOCK_RESET' else '')
            try:
                final = self.pose(timeout=0.3)
                row.update(('final_' + key, value) for key, value in final.items())
                error, yaw_error = pose_errors(final, target)
                row.update(position_error_m=round(error, 4), yaw_error_rad=round(yaw_error, 4))
            except ValueError:
                pass  # A missing TF stays blank, never a fabricated zero error.
            writer.writerow(row)
            stream.flush()
        print('%s: %s, %.2f wall s, %s sim s' % (name, status, wall_seconds, row['sim_seconds']))
        return bool(row['success'])


def positive_seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('Timeout must be a finite positive number of seconds.')
    return number


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--file', type=Path, default=DEFAULT_DIR / 'stations.yaml',
                        help='Station YAML path (default: ~/.ros/uc2/stations.yaml).')
    result.add_argument('--log', type=Path, default=DEFAULT_DIR / 'navigation_results.csv',
                        help='Results CSV path (default: ~/.ros/uc2/navigation_results.csv).')
    commands = result.add_subparsers(dest='command', required=True)
    record = commands.add_parser('record', help='Save the stopped robot\'s current map pose.')
    record.add_argument('station')
    record.add_argument('--new-session', action='store_true',
                        help='Clear ALL old station poses before recording in a new ROS session.')
    commands.add_parser('list', help='Show recorded and unrecorded stations (offline).')
    go = commands.add_parser('go', help='Visit stations in order; stop on the first failure.')
    go.add_argument('stations', nargs='+')
    go.add_argument('--timeout', type=positive_seconds, default=180.0,
                    help='Maximum wall seconds per goal, including Unity pauses (default: 180).')
    commands.add_parser('summary', help='Show success rates and successful mean times (offline).')
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    ros = None
    try:
        args.file, args.log = args.file.expanduser(), args.log.expanduser()
        if args.command == 'summary':
            summarize(args.log)
            return 0
        data = load_stations(args.file)
        if args.command == 'list':
            for name, pose in data['stations'].items():
                print('%s: %s' % (name, pose if pose is not None else 'NOT RECORDED'))
            print('File: %s\nROS session: %s' % (args.file, data.get('session_id')))
            return 0
        if args.command == 'record':
            station_name(args.station)
        else:
            for name in args.stations:  # Validate the entire route before moving.
                if data['stations'].get(name) is None:
                    raise ValueError('%s is unrecorded. Run: station_nav record %s' % (name, name))
        import rospy
        ros = rospy
        ros.init_node('station_nav', anonymous=True, disable_signals=True)
        session_id = ros.get_param('/run_id', '')
        if not session_id:
            raise ValueError('ROS master has no /run_id; start it through roscore/roslaunch.')
        navigator = Navigator()
        if args.command == 'record':
            if args.new_session:
                data = empty_stations()
            elif any(p is not None for p in data['stations'].values()):
                check_session(data, session_id)
            pose = navigator.pose()
            data['session_id'] = session_id
            data['stations'][args.station] = pose
            save_stations(args.file, data)
            print('Recorded %s: %s\nSaved to %s' % (args.station, pose, args.file))
            return 0
        check_session(data, session_id)
        stream, writer = open_results(args.log)
        with stream:
            navigator.connect()
            for name in args.stations:
                print('Navigating to %s...' % name, flush=True)
                if not navigator.go(name, data['stations'][name], session_id,
                                    args.timeout, writer, stream):
                    print('Route stopped. Results: %s' % args.log)
                    return 1
        print('Route completed. Results: %s' % args.log)
        return 0
    except (OSError, ValueError, yaml.YAMLError) as error:
        print('station_nav: %s' % error)
        return 1
    except KeyboardInterrupt:
        print('station_nav: interrupted.')
        return 130
    finally:
        if ros is not None:
            ros.signal_shutdown('station_nav finished')
