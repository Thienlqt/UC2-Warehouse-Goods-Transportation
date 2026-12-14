"""Exercise station_nav against a fixture action server on a private ROS master.

Run explicitly after building and sourcing the workspace:
  python3 test/check_station_navigation.py
No Unity, live navigation graph or warehouse coordinates are used.
"""

import csv
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import yaml


def main():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix='station-nav-check-') as temporary:
        work = Path(temporary)
        os.environ['ROS_MASTER_URI'] = 'http://127.0.0.1:%d' % port
        os.environ['ROS_HOME'] = str(work / 'ros')
        os.environ['ROS_LOG_DIR'] = str(work / 'logs')
        # Keep this entirely local even if the user's shell selects a remote ROS host.
        os.environ.pop('ROS_HOSTNAME', None)
        os.environ['ROS_IP'] = '127.0.0.1'
        with (work / 'master.log').open('w') as output:
            master = subprocess.Popen(['roscore', '-p', str(port)], stdout=output,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            ros = None
            stop = threading.Event()
            publisher = None
            try:
                import rosgraph
                deadline = time.monotonic() + 10
                while True:
                    try:
                        rosgraph.Master('/station_nav_check').getPid()
                        break
                    except Exception:
                        if time.monotonic() >= deadline or master.poll() is not None:
                            raise RuntimeError('Private ROS master failed: ' +
                                               (work / 'master.log').read_text())
                        time.sleep(0.05)

                import actionlib
                import rospy
                from geometry_msgs.msg import TransformStamped
                from move_base_msgs.msg import MoveBaseAction, MoveBaseResult
                from rosgraph_msgs.msg import Clock
                from tf2_ros import TransformBroadcaster

                ros = rospy
                ros.set_param('/use_sim_time', True)
                ros.init_node('station_nav_check', disable_signals=True)
                clock = ros.Publisher('/clock', Clock, queue_size=10)
                broadcaster = TransformBroadcaster()
                fixture = {'pose': (0.0, 0.0, 0.0), 'sim_time': 10.0,
                           'paused': False, 'goals': [], 'cancelled': 0}

                def publish():
                    while not stop.wait(0.03):
                        if not fixture['paused']:
                            fixture['sim_time'] += 0.03
                        stamp = ros.Time.from_sec(fixture['sim_time'])
                        clock.publish(Clock(clock=stamp))
                        tf = TransformStamped()
                        tf.header.stamp = stamp
                        tf.header.frame_id, tf.child_frame_id = 'map', 'base_link'
                        x, y, yaw = fixture['pose']
                        tf.transform.translation.x, tf.transform.translation.y = x, y
                        tf.transform.rotation.z = math.sin(yaw / 2)
                        tf.transform.rotation.w = math.cos(yaw / 2)
                        broadcaster.sendTransform(tf)

                publisher = threading.Thread(target=publish, daemon=True)
                publisher.start()

                def execute(goal):
                    p = goal.target_pose.pose.position
                    q = goal.target_pose.pose.orientation
                    yaw = math.atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z)
                    fixture['goals'].append((goal.target_pose.header.frame_id, p.x, p.y, yaw))
                    if p.x > 50:
                        while not stop.wait(0.02):
                            if server.is_preempt_requested():
                                fixture['cancelled'] += 1
                                server.set_preempted(MoveBaseResult(), 'Cancelled by client')
                                return
                    elif p.x < 0:
                        server.set_aborted(MoveBaseResult(), 'Fixture blocked route')
                    else:
                        fixture['pose'] = (p.x, p.y, yaw)
                        time.sleep(0.15)  # Allow fresh TF to reach the client before its result.
                        server.set_succeeded(MoveBaseResult(), 'Fixture reached goal')

                server = actionlib.SimpleActionServer('/move_base', MoveBaseAction,
                                                       execute_cb=execute, auto_start=False)
                server.start()
                station_file, log = work / 'stations.yaml', work / 'results.csv'
                node = Path(__file__).resolve().parents[1] / 'nodes' / 'station_nav'

                def command(*args, expected=0):
                    completed = subprocess.run([sys.executable, str(node), '--file', str(station_file),
                                                '--log', str(log)] + list(args),
                                               capture_output=True, text=True, timeout=20)
                    assert completed.returncode == expected, completed.stdout + completed.stderr
                    return completed.stdout

                def rows():
                    with log.open() as stream:
                        return list(csv.DictReader(stream))

                assert 'NOT RECORDED' in command('list')
                poses = {'storage': (0.0, 0.0, 0.0), 'station_a': (1.0, 2.0, math.pi / 2),
                         'station_b': (3.0, -1.0, -math.pi + 0.05), 'station_c': (-1.0, 0.0, 0.0)}
                for name, pose in poses.items():
                    fixture['pose'] = pose
                    command('record', name)
                with station_file.open() as stream:
                    data = yaml.safe_load(stream)
                for name, pose in poses.items():
                    saved = data['stations'][name]
                    assert all(abs(saved[k] - v) < 1e-6 for k, v in zip(('x', 'y', 'yaw'), pose))
                print('PASS: recording fresh map poses, including heading')

                command('go', 'storage', 'station_a', 'station_b', 'storage')
                assert [r['station'] for r in rows()] == ['storage', 'station_a', 'station_b', 'storage']
                assert all(r['success'] == '1' and float(r['position_error_m']) < 1e-6
                           and float(r['yaw_error_rad']) < 1e-6 for r in rows())
                for received, name in zip(fixture['goals'], ['storage', 'station_a', 'station_b', 'storage']):
                    assert received[0] == 'map'
                    assert all(abs(a - b) < 1e-6 for a, b in zip(received[1:], poses[name]))
                print('PASS: sequential action goals and CSV pose/time measurements')

                count = len(fixture['goals'])
                command('go', 'station_c', 'station_a', expected=1)
                assert len(fixture['goals']) == count + 1
                assert rows()[-1]['status'] == 'ABORTED' and rows()[-1]['success'] == '0'
                count = len(fixture['goals'])
                command('go', 'storage', 'unrecorded', expected=1)
                assert len(fixture['goals']) == count
                print('PASS: abort stops the route; invalid destinations reject the entire route')

                data['stations']['timeout'] = dict(x=99.0, y=0.0, yaw=0.0)
                station_file.write_text(yaml.safe_dump(data))
                fixture['paused'] = True
                command('go', 'timeout', 'station_a', '--timeout', '0.5', expected=1)
                fixture['paused'] = False
                assert rows()[-1]['status'] == 'TIMEOUT' and fixture['cancelled'] == 1
                assert rows()[-1]['sim_seconds'] == '0.0'
                assert len(fixture['goals']) == count + 1
                print('PASS: paused simulation still times out, cancels, and logs failure')

                summary = command('summary')
                assert '4/6 succeeded (66.7%)' in summary, summary
                data['session_id'] = 'old-session'
                station_file.write_text(yaml.safe_dump(data))
                count = len(fixture['goals'])
                command('go', 'storage', expected=1)
                command('record', 'station_a', expected=1)
                assert len(fixture['goals']) == count
                command('record', 'storage', '--new-session')
                with station_file.open() as stream:
                    fresh = yaml.safe_load(stream)
                assert fresh['stations']['station_a'] is None
                assert fresh['session_id'] == ros.get_param('/run_id')
                print('PASS: summary, session guard, and explicit re-recording reset')
            finally:
                stop.set()
                if publisher is not None:
                    publisher.join(timeout=2)
                if ros is not None:
                    ros.signal_shutdown('check complete')
                if master.poll() is None:
                    os.killpg(master.pid, signal.SIGINT)
                    try:
                        master.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(master.pid, signal.SIGKILL)
                        master.wait(timeout=5)
    print('All station navigation integration checks passed (fixture server, not Unity).')


if __name__ == '__main__':
    main()
