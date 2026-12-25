"""Live ROS 1 switcher between Navfn + DWA (move_base_dwa) and Scratch PPO (move_base_ppo).

Exposes the standard `move_base` action server, `/move_base_simple/goal`, and `/cmd_vel`,
forwarding goals and velocity commands exclusively to the currently selected controller.
Unity (or any ROS tool) toggles live by publishing "ppo", "dwa", or "toggle" on
`/nav_controller/select`; active state is published on `/nav_controller/active`.
"""

import threading
import time

import actionlib
from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal, MoveBaseResult
import rospy
from std_msgs.msg import String


class NavControllerSwitch:
    def __init__(self):
        self.status_only = bool(rospy.get_param("~status_only", False))
        self.status_pub = rospy.Publisher("/nav_controller/active", String, queue_size=1, latch=True)

        self.lock = threading.Lock()
        if self.status_only:
            self.active = "dwa_only"
            self._publish_status()
            self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
            self._heartbeat_thread.start()
            rospy.loginfo("Nav controller status publisher active: dwa_only (no scratch_policy)")
            return

        initial = str(rospy.get_param("~initial_mode", "ppo")).strip().lower()
        if initial not in ("ppo", "dwa"):
            initial = "ppo"

        self.active = initial
        self.switch_generation = 0

        dwa_action = rospy.get_param("~dwa_action", "move_base_dwa")
        ppo_action = rospy.get_param("~ppo_action", "move_base_ppo")
        dwa_cmd_topic = rospy.get_param("~dwa_cmd_vel", "/cmd_vel_dwa_guarded")
        ppo_cmd_topic = rospy.get_param("~ppo_cmd_vel", "/cmd_vel_ppo")

        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=10)
        self.goal_pub = rospy.Publisher("/move_base/current_goal", PoseStamped, queue_size=1, latch=True)
        rospy.on_shutdown(self.stop)

        self.backends = {
            "dwa": actionlib.SimpleActionClient(dwa_action, MoveBaseAction),
            "ppo": actionlib.SimpleActionClient(ppo_action, MoveBaseAction),
        }

        rospy.Subscriber(dwa_cmd_topic, Twist, self._on_dwa_cmd, queue_size=10)
        rospy.Subscriber(ppo_cmd_topic, Twist, self._on_ppo_cmd, queue_size=10)
        rospy.Subscriber("/nav_controller/select", String, self._on_select, queue_size=5)

        self.server = actionlib.SimpleActionServer(
            "move_base", MoveBaseAction, execute_cb=self._execute, auto_start=False
        )
        self.server.start()
        self.self_client = actionlib.SimpleActionClient("move_base", MoveBaseAction)
        rospy.Subscriber("/move_base_simple/goal", PoseStamped, self._on_simple_goal, queue_size=1)

        self._publish_status()
        self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._heartbeat_thread.start()
        rospy.loginfo(
            "Nav controller switch ready (active=%s, select=/nav_controller/select, status=/nav_controller/active)",
            self.active,
        )

    def _heartbeat_wall(self, _event):
        self.status_pub.publish(String(data=self.active))

    def _heartbeat_loop(self):
        # Wall-clock loop so Unity gets status even when /clock is paused or starting.
        while not rospy.is_shutdown():
            self._publish_status()
            time.sleep(1.0)

    def _publish_status(self):
        with self.lock:
            mode = self.active
        self.status_pub.publish(String(data=mode))

    def stop(self):
        if not self.status_only:
            self.cmd_pub.publish(Twist())

    def _on_dwa_cmd(self, msg):
        with self.lock:
            is_dwa = self.active == "dwa"
        if is_dwa:
            self.cmd_pub.publish(msg)

    def _on_ppo_cmd(self, msg):
        with self.lock:
            is_ppo = self.active == "ppo"
        if is_ppo:
            self.cmd_pub.publish(msg)

    def _on_simple_goal(self, msg):
        self.self_client.send_goal(MoveBaseGoal(target_pose=msg))

    def _on_select(self, msg):
        req = (msg.data or "").strip().lower()
        with self.lock:
            if req == "toggle":
                target = "dwa" if self.active == "ppo" else "ppo"
            elif req in ("ppo", "dwa"):
                target = req
            else:
                rospy.logwarn("Ignoring unknown /nav_controller/select value: %r", msg.data)
                return
            if target == self.active:
                self.status_pub.publish(String(data=self.active))
                return
            previous = self.active
            self.active = target
            self.switch_generation += 1
        self.stop()
        rospy.loginfo("Switched active navigation controller: %s -> %s", previous, target)
        self._publish_status()

    def _execute(self, goal):
        self.goal_pub.publish(goal.target_pose)
        result = MoveBaseResult()
        while not rospy.is_shutdown():
            with self.lock:
                mode = self.active
                gen = self.switch_generation
            client = self.backends[mode]
            if not client.wait_for_server(rospy.Duration(2.0)):
                rospy.logwarn("Backend %s action server unavailable; waiting...", mode)
                if self.server.is_preempt_requested():
                    self.stop()
                    self.server.set_preempted(result)
                    return
                with self.lock:
                    if self.switch_generation != gen:
                        continue
                self.stop()
                self.server.set_aborted(result, text=f"{mode} backend unavailable")
                return

            done_event = threading.Event()
            final_state = [GoalStatus.ABORTED]

            def on_done(state, _res):
                final_state[0] = state
                done_event.set()

            def on_feedback(fb):
                if self.server.is_active():
                    self.server.publish_feedback(fb)

            client.send_goal(goal, done_cb=on_done, feedback_cb=on_feedback)

            switched = False
            while not rospy.is_shutdown() and not done_event.is_set():
                if self.server.is_preempt_requested():
                    client.cancel_goal()
                    self.stop()
                    self.server.set_preempted(result)
                    return
                with self.lock:
                    if self.switch_generation != gen:
                        switched = True
                        break
                time.sleep(0.025)

            if switched:
                client.cancel_goal()
                self.stop()
                # Re-dispatch the same active goal immediately to the newly selected controller.
                continue

            self.stop()
            state = final_state[0]
            if state == GoalStatus.SUCCEEDED:
                self.server.set_succeeded(result)
            elif state == GoalStatus.PREEMPTED:
                self.server.set_preempted(result)
            else:
                self.server.set_aborted(result, text=f"{mode} ended with state {state}")
            return


def main():
    rospy.init_node("nav_controller_switch")
    NavControllerSwitch()
    rospy.spin()
