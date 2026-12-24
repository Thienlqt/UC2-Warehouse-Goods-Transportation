#if UNITY_EDITOR
using System;
using System.Collections;
using System.Globalization;
using System.IO;
using NUnit.Framework;
using RosMessageTypes.Geometry;
using RosSharp.Control;
using UnityEditor;
using UnityEngine;
using UnityEngine.TestTools;
using Object = UnityEngine.Object;

namespace IntegrationTests
{
    // Replay recorded ROS guard outputs on a flat floor without starting any network clients.
    public class GuardReplayTests
    {
        [Serializable] class Command { public float v, w; }
        [Serializable] class Run { public string name; public Command[] commands; }
        [Serializable] class Trace { public Run[] runs; }

        [UnityTest]
        public IEnumerator MeasureGuardedMotion()
        {
            string dir = Path.GetFullPath(Path.Combine(Application.dataPath, "../../learning/runs/sim_check"));
            string[] arguments = Environment.GetCommandLineArgs();
            int motionDir = Array.IndexOf(arguments, "-uc2MotionDir");
            if (motionDir >= 0 && motionDir + 1 < arguments.Length)
                dir = arguments[motionDir + 1];
            string input = Path.Combine(dir, "unity_input.json");
            if (!File.Exists(input)) Assert.Ignore("Capture the ROS guard trace before running calibration.");
            var trace = JsonUtility.FromJson<Trace>(File.ReadAllText(input));
            Assert.AreEqual(7, trace.runs.Length);
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Prefabs/TurtleBot3ManualConfig.prefab");
            Assert.IsNotNull(prefab);
            int ticks = Mathf.RoundToInt(0.1f / Time.fixedDeltaTime);
            Assert.AreEqual(0.1f, ticks * Time.fixedDeltaTime, 0.00001f);
            var floor = GameObject.CreatePrimitive(PrimitiveType.Cube);
            floor.transform.position = new Vector3(0, -0.5f, 0);
            floor.transform.localScale = new Vector3(20, 1, 20);
            GameObject robot = null;
            float scale = Time.timeScale;
            try
            {
                Time.timeScale = 5;
                var tick = new WaitForFixedUpdate();
                using (var output = new StreamWriter(Path.Combine(dir, "unity_motion.csv")))
                {
                    output.WriteLine("maneuver,repeat,step,x,y,yaw");
                    foreach (var run in trace.runs)
                    for (int repeat = 0; repeat < 3; repeat++)
                    {
                        robot = Object.Instantiate(prefab, Vector3.up * 0.005f, Quaternion.identity);
                        foreach (var script in robot.GetComponentsInChildren<MonoBehaviour>())
                            script.enabled = false;
                        var driver = robot.GetComponentInChildren<AGVController>();
                        driver.SendMessage("InitializeWheels");
                        Assert.IsTrue(driver.WheelBodiesReady);
                        var body = robot.transform.Find("base_footprint");
                        for (int i = 0; i < ticks * 10; i++) yield return tick;
                        Vector3 start = body.position;
                        Quaternion inverse = Quaternion.Inverse(body.rotation);
                        int step = 0;
                        foreach (var cmd in run.commands)
                        {
                            var twist = new TwistMsg();
                            twist.linear.x = cmd.v;
                            twist.angular.z = cmd.w;
                            driver.SendMessage("ReceiveROSCmd", twist);
                            for (int i = 0; i < ticks; i++)
                            {
                                driver.SendMessage("FixedUpdate");
                                yield return tick;
                            }
                            Vector3 delta = inverse * (body.position - start);
                            Vector3 forward = inverse * body.forward;
                            float yaw = Mathf.Atan2(-forward.x, forward.z);
                            output.WriteLine(string.Format(CultureInfo.InvariantCulture,
                                "{0},{1},{2},{3:R},{4:R},{5:R}", run.name, repeat, ++step, delta.z, -delta.x, yaw));
                        }
                        Object.Destroy(robot);
                        yield return null;
                    }
                }
            }
            finally
            {
                Time.timeScale = scale;
                if (robot != null) Object.Destroy(robot);
                Object.Destroy(floor);
            }
        }
    }
}
#endif
