using RosMessageTypes.Std;
using Unity.Robotics.ROSTCPConnector;
using UnityEngine;
using UnityEngine.SceneManagement;

/// <summary>
/// Runtime HUD button to show the active ROS navigation controller (PPO or Navfn + DWA)
/// and toggle between them live via /nav_controller/select and /nav_controller/active.
/// </summary>
public class ControllerSwitchPanel : MonoBehaviour
{
    const string SelectTopic = "/nav_controller/select";
    const string ActiveTopic = "/nav_controller/active";

    static readonly float[] SpeedPresets = { 1f, 2f, 3f };

    ROSConnection m_Ros;
    string m_ActiveMode = "";
    int m_SpeedIndex;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
    static void InstallForWarehouse()
    {
        SceneManager.sceneLoaded -= OnSceneLoaded;
        SceneManager.sceneLoaded += OnSceneLoaded;
    }

    static void OnSceneLoaded(Scene scene, LoadSceneMode mode)
    {
        if ((scene.name == "SimpleWarehouseScene" || scene.name == "BasicScene") &&
            FindObjectOfType<ControllerSwitchPanel>() == null)
        {
            new GameObject("ControllerSwitchPanel").AddComponent<ControllerSwitchPanel>();
        }
    }

    void Start()
    {
        m_Ros = ROSConnection.GetOrCreateInstance();
        m_Ros.RegisterPublisher<StringMsg>(SelectTopic);
        m_Ros.Subscribe<StringMsg>(ActiveTopic, message =>
        {
            if (message != null && !string.IsNullOrEmpty(message.data))
                m_ActiveMode = message.data.Trim().ToLowerInvariant();
        });
    }

    public void ToggleController()
    {
        if (m_Ros == null)
            return;
        m_Ros.Send(SelectTopic, new StringMsg { data = "toggle" });
    }

    public void CycleSpeed()
    {
        m_SpeedIndex = (m_SpeedIndex + 1) % SpeedPresets.Length;
        Time.timeScale = SpeedPresets[m_SpeedIndex];
    }

    void OnDestroy()
    {
        Time.timeScale = 1f;
    }

    void OnApplicationQuit()
    {
        Time.timeScale = 1f;
    }

    void OnGUI()
    {
        var previousBg = GUI.backgroundColor;
        string label;
        bool clickable = false;

        if (m_ActiveMode == "ppo")
        {
            GUI.backgroundColor = new Color(0.10f, 0.58f, 0.52f, 1.0f);
            label = "Controller: PPO  [Switch -> DWA]";
            clickable = true;
        }
        else if (m_ActiveMode == "dwa")
        {
            GUI.backgroundColor = new Color(0.24f, 0.45f, 0.68f, 1.0f);
            label = "Controller: DWA  [Switch -> PPO]";
            clickable = true;
        }
        else if (m_ActiveMode == "dwa_only")
        {
            GUI.backgroundColor = new Color(0.35f, 0.35f, 0.35f, 1.0f);
            label = "Controller: DWA (no PPO loaded)";
        }
        else
        {
            GUI.backgroundColor = new Color(0.35f, 0.35f, 0.35f, 1.0f);
            label = "Controller: waiting for ROS...";
        }

        // Positioned neatly beside "Delivery requests" (x=12, w=170 -> x=190)
        var rect = new Rect(190, 50, 245, 30);
        if (clickable)
        {
            if (GUI.Button(rect, label))
                ToggleController();
        }
        else
        {
            GUI.Box(rect, label);
        }

        // Speed multiplier button beside the controller toggle (1x -> 2x -> 3x -> 1x)
        var speed = SpeedPresets[m_SpeedIndex];
        GUI.backgroundColor = speed > 1.01f
            ? new Color(0.76f, 0.45f, 0.14f, 1.0f)
            : new Color(0.32f, 0.32f, 0.32f, 1.0f);
        var speedRect = new Rect(442, 50, 108, 30);
        if (GUI.Button(speedRect, $"Speed: {speed:0}x"))
            CycleSpeed();

        GUI.backgroundColor = previousBg;
    }
}
