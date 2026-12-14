# Reference Index

Local reference notes for the CoppeliaSim + ZMQ backend. All files were fetched from official CoppeliaSim documentation on 2026-12-09.

| File | Covers |
|---|---|
| `00_zmq_remote_api_overview.md` | ZMQ remote API concepts and Python client basics |
| `01_zmq_client_python_readme.md` | official Python client install and usage |
| `02_zmq_protocol.md` | CBOR request/response protocol, v2 |
| `03_api_functions_index.md` | relevant regular API function index |
| `04_sim_create_vision_sensor.md` | create a perspective RGB/depth vision sensor |
| `05_sim_get_vision_sensor_img.md` | read RGB image bytes |
| `06_sim_get_vision_sensor_depth.md` | read depth in metres |
| `07_sim_get_vision_sensor_res.md` | read sensor resolution |
| `08_sim_handle_vision_sensor.md` | when sensor images become valid |
| `09_accessing_scene_objects.md` | absolute object paths from remote clients |
| `10_sim_get_object.md` | resolve object path to handle |
| `11_sim_set_object_matrix.md` | set sensor pose from matrix, 12-value layout |
| `12_sim_object_position.md` | get and set balloon positions |
| `13_sim_joints.md` | set joint mode and joint position |
| `14_sim_simulation_control.md` | stepping, start, step, stop, state |
| `15_sim_remove_objects.md` | remove temporary sensors |
| `16_command_line.md` | `-h` emulated headless mode, scene loading |
| `17_vision_sensors.md` | vision sensor behaviour |
| `18_api_constants.md` | joint modes, world handle, simulation states |
| `19_positions_orientations.md` | matrix and pose layouts used by the code |

Official start pages:

- https://manual.coppeliarobotics.com/en/zmqRemoteApiOverview.htm
- https://manual.coppeliarobotics.com/en/apiFunctions.htm
- https://github.com/CoppeliaRobotics/zmqRemoteApi
