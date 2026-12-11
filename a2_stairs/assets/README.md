# A2 rigid body models

`a2.xml` and its `assets/` meshes come from [Unitree's MJLab project](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/main/src/assets/robots/unitree_a2/xmls), under the included Apache 2.0 license. The XML is loaded with torque actuators and the scene assembled at runtime.

`a2.urdf` is the [official Unitree ROS robot description](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/a2_description/urdf/a2.urdf). Its dynamics are consumed by Pinocchio. Its original license is included as `LICENSE.unitree_ros`. The URDF mesh paths point to the bundled mesh directory.
