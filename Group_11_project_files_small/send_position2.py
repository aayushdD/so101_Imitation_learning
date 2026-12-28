from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
robot_config = SO101FollowerConfig(port="/dev/ttyACM0", id="my_awesome")
robot = SO101Follower(robot_config)
robot.connect()
position = {
'shoulder_pan.pos': 0.0,
'shoulder_lift.pos': -100.0,
'elbow_flex.pos': 98.0,
'wrist_flex.pos': 75.0,
'wrist_roll.pos': -55.0,
'gripper.pos': 0.0
}
# Send joint position to robot
robot.send_action(position)
# Reading joint posiitons
joint_pos = robot.get_observation()