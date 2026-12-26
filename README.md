# PPO Navigation for TurtleBot3: From Grid World to Gazebo

A learning project on reinforcement learning for ground robot navigation.

## Demo



https://github.com/user-attachments/assets/87ca77ec-8e06-4fe4-841f-ea9f3bb44838



## Stages
1. `1_grid_world`: Q-learning, DQN, sensor noise and safety shield
2. `2_ppo_2d`: PPO in a continuous 2D environment, smooth steering experiment
3. `3_gazebo`: PPO policy on TurtleBot3 Burger with ROS 2 Humble and Gazebo Classic

## Results
- Custom Burger environment: 99.2% success, 0.8% collision (500 test maps, one seed)
- Gazebo: reached both tested goals, but passed close to a pillar in the harder one
- Smoothness penalty: about 57% less steering change (3 seeds)

## Run the Gazebo demo
Start `turtlebot3_world` in one terminal, then:

    source /opt/ros/humble/setup.bash
    source venv/bin/activate
    cd 3_gazebo
    python ros_node.py 3.6 1.0

## Limitations
Simulation only. Not tested on a real robot. Gazebo testing is limited to two goals.
