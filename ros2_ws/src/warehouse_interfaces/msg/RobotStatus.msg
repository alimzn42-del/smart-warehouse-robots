# What one robot does now (published by the brain)
string name       # robot1, robot2, ...
string status     # idle, parking, waiting (for a free point or a retry), going, working (taking or leaving a box), charging
string place      # next place of its task: pickup, door or a shelf name. Empty without a task
int32 order_id    # box of its current task, 0 without a task
int32 box_index
bool carrying     # true when this box is on the robot
int32 tasks       # tasks given to the robot, the current one included. 0 = free
