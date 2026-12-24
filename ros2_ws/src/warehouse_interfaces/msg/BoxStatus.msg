# Where one box is now (published by the brain)
int32 order_id
int32 box_index
string state      # queue (at the pickup), carried, stored, at_door, given (the customer has it)
string place      # pickup, robot name, shelf name, door. Empty when given
int32 level       # floor of the shelf when stored: 0 = lower, 1 = upper. Otherwise -1
string robot      # robot that has the task of this box, empty when none
