#!/usr/bin/env python3
"""List every transform seen on /tf and /tf_static, with its rate.

Used in docs/tasks/M2_nav2_notes.md to show who publishes odom -> base_link:
one publisher at publish_rate gives that rate and no duplicate stamps; a second
publisher would raise the rate or repeat stamps.

Usage (sim running, ROS sourced):
    python3 scripts/sim/tf_rates.py [seconds]      # default 12 s

Output per (parent -> child): message count, duplicate header stamps, and for /tf
the rate = (unique stamps - 1) / stamp span, in sim time when use_sim_time is set
by the publishers (header stamps come from the publishers' clocks).
"""
import collections
import sys
import time

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from tf2_msgs.msg import TFMessage


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
    rclpy.init()
    node = rclpy.create_node('tf_rates_probe')
    counts = collections.Counter()
    stamps = collections.defaultdict(list)

    def callback(topic):
        def on_msg(msg):
            for t in msg.transforms:
                key = (topic, t.header.frame_id, t.child_frame_id)
                counts[key] += 1
                stamps[key].append(t.header.stamp.sec + t.header.stamp.nanosec * 1e-9)
        return on_msg

    node.create_subscription(TFMessage, '/tf', callback('/tf'), QoSProfile(depth=1000))
    static_qos = QoSProfile(depth=1000, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                            reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(TFMessage, '/tf_static', callback('/tf_static'), static_qos)

    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)

    print(f'{seconds:.0f} s capture')
    for key, n in sorted(counts.items()):
        topic, parent, child = key
        unique = sorted(set(stamps[key]))
        rate = ''
        if topic == '/tf' and len(unique) > 1:
            rate = f', {(len(unique) - 1) / (unique[-1] - unique[0]):.1f} Hz'
        print(f'{topic:10s} {parent} -> {child}: {n} msgs, '
              f'duplicate stamps={n - len(unique)}{rate}')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
