import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import time


class MotorCommandTester(Node):
    def __init__(self):
        super().__init__('motor_command_tester')
        self.pub = self.create_publisher(Float32MultiArray, 'motor_commands', 10)

    def send(self, left, right):
        msg = Float32MultiArray()
        msg.data = [float(left), float(right)]
        self.pub.publish(msg)

    def hold(self, left, right, duration, rate_hz=20):
        self.get_logger().info(
            f'Sending motor command: L={left:.2f}, R={right:.2f}, duration={duration:.2f}s'
        )

        period = 1.0 / rate_hz
        start = time.time()

        while rclpy.ok() and time.time() - start < duration:
            self.send(left, right)
            time.sleep(period)

        self.stop()

    def stop(self):
        self.get_logger().info('Sending stop command')
        for _ in range(10):
            self.send(0.0, 0.0)
            time.sleep(0.05)

    def run_test(self):
        self.get_logger().info('Waiting for publisher connection...')
        time.sleep(1.0)

        self.get_logger().info('Test 1: forward')
        self.hold(0.35, 0.35, 2.0)
        time.sleep(1.0)

        # self.get_logger().info('Test 2: backward')
        # self.hold(-0.35, -0.35, 2.0)
        # time.sleep(1.0)

        # self.get_logger().info('Test 3: rotate direction A')
        # self.hold(0.35, -0.35, 2.0)
        # time.sleep(2.0)

        # self.get_logger().info('Test 4: rotate direction B')
        # self.hold(-0.35, 0.35, 2.0)
        # time.sleep(1.0)

        self.get_logger().info('Test complete')
        self.stop()


def main(args=None):
    rclpy.init(args=args)
    node = MotorCommandTester()

    try:
        node.run_test()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()