import serial
import time

PORT = '/dev/ttyUSB0'
BAUD = 115200

s = serial.Serial(PORT, BAUD, timeout=1)

V = 0.50

LEFT_GAIN = 1.00
RIGHT_GAIN = 0.50


def stop():
    s.write(b'{"T":1,"L":0,"R":0}\n')
    time.sleep(0.3)

def send(L, R):
    cmdL = L * LEFT_GAIN
    cmdR = R * RIGHT_GAIN
    cmd = '{"T":1,"L":%.4f,"R":%.4f}\n' % (cmdL, cmdR)
    s.write(cmd.encode())

def run(L, R, t):
    end = time.time() + t
    while time.time() < end:
        send(L, R)
        time.sleep(0.05)
    stop()

try:
    input("Put robot on floor, press Enter to drive straight for 5 seconds...")
    run(V, V, 5.0)
    print("Done.")
except KeyboardInterrupt:
    stop()
finally:
    stop()
    s.close()
