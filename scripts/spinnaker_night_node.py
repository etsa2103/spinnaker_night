#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger, TriggerResponse
from std_msgs.msg import UInt8
from cv_bridge import CvBridge
import PySpin, cv2, os, sys, gc, signal

sys.path.insert(0, os.path.dirname(__file__))
from hd import capture_hdr_and_fuse, pick_camera

class SpinnakerNode:
    def __init__(self):
        self.bridge = CvBridge()
        self.pub = rospy.Publisher("/camera/image_night", Image, queue_size=1)
        rospy.Subscriber('/jackal_teleop/trigger', UInt8, self.handle_hdr)

        # Get system instance
        self.system = PySpin.System.GetInstance()

        # Pick and initialize main camera
        self.cam = pick_camera(self.system)

    def handle_hdr(self, req):
        try:
            # Setup output paths
            out_dir = "/tmp/brackets"
            fused_out = "/tmp/hdr.png"
            os.makedirs(out_dir, exist_ok=True)
            
            # Update parameters from ROS params
            self.exp_param = rospy.get_param("~exp_param", 0.1)
            self.gain_param = rospy.get_param("~gain_param", 18) 
            self.gamma_param = rospy.get_param("~gamma_param", 0.8) 
            self.learning_rate_param = rospy.get_param("~learning_rate_param", 1.0) 
            self.brightness_param = rospy.get_param("~brightness_param", 50)
            rospy.loginfo(f"Initial settings: exp: {self.exp_param}, Gain: {self.gain_param}, Gamma: {self.gamma_param}, Brightness: {self.brightness_param}")
            
            # Capture and fuse HDR
            rospy.loginfo("Starting HDR capture...")
            capture_hdr_and_fuse(
                self.cam, stops=5,
                out_dir=out_dir, fused_out=fused_out,
                exp=self.exp_param,
                gain=self.gain_param,
                gamma=self.gamma_param,
                learning_rate=self.learning_rate_param,
                brightness=self.brightness_param
            )
            rospy.loginfo("Finished HDR capture.")
            
            # Publish fused image
            rospy.loginfo("Publishing image")
            img = cv2.imread(fused_out)
            msg = self.bridge.cv2_to_imgmsg(img, encoding="bgr8")
            self.pub.publish(msg)
            rospy.loginfo("image published")
            
        except Exception as e:
            rospy.logerr(f"HDR capture failed: {e}")

    def shutdown(self):
        rospy.loginfo("Shutting down camera...")

        try:
            nodemap = self.cam.GetNodeMap()
            # Explicitly stop acquisition on nodemap
            if nodemap.GetNode("AcquisitionStop").IsWritable():
                cmd = PySpin.CCommandPtr(nodemap.GetNode("AcquisitionStop"))
                cmd.Execute()
                rospy.loginfo("Acquisition stopped via nodemap")
        except Exception as e:
            rospy.logwarn(f"AcquisitionStop failed: {e}")

        try:
            self.cam.BeginAcquisition()
        except Exception:
            pass  # ignore if already streaming

        try:
            self.cam.EndAcquisition()
            rospy.loginfo("EndAcquisition called")
        except Exception as e:
            rospy.logwarn(f"EndAcquisition failed: {e}")

        try:
            self.cam.DeInit()
            rospy.loginfo("Camera deinitialized")
        except Exception as e:
            rospy.logwarn(f"DeInit failed: {e}")

        try:
            del self.cam  # destroy camera object before releasing system
        except Exception:
            pass

        try:
            self.system.ReleaseInstance()
            rospy.loginfo("System released")
        except Exception as e:
            rospy.logwarn(f"System release failed: {e}")

        try:
            gc.collect()
        except Exception:
            pass

    def spin(self):
        rospy.on_shutdown(self.shutdown)
        rospy.spin()
# ============================================ Main =================================================
if __name__ == "__main__":
    rospy.init_node("spinnaker_node")
    node = SpinnakerNode()

    # Safe signal handling
    def handle_exit(signum, frame):
        rospy.loginfo("Caught signal, shutting down...")
        try:
            node.shutdown()
        except Exception:
            pass
        sys.exit(0)

    signal.signal(signal.SIGTERM, handle_exit)
    signal.signal(signal.SIGINT, handle_exit)

    node.spin()
