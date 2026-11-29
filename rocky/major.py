'''hw6p4sol.py

   This is a skeleton for HW6 Problem 4.  PLEASE EDIT (SEARCH FOR FIXME)!

   This uses the inverse kinematics from Problem 3, but adds a more
   complex trajectory.

   Node:        /trajectory
   Publish:     /joint_states           sensor_msgs/JointState
                /pose                   geometry_msgs.msg/PoseStamped
                /twist                  geometry_msgs.msg/TwistStamped

'''

import rclpy
import numpy as np
import tf2_ros
import math as math
from math               import pi, sin, cos, acos, atan2, sqrt, fmod, exp

from asyncio            import Future
from rclpy.node         import Node
from geometry_msgs.msg  import PoseStamped, TwistStamped
from geometry_msgs.msg  import TransformStamped
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Header

# Grab the Utilities
from utils.TransformHelpers     import *
from utils.TrajectoryUtils      import *

# Grab the general fkin from HW5 P6.
from rocky.KinematicChain     import KinematicChain





#
#   Trajectory Generator Node Class
#
#   This inherits all the standard ROS node stuff, but adds an
#   update() method to be called regularly by an internal timer and a
#   shutdown method to stop the timer.
#
#   Arguments are the node name and a future object (to force a shutdown).
#
class TrajectoryNode(Node):
    # Initialization.
    def __init__(self, name, future):
        # Initialize the node and store the future object (to end).
        super().__init__(name)
        self.future = future

        ##############################################################
        # INITIALIZE YOUR TRAJECTORY DATA!

        ##############################################################
        # INITIALIZE YOUR TRAJECTORY DATA!

        # Define the list of joint names MATCHING THE JOINT NAMES IN THE URDF!
        self.atlasnames = ['l_leg_hpz', 'l_leg_hpx', 'l_leg_hpy',
                            'l_leg_kny',
                            'l_leg_aky', 'l_leg_akx',

                            'r_leg_hpz','r_leg_hpx', 'r_leg_hpy', 
                            'r_leg_kny',
                            'r_leg_aky', 'r_leg_akx',
                            
                            'back_bkz', 'back_bky', 'back_bkx',
                            'neck_ry',

                            'l_arm_shz', 'l_arm_shx', 
                            'l_arm_ely', 'l_arm_elx',
                            'l_arm_wry', 'l_arm_wrx', 'l_arm_wry2',

                            'r_arm_shz', 'r_arm_shx', 
                            'r_arm_ely', 'r_arm_elx',
                            'r_arm_wry', 'r_arm_wrx', 'r_arm_wry2']
        
        # Set up the kinematic chain object.
        self.rfoot = KinematicChain(self, 'pelvis', 'r_foot', self.atlasnames[6:12])
        self.lfoot = KinematicChain(self, 'pelvis', 'l_foot', self.atlasnames[0:6])
        self.lhand = KinematicChain(self, 'pelvis', 'l_hand', self.atlasnames[12:15] + self.atlasnames[16:23])
        self.rhand = KinematicChain(self, 'pelvis', 'r_hand', self.atlasnames[12:15] + self.atlasnames[23:30])

        self.lam = 20

        # Define the matching initial joint/task positions.
        self.qfull = np.zeros(30)
        self.qdotfull = np.zeros(30)
        self.qlfoot = [np.zeros(6), 0, 6]
        self.qdotlfoot = [np.zeros(6), 0, 6]
        self.elfoot = np.zeros(6)


        ##############################################################
        # Setup the logistics of the node:
        # Add publishers to send the joint and task commands.  Also
        # add a TF broadcaster, so the desired pose appears in RVIZ.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubpose  = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
        self.tfbroad  = tf2_ros.TransformBroadcaster(self)

        # Wait for a connection to happen.  This isn't necessary, but
        # means we don't start until the rest of the system is ready.
        self.get_logger().info("Waiting for a /joint_states subscriber...")
        while(not self.count_subscribers('/joint_states')):
            pass

        # Set up the timer to update at 100Hz, with (t=0) occuring in
        # the first update cycle (dt) from now.
        self.dt    = 0.01                       # 100Hz.
        self.t     = -self.dt                   # Seconds since start
        self.now   = self.get_clock().now()     # ROS time since 1970
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running with dt of %f seconds (%fHz)" %
                               (self.dt, 1/self.dt))

    # Shutdown
    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.destroy()
        self.destroy_node()

    def ikin_handler(self, qclast, elast, pd, vd, Rd, wd, chain):

        #6 vectors
        xddot = np.concatenate((vd, wd))

        #Calculate reference velocity
        xrdot = xddot + self.lam * elast

        (_,_,Jv, Jw) = chain.fkin(qclast)
        Jac = np.vstack((Jv, Jw))
        #Calculate the jacobian at the last value of qc
        #Calculate the new value fo qcdot w/ Jacobian
        qcdot = np.linalg.pinv(Jac) @ xrdot

        #Numerically Integrate
        qc = qclast + (self.dt * qcdot)

        #Calculate the new position and thus error (in both translation and rotational)

        (pc, Rc, Jv, Wv) = chain.fkin(qc)
        self.Jac = np.vstack((Jv, Wv))
        ev = ep(pd,pc)
        er = eR(Rd,Rc)

        newe = np.concatenate((ev, er))
        
        self.e = newe
        self.qc = qc
        return qc, qcdot

    # Update - send a new joint command every time step.
    def update(self):
        # Increment time.  We do so explicitly to avoid system jitter.
        self.t   = self.t   + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)


        pd = np.array([0, 0, -0.5*(sin(self.t))**2 - 0.25])
        vd = np.array([0, 0, -0.5*(cos(self.t))**2])

        Rd = Reye()
        wd = vzero()


        #######IKIN HANDLING UNIT################
        

        (self.qlfoot[0], self.qdotlfoot[0]) = self.ikin_handler(self.qlfoot[0], self.elfoot, pd, vd, Rd, wd, self.lfoot)

        ###PRIMARY#############
        self.qfull[self.qlfoot[1]:self.qlfoot[2]] = self.qlfoot[0]
        self.qdotfull[self.qdotlfoot[1]:self.qdotlfoot[2]] = self.qdotlfoot[0]
        qc = self.qfull
        qcdot = self.qdotfull
        

        #################PRIMARY#########################

        #################SECONDARY#######################



        ##############################################################
        # Finish by publishing the data (joint and task commands).
        #  qc and qcdot = Joint Commands  as  /joint_states  to view/plot
        #  pd and Rd    = Task pos/orient as  /pose & TF     to view/plot
        #  vd and wd    = Task velocities as  /twist         to      plot
        header=Header(stamp=self.now.to_msg(), frame_id='world')
        self.pubjoint.publish(JointState(
            header=header,
            name=self.atlasnames,
            position=qc.tolist(),
            velocity=qcdot.tolist()))
#        self.pubpose.publish(PoseStamped(
#            header=header,
#            pose=Pose_from_Rp(Rd,pd)))
#        self.pubtwist.publish(TwistStamped(
#            header=header,
#            twist=Twist_from_vw(vd,wd)))
#        self.tfbroad.sendTransform(TransformStamped(
#            header=header,
#            child_frame_id='desired',
#            transform=Transform_from_Rp(Rd,pd)))


#
#  Main Code
#
def main(args=None):
    # Initialize ROS.
    rclpy.init(args=args)

    # Create a future object to signal when the trajectory ends.
    future = Future()

    # Initialize the trajectory generator node.
    trajectory = TrajectoryNode('trajectory', future)

    # Spin, meaning keep running (taking care of the timer callbacks
    # and message passing), until interrupted or the trajectory is
    # complete (as signaled by the future object).
    rclpy.spin_until_future_complete(trajectory, future)

    # Report the reason for shutting down.
    if future.done():
        trajectory.get_logger().info("Stopping: " + future.result())
    else:
        trajectory.get_logger().info("Stopping: Interrupted")

    # Shutdown the node and ROS.
    trajectory.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
