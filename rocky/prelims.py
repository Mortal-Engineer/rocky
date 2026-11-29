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
from hw5code.KinematicChain     import KinematicChain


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
        self.jointnames = ['back_bkx', 'back_bky', 'back_bkz',
                   'l_arm_elx', 'l_arm_ely', 'l_arm_shx', 'l_arm_shz', 'l_arm_wrx', 'l_arm_wry', 'l_arm_wry2',
                   'l_leg_akx', 'l_leg_aky', 'l_leg_hpx', 'l_leg_hpy', 'l_leg_hpz', 'l_leg_kny',
                   'neck_ry',
                   'r_arm_elx', 'r_arm_ely', 'r_arm_shx', 'r_arm_shz', 'r_arm_wrx', 'r_arm_wry', 'r_arm_wry2',
                   'r_leg_akx', 'r_leg_aky', 'r_leg_hpx', 'r_leg_hpy', 'r_leg_hpz', 'r_leg_kny']

        # Set up the kinematic chain object.
        self.chain = KinematicChain(self, 'world', 'tip', self.jointnames)

        # Define the matching initial joint/task positions.
        self.q0 = np.radians(np.array([0, 90, -90, 0, 0, 0]))
        #self.p0 = np.array([0.0, 0.55, 1.0])
        #self.R0 = Reye()
        (self.p0, self.R0, Jv, Wv) = self.chain.fkin(self.q0)

        # Define the other points.
        self.pleft  = np.array([0.3, 0.5, 0.15])
        self.pright = np.array([-0.3, 0.5, 0.15])
        self.pinteright = np.array([-0.3, 0.5, 0.50])
        self.pinterleft = np.array([0.3, 0.5, 0.50])

        self.qc = self.q0
        self.Jac = np.vstack((Jv, Wv))
        self.e = np.zeros(6)
        self.lam = 20
        """
        self.pd = pzero()
        self.Rd = Reye()
        self.vd = vzero()
        self.wd = vzero()
        """
        self.firsttime = True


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


    # Update - send a new joint command every time step.
    def update(self):
        # Increment time.  We do so explicitly to avoid system jitter.
        self.t   = self.t   + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)

        ##############################################################
        # COMPUTE THE TRAJECTORY AT THIS TIME INSTANCE.

        if self.t < 3.0:
            # Approach movement:
            (s0, s0dot) = goto(self.t, 3.0, 0.0, 1.0)

            pd = self.p0 + (self.pright - self.p0) * s0
            vd =           (self.pright - self.p0) * s0dot

            Rd = Reye()
            wd = vzero()


        elif self.t < 4.5:
            (s1, s1dot) = goto(self.t - 3.0, 1.5, 0.0, 1.0)

            pd = self.pright + (self.pinteright - self.pright) * s1
            vd =               (self.pinteright - self.pright) * s1dot

            Rd = Roty(-math.pi/2 * s1)
            wd = ny() * (-math.pi/2 * s1dot)

        elif self.t < 6.5:
            (s1, s1dot) = goto(self.t - 4.5, 2.0, 1.0, 2.0)

            pd = self.pinteright + (self.pinterleft - self.pinteright) * (s1-1)
            vd =           (self.pinterleft - self.pinteright) * (s1dot)

            Rd = Roty(-math.pi/2) @ Rotz(math.pi/2 * (s1-1))
            wd = nz() * (math.pi/2 * s1dot)

        elif self.t < 8.0:
            (s1, s1dot) = goto(self.t - 6.5, 1.5, 2.0, 3.0)

            pd = self.pinterleft + (self.pleft - self.pinterleft) * (s1-2)
            vd =                   (self.pleft - self.pinterleft) * (s1dot)

            Rd = Roty(-math.pi/2) @ Rotz(math.pi/2)
            wd = vzero()

        elif self.t < 9.5:
            (s1, s1dot) = goto(self.t - 8.0, 1.5, 3.0, 4.0)

            pd = self.pleft + (self.pinterleft - self.pleft) * (s1-3)
            vd =              (self.pinterleft - self.pleft) * (s1dot)

            Rd = Roty(-math.pi/2) @ Rotz(math.pi/2) @ Rotz(-math.pi/2 * (s1-3))
            wd = nz() * (-math.pi/2 * s1dot)

        elif self.t < 11.5:
            (s1, s1dot) = goto(self.t - 9.5, 2.0, 4.0, 5.0)

            pd = self.pinterleft + (self.pinteright - self.pinterleft) * (s1-4)
            vd =                   (self.pinteright - self.pinterleft) * (s1dot)

            Rd = Roty(-math.pi/2) @ Roty(math.pi/2 * (s1-4))
            wd = ny() * (math.pi/2 * s1dot)

        elif self.t < 13:
            (s1, s1dot) = goto(self.t - 11.5, 1.5, 5.0, 6.0)


            pd = self.pinteright + (self.pright - self.pinteright) * (s1-5)
            vd =                   (self.pright - self.pinteright) * (s1dot)

            Rd = Reye()
            wd = vzero()

        else:
            self.t = fmod(self.t, 13) + 3

            pd = self.pright
            vd = vzero()

            Rd = Reye()
            wd = vzero()




        #######IKIN HANDLING UNIT################

        qclast = self.qc
        elast = self.e

        #6 vectors
        xddot6 = np.concatenate((vd, wd))
        #Calculate reference velocity

        xrdot6 = xddot6 + self.lam * elast

        #Calculate the jacobian at the last value of qc
        #Calculate the new value fo qcdot w/ Jacobian
        pinv = np.linalg.pinv(self.Jac)
        qcdot = pinv @ xrdot6

        #Numerically Integrate
        qc = qclast + (self.dt * qcdot)

        #Calculate the new position and thus error (in both translation and rotational)

        (pc, Rc, Jv, Wv) = self.chain.fkin(qc)
        self.Jac = np.vstack((Jv, Wv))
        ev = ep(pd,pc)
        er = eR(Rd,Rc)

        newe = np.concatenate((ev, er))
        
        self.e = newe
        self.qc = qc


        ##############################################################
        # Finish by publishing the data (joint and task commands).
        #  qc and qcdot = Joint Commands  as  /joint_states  to view/plot
        #  pd and Rd    = Task pos/orient as  /pose & TF     to view/plot
        #  vd and wd    = Task velocities as  /twist         to      plot
        header=Header(stamp=self.now.to_msg(), frame_id='world')
        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames,
            position=qc.tolist(),
            velocity=qcdot.tolist()))
        self.pubpose.publish(PoseStamped(
            header=header,
            pose=Pose_from_Rp(Rd,pd)))
        self.pubtwist.publish(TwistStamped(
            header=header,
            twist=Twist_from_vw(vd,wd)))
        self.tfbroad.sendTransform(TransformStamped(
            header=header,
            child_frame_id='desired',
            transform=Transform_from_Rp(Rd,pd)))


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
