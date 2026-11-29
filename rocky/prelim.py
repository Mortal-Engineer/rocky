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
        self.joints2hand = ['back_bkz', 'back_bky', 'back_bkx', 'l_arm_shz', 'l_arm_shx', 'l_arm_ely', 'l_arm_elx', 'l_arm_wry', 'l_arm_wrx', 
                           'l_arm_wry2']
        self.joints2elbow = ['back_bkz', 'back_bky', 'back_bkx', 'l_arm_shz', 'l_arm_shx', 'l_arm_ely', 'l_arm_elx']
        
        # Set up the kinematic chain object.
        self.chainhand = KinematicChain(self, 'pelvis', 'l_hand', self.joints2hand)
        self.chainelbow = KinematicChain(self, 'pelvis', 'l_larm', self.joints2elbow)

        # Define the matching initial joint/task positions.
        self.q0 = np.radians(np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))

        (self.p0, self.R0, Jv, Wv) = self.chainhand.fkin(self.q0)


        self.qc = self.q0
        self.Jac = np.vstack((Jv, Wv))
        self.e = np.zeros(6)
        self.es = np.zeros(6)
        self.lam = 20
        self.pc = self.p0
        self.w = np.diag([0, 0, 0, 1, 1, 1, 1, 1, 1, 1])
        self.posup = np.array([0.597, 0.510, 0.744])
        self.posupforward = np.array([0.697, 0.510, 0.744])
        self.posupbackward = np.array([0.497, 0.510, 0.744])
        self.p0e = np.zeros(3)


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

        qcdot = np.zeros(10)

        if self.t < 3:
            # Approach movement:
            (s0, s0dot) = goto(self.t, 3.0, 0.0, 1.0)

            pd = self.p0 + (self.posup - self.p0) * s0
            vd =           (self.posup - self.p0) * s0dot

            Rd = Reye()
            wd = vzero()
            
            """
            pds = np.zeros(3)
            vds = np.zeros(3)
            Rds = Reye()
            wds = vzero()
            self.p0e, *_= self.chainelbow.fkin(self.qc[:7])
            """
        elif self.t < math.inf:
            #SECONDARY
            s1 =  math.pi/2 * sin(self.t)
            s1dot = math.pi/2 * cos(self.t)
            pd = self.pc
            vd = vzero()
            Rd = Rotx(s1)
            wd = nx() * s1dot



            """
            pds = self.pc
            vds = vzero()
            Rds = Rotz(s1)
            wds = nz() * s1dot
            """

        else:
            self.t = fmod(self.t, 6) + 3
            print(self.t)

            pd = self.pc
            vd = vzero()
            Rd = Reye()
            wd = vzero()

            """
            pds = self.p0e
            vds = np.array([0,0,0])
            Rds = Reye()
            wds = vzero()
            """

        #######IKIN HANDLING UNIT################
        

        ###PRIMARY#############
        qclast = self.qc
        elast = self.e
        eslast = self.es

        """
        qclastchop = qclast[:7]
        (pcs, Rcs, Jvs, Wvs) = self.chainelbow.fkin(qclastchop)
        Jacsec = np.vstack((Jvs, Wvs))
        Jacsec = np.hstack((Jacsec, np.zeros((6, 3))))
        xddot6s = np.concatenate((vds, wds))

        if self.t < 3:
            qdotcs = np.zeros(10)
        else:
            qdotcs = np.linalg.pinv(Jacsec @ self.w) @ (xddot6s + self.lam * eslast)
            esv = ep(pds, pcs)
            esr = eR(Rds, Rcs)
            newes = np.concatenate((esv, esr))
            self.es = newes
        """
        qdotcs = np.zeros(10)

        #6 vectors
        xddot6 = np.concatenate((vd, wd))
        #Calculate reference velocity

        xrdot6 = xddot6 + self.lam * elast

        #Calculate the jacobian at the last value of qc
        #Calculate the new value fo qcdot w/ Jacobian
        pinv = np.linalg.pinv(self.Jac @ self.w)
        qcdot = pinv @ (xrdot6 - self.Jac @ qdotcs) + qdotcs 

        #Numerically Integrate
        qc = qclast + (self.dt * qcdot)

        #Calculate the new position and thus error (in both translation and rotational)

        (pc, Rc, Jv, Wv) = self.chainhand.fkin(qc)
        self.pc = pc
        self.Jac = np.vstack((Jv, Wv))
        ev = ep(pd,pc)
        er = eR(Rd,Rc)

        newe = np.concatenate((ev, er))
        
        self.e = newe
        self.qc = qc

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
            name=self.joints2hand,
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
