'''rocky.py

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

        self.lfootindex = list(range(0, 6))
        self.rfootindex = list(range(6, 12))
        self.lhandindex = list(range(12, 15)) + list(range(16, 23))
        self.rhandindex = list(range(12, 15)) + list(range(23, 30))
        self.nindex = list(range(12, 16))
 
        # Set up the kinematic chain object.
        self.rfoot = KinematicChain(self, 'pelvis', 'r_foot', self.atlasnames[6:12])
        self.lfoot = KinematicChain(self, 'pelvis', 'l_foot', self.atlasnames[0:6])
        self.lhand = KinematicChain(self, 'pelvis', 'l_hand', self.atlasnames[12:15] + self.atlasnames[16:23])
        self.rhand = KinematicChain(self, 'pelvis', 'r_hand', self.atlasnames[12:15] + self.atlasnames[23:30])
        self.neck  = KinematicChain(self, 'pelvis', 'head',   self.atlasnames[12:16])

        self.NLleg = 6
        self.NRleg = 6
        self.NTorso = 4
        self.NLarm = 7
        self.NRarm = 7

        self.qc = np.zeros(30)
        self.qc[19] = pi/4
        self.qc[26] = -pi/4

        self.qsteady = np.array([
            0,0,0,pi/4,0,0,
            0,0,0,pi/4,0,0,
            0,0,0,0,
            0,0,0,0,0,0,0,
            0,0,0,0,0,0,0
        ])

        self.e = np.zeros(24)
        
        self.lam = 20
        self.lam2 = 10
        self.gamma = .05

        # Define the matching initial joint/task positions.
        self.Jblank = np.zeros((3, self.NLleg + self.NRleg + self.NTorso + self.NLarm + self.NRarm))

        self.handz = 0
        self.handzdot = 0


        _, self.P0, self.R0 = self.calc_chains()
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

    def ikin_handler(self, pd, Rd, xddot):        
        #Calculate reference velocity
        xrdot = xddot + self.lam * self.e

        (full_jac, pos_cur, rot_cur) = self.calc_chains()
        #Calculate the jacobian at the last value of qc
        #Calculate the new value fo qcdot w/ Jacobian

        # qcdot = self.W @ self.W @ full_jac.T @ np.linalg.pinv(full_jac @ self.W @ self.W @ full_jac.T) @ xrdot
        qdotsec = self.lam2 * (self.qsteady - self.qc)
        qcdot = np.linalg.pinv(full_jac) @ (xrdot - full_jac @ qdotsec) + qdotsec

        #Numerically Integrate
        self.qc = self.qc + (self.dt * qcdot)

        #Calculate the new position and thus error (in both translation and rotational)
        ev_rh = ep(pd[:3], pos_cur[:3])
        ew_rh = eR(Rd[:3], rot_cur[:3])
        ev_lf = ep(pd[3:6], pos_cur[3:6])
        ew_lf = eR(Rd[3:6], rot_cur[3:6])
        ev_rf = ep(pd[6:9], pos_cur[6:9])
        ew_rf = eR(Rd[6:9], rot_cur[6:9])
        ev_ne = ep(pd[9:12], pos_cur[9:12])
        ew_ne = eR(Rd[9:12], rot_cur[9:12])

        # print("ev_rh", ev_rh)
        # print(pos_cur - pd)

        self.e = np.concatenate((ev_rh, ew_rh, ev_lf, ew_lf, ev_rf, ew_rf, ev_ne, ew_ne))
        qc = self.qc
        return qc, qcdot

    def skew(self, omega):
        skew = np.array([[0, -omega[2], omega[1]],
                         [omega[2], 0, -omega[0]],
                         [-omega[1], omega[0], 0]])
        return skew

    def calc_chains(self):
        (p_lf, R_lf, Jv_lf, Jw_lf) = self.lfoot.fkin(self.qc[self.lfootindex])
        (p_rf, R_rf, Jv_rf, Jw_rf) = self.rfoot.fkin(self.qc[self.rfootindex])
        (p_lh, R_lh, Jv_lh, Jw_lh) = self.lhand.fkin(self.qc[self.lhandindex])
        (p_rh, R_rh, Jv_rh, Jw_rh) = self.rhand.fkin(self.qc[self.rhandindex])
        (p_ne, R_ne, Jv_ne, Jw_ne) =  self.neck.fkin(self.qc[self.nindex])


        Jv_full_lf = self.Jblank.copy() ; Jv_full_lf[:, self.lfootindex] = Jv_lf
        Jw_full_lf = self.Jblank.copy() ; Jw_full_lf[:, self.lfootindex] = Jw_lf
        Jv_full_rf = self.Jblank.copy() ; Jv_full_rf[:, self.rfootindex] = Jv_rf
        Jw_full_rf = self.Jblank.copy() ; Jw_full_rf[:, self.rfootindex] = Jw_rf
        Jv_full_lh = self.Jblank.copy() ; Jv_full_lh[:, self.lhandindex] = Jv_lh
        Jw_full_lh = self.Jblank.copy() ; Jw_full_lh[:, self.lhandindex] = Jw_lh
        Jv_full_rh = self.Jblank.copy() ; Jv_full_rh[:, self.rhandindex] = Jv_rh
        Jw_full_rh = self.Jblank.copy() ; Jw_full_rh[:, self.rhandindex] = Jw_rh
        Jv_full_ne = self.Jblank.copy() ;  Jv_full_ne[:, self.nindex   ]  = Jv_ne
        Jw_full_ne = self.Jblank.copy() ;  Jw_full_ne[:, self.nindex   ]  = Jw_ne

        pt_rf = R_lf.T @ (p_rf - p_lf) 
        pt_lh = R_lf.T @ (p_lh - p_lf)
        pt_rh = R_lf.T @ (p_rh - p_lf)
        pt_ne = R_lf.T @ (p_ne - p_lf)

        Rt_rf = R_lf.T @ R_rf
        Rt_lh = R_lf.T @ R_lh
        Rt_rh = R_lf.T @ R_rh
        Rt_ne = R_lf.T @ R_ne

        Jvt_full_rf = R_lf.T @ (Jv_full_rf - Jv_full_lf + self.skew(p_rf - p_lf) @ Jw_full_lf)
        Jvt_full_lh = R_lf.T @ (Jv_full_lh - Jv_full_lf + self.skew(p_lh - p_lf) @ Jw_full_lf)
        Jvt_full_rh = R_lf.T @ (Jv_full_rh - Jv_full_lf + self.skew(p_rh - p_lf) @ Jw_full_lf)
        Jvt_full_ne = R_lf.T @ (Jv_full_ne - Jv_full_lf + self.skew(p_ne - p_lf) @ Jw_full_lf)

        Jwt_full_rf = R_lf.T @ (Jw_full_rf - Jw_full_lf)
        Jwt_full_lh = R_lf.T @ (Jw_full_lh - Jw_full_lf)
        Jwt_full_rh = R_lf.T @ (Jw_full_rh - Jw_full_lf)
        Jwt_full_ne = R_lf.T @ (Jw_full_ne - Jw_full_lf)

        fulljac = np.vstack((Jvt_full_rf, Jwt_full_rf, Jvt_full_lh, Jwt_full_lh, Jvt_full_rh, Jwt_full_rh, Jvt_full_ne, Jwt_full_ne))
        pos_cur = np.concatenate((pt_rf, pt_lh, pt_rh, pt_ne))
        rot_cur = np.vstack((Rt_rf, Rt_lh, Rt_rh, Rt_ne))

        return fulljac, pos_cur, rot_cur
    
    # Update - send a new joint command every time step.
    def update(self):
        # Increment time.  We do so explicitly to avoid system jitter.
        self.t   = self.t   + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)

        pd = self.P0.copy()
        T = 5
        x = 11

        if self.t < T:
            hand,handdot = goto(self.t, T, self.P0[x], self.P0[x] - 0.11)
            self.handz = hand
            self.handzdot = handdot
        else:
            hand,handdot = self.handz, self.handzdot

        vd = np.zeros(12)
        pd[x] = hand
        vd[x] = handdot

        Rd = self.R0
        wd = np.zeros(12)

        print('pd', pd)


        xddot = np.array([])
        i = 0
        while i < 12:
            xddot = np.append(xddot, vd[i:i+3])
            xddot = np.append(xddot, wd[i:i+3])
            i += 3
        

        (qct, qcdott) = self.ikin_handler(pd, Rd, xddot)

        qc= qct[0:30]
        qcdot = qcdott[0:30]
        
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
