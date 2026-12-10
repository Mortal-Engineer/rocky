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
from rocky.KinematicChain     import KinematicChain, read_HTML
from urdf_parser_py.urdf      import Robot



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
        self.rhandtaskv = list(range(18, 21))
        self.lhandtaskv = list(range(12, 15))
        self.rlegtaskv  = list(range(6, 9))
        self.llegtaskv  = list(range(0, 3))

 
        # Set up the kinematic chain object.
        self.rfoot = KinematicChain(self, 'pelvis', 'r_foot', np.array(self.atlasnames)[self.rfootindex])
        self.lfoot = KinematicChain(self, 'pelvis', 'l_foot', np.array(self.atlasnames)[self.lfootindex])
        self.lhand = KinematicChain(self, 'pelvis', 'l_hand', np.array(self.atlasnames)[self.lhandindex])
        self.rhand = KinematicChain(self, 'pelvis', 'r_hand', np.array(self.atlasnames)[self.rhandindex])

        joints = {j.name: j for j in Robot.from_xml_string(read_HTML(self)).joints}
        self.qmin = np.array([joints[name].limit.lower for name in self.atlasnames])
        self.qmax = np.array([joints[name].limit.upper for name in self.atlasnames])
        qdotmax = np.array([joints[name].limit.velocity for name in self.atlasnames])
        self.W = np.diag(np.concatenate((np.full(6, qdotmax.max()), qdotmax)) / qdotmax.max())
        #self.W[0:3, 0:3] *= 0.5
        #self.qsteady = (self.qmax + self.qmin)/2

        self.margin = np.minimum(0.20, 0.25 * (self.qmax - self.qmin))

        self.NLleg = 6
        self.NRleg = 6
        self.NTorso = 4
        self.NLarm = 7
        self.NRarm = 7

        self.qc = np.zeros(30)
        self.vblend = 0.05

        # start at non singular position
        """
        self.qc[[3, 9]] = 0.3
        self.qc[[2, 8, 4, 10]] = -0.15
        self.qc[[19, 26]] = [0.8, -0.8]
        self.qc[[16, 23]] = [-0.5, 0.5]
        """

        self.qc[[3, 9]]        = 1.0           # knees (kny)
        self.qc[[2, 8, 4, 10]] = -0.5          # hip pitch (hpy) and ankle pitch (aky)
        self.qc[[19, 26]] = [0.8, -0.8]
        self.qc[[16, 23]] = [-0.5, 0.5]


        self.qsteady = self.qc.copy()
        #elf.qsteady[[4]] = (self.qmax[4] + self.qmin[4])/2 
        #self.qsteady[[10]] = (self.qmax[10] + self.qmin[10])/2 
        #self.qsteady[[13]] = (self.qmax[13] + self.qmin[13])/2 

        self.e = np.zeros(24)

        self.rl,self.rldot,self.ll,self.lldot,self.rh,self.rhdot,self.lh,self.lhdot = np.zeros(8)
        self.lam = 20
        self.lam2 = 2
        self.gamma = 0.01

        # Define the matching initial joint/task positions.
        self.Jblank = np.zeros((3, self.NLleg + self.NRleg + self.NTorso + self.NLarm + self.NRarm))

        self.ppw = pzero()
        self.Rpw = Reye()

        self.P0, self.R0, _ = self.fkin()
        self.pc = self.P0.copy()
        self.pp0, self.Rp0 = self.ppw.copy(), self.Rpw.copy()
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

    def limit_fade(self, qdot):
        def ramp(d):
            x = np.clip(d / self.margin, 0.0, 1.0)
            return x * x * (3.0 - 2.0 * x)
        h_up = ramp(self.qmax - self.qc)    # weight if heading toward upper limit
        h_lo = ramp(self.qc - self.qmin)    # weight if heading toward lower limit
        s = 0.5 * (1.0 + np.tanh(qdot / self.vblend))   # ~1 heading up, ~0 heading down
        return s * h_up + (1.0 - s) * h_lo

    # Shutdown
    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.destroy()
        self.destroy_node()

    def ikin_handler(self, pd, Rd, xddot, limb):        
            (pos_cur, rot_cur, full_jac) = self.fkin()

            limbrot = [x + 3 for x in limb]
            limbblock = limb.copy()
            limbblock.extend(limbrot)

    
            J_pelvis = np.hstack((np.eye(6), np.zeros((6, 30))))
    
            ev_lf = ep(pd[0:3],  pos_cur[0:3])
            ew_lf = eR(Rd[0:3],  rot_cur[0:3])
            ev_rf = ep(pd[3:6],  pos_cur[3:6])
            ew_rf = eR(Rd[3:6],  rot_cur[3:6])
            ev_lh = ep(pd[6:9],  pos_cur[6:9])
            ew_lh = eR(Rd[6:9],  rot_cur[6:9])
            ev_rh = ep(pd[9:12], pos_cur[9:12])
            ew_rh = eR(Rd[9:12], rot_cur[9:12])
    
            self.e = np.concatenate((ev_lf, ew_lf, ev_rf, ew_rf, ev_lh, ew_lh, ev_rh, ew_rh))
    
            
            free = np.ones(36)
            faded = False   
            e_level = eR(self.Rp0, self.Rpw)

            Winv      = np.diag(1.0 / np.diag(self.W))
            qdot_post = np.concatenate((np.zeros(6), self.lam2 * (self.qsteady - self.qc)))
            
            while True:
                Jbar = (full_jac @ self.W) * free
                slicedJbar = np.delete(Jbar, limbblock, axis=0)
                Jpbar = np.vstack((slicedJbar, J_pelvis[3:6] @ self.W))
                Jsbar = Jbar[limbblock]
                e_capped = self.e.copy()
                for i in range(0, 24, 6):
                    e_capped[i:i+3]   = e_cap(self.e[i:i+3],   0.05)   # position (m)
                    e_capped[i+3:i+6] = e_cap(self.e[i+3:i+6], 0.05)   # orientation (rad)
                xrdot = xddot + self.lam * e_capped
                xrdotsliced = np.delete(xrdot, limbblock, axis = 0)
                xrpdot = np.concatenate((xrdotsliced, self.lam * e_level))
                xrsdot = xrdot[limbblock]
                Jp_inv = Jpbar.T @ np.linalg.inv(Jpbar @ Jpbar.T + self.gamma ** 2 * np.eye(21))
                qpdot_bar = Jp_inv @ xrpdot
    
                Np = (np.eye(36) - Jp_inv @ Jpbar)
                JsNp = Jsbar @ Np
                JsNp_inv = JsNp.T @ np.linalg.inv(JsNp @ JsNp.T + self.gamma ** 2 * np.eye(6))
                qsdot_bar = JsNp_inv @ (xrsdot - Jsbar @ qpdot_bar)
                Nps       = Np @ (np.eye(36) - JsNp_inv @ JsNp)    # null space of primary + secondary
                qtdot_bar = (Winv @ qdot_post) * free              # posture, in weighted coords
                qdot_bar  = qpdot_bar + Np @ qsdot_bar + Nps @ qtdot_bar
                qcdot_full = self.W @ (free *  qdot_bar)
    
                qcdot = qcdot_full[6:]
                if faded:                                          # CHANGED: replaces the
                    break                                          #   qnext / over / locking
                free[6:] = self.limit_fade(qcdot)                  #   block
                faded = True
            
            qcdot_pelvis = qcdot_full[0:6]
    
            self.ppw = self.ppw + self.dt * qcdot_pelvis[0:3]
            w = np.linalg.norm(qcdot_pelvis[3:6])
            if w > 0:
                self.Rpw = Rotn(qcdot_pelvis[3:6] / w, w * self.dt) @ self.Rpw
            self.qc = np.clip(self.qc + self.dt * qcdot, self.qmin, self.qmax)
    
            return self.qc, qcdot

    def skew(self, omega):
        skew = np.array([[0, -omega[2], omega[1]],
                         [omega[2], 0, -omega[0]],
                         [-omega[1], omega[0], 0]])
        return skew

    def fkin_chain(self, chain, index):
        ppw, Rpw = self.ppw, self.Rpw
        (pcp, Rcp, Jv, Jw) = chain.fkin(self.qc[index])
        pcw = ppw + Rpw @ pcp
        Rcw = Rpw @ Rcp

        r = Rpw @ pcp

        Jv_joints = self.Jblank.copy() ; Jv_joints[:, index] = Rpw @ Jv
        Jw_joints = self.Jblank.copy() ; Jw_joints[:, index] = Rpw @ Jw

        Jv_pelvis = np.hstack((np.eye(3),       -self.skew(r)))
        Jw_pelvis = np.hstack((np.zeros((3,3)),  np.eye(3)))

        Jv_full = np.hstack((Jv_pelvis,  Jv_joints))
        Jw_full = np.hstack((Jw_pelvis,  Jw_joints))
        J = np.vstack((Jv_full, Jw_full))

        return pcw, Rcw, J

    def fkin(self):
        (p_lf, R_lf, J_lf) = self.fkin_chain(self.lfoot, self.lfootindex)
        (p_rf, R_rf, J_rf) = self.fkin_chain(self.rfoot, self.rfootindex)
        (p_lh, R_lh, J_lh) = self.fkin_chain(self.lhand, self.lhandindex)
        (p_rh, R_rh, J_rh) = self.fkin_chain(self.rhand, self.rhandindex)

        p = np.concatenate((p_lf, p_rf, p_lh, p_rh))
        R = np.vstack((R_lf, R_rf, R_lh, R_rh))
        J = np.vstack((J_lf, J_rf, J_lh, J_rh))

        return p, R, J

    
    # Update - send a new joint command every time step.
    def update(self):
        # Increment time.  We do so explicitly to avoid system jitter.
        self.t   = self.t   + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)


        T = 1
        depth = 0.2
        t = fmod(self.t,(4*T+2))

        pd = self.P0.copy()
        up = np.array([0,0,depth])
        vd = np.zeros(12)

        rldot, lhdot, lldot, rhdot = np.zeros(4)
        n = self.t // (4*T + 2)
        if t < T:
            (self.rl, rldot) = goto5(t,       T, max(2*(n-1)+1,0), 2*n+1) # 0-1, 1-3, 3-5
            limb = self.rlegtaskv
        elif t < T + 0.5:
            limb = self.rlegtaskv
            pass
        elif t < 2*T + 0.5:
            (self.lh, lhdot) = goto5(t -  (T + 0.5), T, max(2*(n-1)+1,0),2*n+1) # 0-1, 1-3, 3-5
            limb = self.lhandtaskv
        elif t < 2*T + 1.0:
            limb = self.lhandtaskv
            pass
        elif t < 3*T + 1.0:
            (self.ll, lldot) = goto5(t -(2*T + 1.0), T, 2*n,2*(n+ 1)) # 0-2, 2-4
            limb = self.llegtaskv
        elif t < 3*T + 1.5:
            limb = self.llegtaskv
            pass
        elif t < 4*T + 1.5:
            (self.rh, rhdot) = goto5(t - (3*T + 1.5), T, 2*n,2*(n+ 1)) # 0-2, 2-4
            limb = self.rhandtaskv
        else:
            limb = self.rhandtaskv
            pass

        pd[3:6] += up*self.rl
        vd[3:6] = up*rldot        
        pd[0:3] += up*self.ll
        vd[0:3] = up*lldot
        pd[9:12] += up*self.rh
        vd[9:12] = up*rhdot
    
        pd[6:9] += up*self.lh
        vd[6:9] = up*lhdot
        
        
        
        # vd += [up*self.lldot, up*self.rldot,up*self.lhdot,up*self.rhdot]
        # pd[6:12] = self.P0[6:12] + np.tile(down * s, 2)
        # vd[6:12] = np.tile(down * sdot, 2)

        
        

        

        Rd = self.R0
        wd = np.zeros(12)


        xddot = np.concatenate([np.concatenate((vd[i:i+3], wd[i:i+3])) for i in range(0,12,3)])
        (qct, qcdott) = self.ikin_handler(pd, Rd, xddot, limb)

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
        self.tfbroad.sendTransform(TransformStamped(
            header=header,
            child_frame_id='pelvis',
            transform=Transform_from_Rp(self.Rpw, self.ppw)))

def e_cap(e, emax):
    n = np.linalg.norm(e)
    if n < 1e-9:
        return e
    return e * (emax * np.tanh(n / emax) / n)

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
