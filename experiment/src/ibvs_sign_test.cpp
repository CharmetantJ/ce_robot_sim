/*
 * ibvs_sign_test.cpp
 * ==================
 * Standalone sign-verification tool for the IBVS interaction chain.
 *
 * Publishes no control output. Only reacts to /compound_eye/test/command.
 * Uses goodFeaturesToTrack + matchTemplate -- no LK, no ORB, no NCC --
 * so its result is completely independent of the feature detector.
 */
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/image_encodings.h>
#include <geometry_msgs/Twist.h>
#include <geometry_msgs/Pose.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>

#include <moveit/move_group_interface/move_group_interface.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>

#include <Eigen/Dense>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <map>
#include <mutex>
#include <string>
#include <vector>

// --------------------------------------------------------------------------
// Constants -- identical to compound_eye_controller.cpp
// --------------------------------------------------------------------------
static const std::string GROUP_NAME        = "manipulator";
static const std::string END_EFFECTOR_LINK = "tool0";
static const std::string WORLD_FRAME       = "world";
static const std::string CE_FRAME          = "compound_eye_base_link";

static const int    NUM_LENSES   = 19;
static const int    HEX_SIDE     = 2;
static const int    CELL_SIZE    = 96;
static const int    HEX_PITCH    = 129;

static const double CAM_FU    = 151.23;
static const double CAM_FV    = 151.23;
static const double CAM_CU    = 48.0;
static const double CAM_CV    = 48.0;
static const double Z_CONSTANT = 1.0;

// Must match the controller for the prediction math to be comparable.
static const bool MIRROR_LENS_IMAGE = true;

static const double MAX_LINEAR_VEL  = 0.03;
static const double MAX_ANGULAR_VEL = 0.3;
static const double DT_TEST         = 1.0;   // seconds of velocity per test
static const double RENDER_SETTLE_SEC = 3;

// --------------------------------------------------------------------------
// Hex grid (identical to the controller)
// --------------------------------------------------------------------------
struct HexCoord { int q, r; };

std::vector<HexCoord> buildHexGrid(int side)
{
    std::vector<HexCoord> coords;
    for (int q = -side; q <= side; ++q)
        for (int r = -side; r <= side; ++r)
        {
            int s = -q - r;
            if (std::abs(q) <= side && std::abs(r) <= side && std::abs(s) <= side)
                coords.push_back({q, r});
        }
    return coords;
}

cv::Point2i hexToPixel(int q, int r, int pitch, int cols, int rows)
{
    double cx = pitch * (q + r * 0.5);
    double cy = pitch * (r * std::sqrt(3.0) / 2.0);
    return cv::Point2i(
        static_cast<int>(std::round(cx + cols / 2.0)),
        static_cast<int>(std::round(cy + rows / 2.0)));
}

static const std::vector<HexCoord> g_hexCoords = buildHexGrid(HEX_SIDE);

// --------------------------------------------------------------------------
// Shared state
// --------------------------------------------------------------------------
std::mutex        g_compositeMutex;
cv::Mat           g_latestComposite;
std::atomic<bool> g_busy{false};

moveit::planning_interface::MoveGroupInterface* g_moveGroup = nullptr;
tf2_ros::Buffer*                                g_tfBuffer  = nullptr;

// --------------------------------------------------------------------------
// Image callback
// --------------------------------------------------------------------------
void compositeCallback(const sensor_msgs::ImageConstPtr& msg)
{
    cv_bridge::CvImageConstPtr cvPtr;
    try {
        cvPtr = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::BGR8);
    } catch (cv_bridge::Exception& e) {
        ROS_ERROR("cv_bridge: %s", e.what());
        return;
    }
    std::lock_guard<std::mutex> lock(g_compositeMutex);
    g_latestComposite = cvPtr->image.clone();
}

cv::Mat cropLens(const cv::Mat& composite, int lensIdx)
{
    if (lensIdx < 0 || lensIdx >= static_cast<int>(g_hexCoords.size()))
        return cv::Mat();
    cv::Point2i centre = hexToPixel(g_hexCoords[lensIdx].q, g_hexCoords[lensIdx].r,
                                    HEX_PITCH, composite.cols, composite.rows);
    int x0 = centre.x - CELL_SIZE / 2;
    int y0 = centre.y - CELL_SIZE / 2;
    if (x0 < 0 || y0 < 0 ||
        x0 + CELL_SIZE > composite.cols || y0 + CELL_SIZE > composite.rows)
        return cv::Mat();
    return composite(cv::Rect(x0, y0, CELL_SIZE, CELL_SIZE)).clone();
}

// --------------------------------------------------------------------------
// Interaction matrix (identical to the controller)
// --------------------------------------------------------------------------
Eigen::Matrix<double,2,6> interactionMatrix(double x, double y, double Z)
{
    Eigen::Matrix<double,2,6> L;
    double invZ = 1.0 / Z;
    L(0,0) = -invZ; L(0,1) = 0.0;   L(0,2) = x * invZ;
    L(0,3) = x * y; L(0,4) = -(1.0 + x * x); L(0,5) = y;
    L(1,0) = 0.0;   L(1,1) = -invZ; L(1,2) = y * invZ;
    L(1,3) = 1.0 + y * y; L(1,4) = -x * y; L(1,5) = -x;
    return L;
}

// --------------------------------------------------------------------------
// Reference features (from `goodFeaturesToTrack` on the received sub-image)
// --------------------------------------------------------------------------
struct RefFeature {
    int         lensIdx;
    cv::Point2f ref_xy;     // position in the received sub-image
    cv::Mat     ref_patch;  // 15x15 grayscale template
};

std::vector<RefFeature> grabReferenceFeatures(const cv::Mat& composite,
                                              const std::vector<int>& lensList)
{
    std::vector<RefFeature> out;
    const int HALF = 7;

    for (int lensIdx : lensList)
    {
        cv::Mat sub = cropLens(composite, lensIdx);
        if (sub.empty()) continue;

        cv::Mat gray;
        cv::cvtColor(sub, gray, cv::COLOR_BGR2GRAY);

        std::vector<cv::Point2f> corners;
        cv::goodFeaturesToTrack(gray, corners,
                                /*maxCorners*/ 15,
                                /*qualityLevel*/ 0.05,
                                /*minDistance*/ 12.0,
                                cv::Mat(), 3, false, 0.04);

        if (corners.empty()) continue;

        cv::cornerSubPix(gray, corners,
                         cv::Size(3, 3), cv::Size(-1, -1),
                         cv::TermCriteria(cv::TermCriteria::EPS |
                                          cv::TermCriteria::COUNT, 20, 0.05));

        for (const auto& p : corners)
        {
            int xi = static_cast<int>(std::round(p.x));
            int yi = static_cast<int>(std::round(p.y));
            if (xi - HALF < 0 || yi - HALF < 0 ||
                xi + HALF + 1 > gray.cols || yi + HALF + 1 > gray.rows)
                continue;

            RefFeature rf;
            rf.lensIdx   = lensIdx;
            rf.ref_xy    = p;
            rf.ref_patch = gray(cv::Rect(xi - HALF, yi - HALF,
                                         2 * HALF + 1, 2 * HALF + 1)).clone();
            out.push_back(std::move(rf));
        }
    }
    return out;
}

struct Displacement {
    int         lensIdx;
    cv::Point2f ref_xy;
    cv::Point2f cur_xy;
    float       response;
};

std::vector<Displacement> matchFeatures(const cv::Mat& newComposite,
                                        const std::vector<RefFeature>& refs,
                                        int searchHalf = 25)
{
    std::vector<Displacement> out;
    out.reserve(refs.size());

    std::map<int, std::vector<size_t>> byLens;
    for (size_t i = 0; i < refs.size(); ++i)
        byLens[refs[i].lensIdx].push_back(i);

    for (auto& kv : byLens)
    {
        int lensIdx = kv.first;
        cv::Mat sub = cropLens(newComposite, lensIdx);
        if (sub.empty()) continue;

        cv::Mat gray;
        cv::cvtColor(sub, gray, cv::COLOR_BGR2GRAY);

        for (size_t i : kv.second)
        {
            const RefFeature& rf = refs[i];

            int x0 = static_cast<int>(std::round(rf.ref_xy.x)) - searchHalf;
            int y0 = static_cast<int>(std::round(rf.ref_xy.y)) - searchHalf;

            int cx0 = std::max(0, x0);
            int cy0 = std::max(0, y0);
            int cx1 = std::min(gray.cols, x0 + 2 * searchHalf + 1);
            int cy1 = std::min(gray.rows, y0 + 2 * searchHalf + 1);
            if (cx1 - cx0 < rf.ref_patch.cols ||
                cy1 - cy0 < rf.ref_patch.rows) continue;

            cv::Mat search = gray(cv::Rect(cx0, cy0, cx1 - cx0, cy1 - cy0));
            cv::Mat result;
            cv::matchTemplate(search, rf.ref_patch, result, cv::TM_CCOEFF_NORMED);

            double minV, maxV;
            cv::Point minL, maxL;
            cv::minMaxLoc(result, &minV, &maxV, &minL, &maxL);

            if (maxV < 0.5) continue;   // reject weak matches

            cv::Point2f cur_xy(
                static_cast<float>(cx0 + maxL.x + rf.ref_patch.cols / 2),
                static_cast<float>(cy0 + maxL.y + rf.ref_patch.rows / 2));

            Displacement d;
            d.lensIdx  = lensIdx;
            d.ref_xy   = rf.ref_xy;
            d.cur_xy   = cur_xy;
            d.response = static_cast<float>(maxV);
            out.push_back(d);
        }
    }
    return out;
}

// --------------------------------------------------------------------------
// MoveIt command -- mirrors the controller's applyVelocityCommand
// --------------------------------------------------------------------------
bool applyVelocityCommand(const Eigen::VectorXd& v_CE, double dt)
{
    if (v_CE.size() != 6 || !g_moveGroup || !g_tfBuffer) return false;

    double vx = std::max(-MAX_LINEAR_VEL,  std::min(MAX_LINEAR_VEL,  v_CE(0)));
    double vy = std::max(-MAX_LINEAR_VEL,  std::min(MAX_LINEAR_VEL,  v_CE(1)));
    double vz = std::max(-MAX_LINEAR_VEL,  std::min(MAX_LINEAR_VEL,  v_CE(2)));
    double wx = std::max(-MAX_ANGULAR_VEL, std::min(MAX_ANGULAR_VEL, v_CE(3)));
    double wy = std::max(-MAX_ANGULAR_VEL, std::min(MAX_ANGULAR_VEL, v_CE(4)));
    double wz = std::max(-MAX_ANGULAR_VEL, std::min(MAX_ANGULAR_VEL, v_CE(5)));

    tf2::Vector3 v_ce(vx, vy, vz);
    tf2::Vector3 w_ce(wx, wy, wz);

    geometry_msgs::TransformStamped T_world_CE;
    try {
        T_world_CE = g_tfBuffer->lookupTransform(
            WORLD_FRAME, CE_FRAME, ros::Time(0), ros::Duration(0.5));
    } catch (const tf2::TransformException& ex) {
        ROS_ERROR("tf: %s", ex.what());
        return false;
    }

    tf2::Quaternion q_world_CE;
    tf2::fromMsg(T_world_CE.transform.rotation, q_world_CE);
    q_world_CE.normalize();
    tf2::Matrix3x3 R_world_CE(q_world_CE);

    tf2::Vector3 v_world_at_CE = R_world_CE * v_ce;
    tf2::Vector3 w_world        = R_world_CE * w_ce;

    geometry_msgs::PoseStamped currentPoseStamped =
        g_moveGroup->getCurrentPose(END_EFFECTOR_LINK);
    geometry_msgs::Pose target = currentPoseStamped.pose;

    tf2::Vector3 p_CE_world(T_world_CE.transform.translation.x,
                            T_world_CE.transform.translation.y,
                            T_world_CE.transform.translation.z);
    tf2::Vector3 p_EE_world(target.position.x, target.position.y, target.position.z);

    tf2::Vector3 r_CE_to_EE_world = p_EE_world - p_CE_world;
    tf2::Vector3 v_world_at_EE = v_world_at_CE + w_world.cross(r_CE_to_EE_world);

    target.position.x += v_world_at_EE.x() * dt;
    target.position.y += v_world_at_EE.y() * dt;
    target.position.z += v_world_at_EE.z() * dt;

    tf2::Vector3 deltaTheta = w_world * dt;
    tf2::Quaternion dq(deltaTheta.x() / 2.0, deltaTheta.y() / 2.0,
                       deltaTheta.z() / 2.0, 1.0);
    dq.normalize();

    tf2::Quaternion q_curr;
    tf2::fromMsg(target.orientation, q_curr);
    q_curr.normalize();
    tf2::Quaternion q_new = dq * q_curr;
    q_new.normalize();
    target.orientation = tf2::toMsg(q_new);

    g_moveGroup->setStartStateToCurrentState();
    g_moveGroup->setPoseTarget(target);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    bool planOk = (g_moveGroup->plan(plan) ==
                   moveit::planning_interface::MoveItErrorCode::SUCCESS);
    if (!planOk) {
        ROS_WARN("Test: MoveIt plan failed.");
        g_moveGroup->clearPoseTargets();
        return false;
    }

    bool execOk = (g_moveGroup->execute(plan) ==
                   moveit::planning_interface::MoveItErrorCode::SUCCESS);
    g_moveGroup->clearPoseTargets();
    return execOk;
}

// --------------------------------------------------------------------------
// The test
// --------------------------------------------------------------------------
void runTest(const Eigen::VectorXd& v_CE, double dt)
{
    if (g_busy.load()) { ROS_WARN("Test: busy, ignoring request."); return; }
    g_busy.store(true);

    // ---- Grab reference frame ----
    cv::Mat before;
    {
        std::lock_guard<std::mutex> lock(g_compositeMutex);
        if (g_latestComposite.empty()) {
            ROS_WARN("Test: no composite image yet.");
            g_busy.store(false);
            return;
        }
        before = g_latestComposite.clone();
    }

    // ---- Centre lens only (R ? I -> math is unambiguous) ----
    int centerIdx = -1;
    for (size_t i = 0; i < g_hexCoords.size(); ++i)
        if (g_hexCoords[i].q == 0 && g_hexCoords[i].r == 0)
            { centerIdx = static_cast<int>(i); break; }
    if (centerIdx < 0) {
        ROS_ERROR("Test: no centre lens found.");
        g_busy.store(false);
        return;
    }

    std::vector<int> lensList = { centerIdx };
    std::vector<RefFeature> refs = grabReferenceFeatures(before, lensList);
    ROS_INFO("Test: %zu reference features on centre lens %d.", refs.size(), centerIdx);

    if (refs.size() < 3) {
        ROS_WARN("Test: too few reference features (need >= 3).");
        g_busy.store(false);
        return;
    }

    // ---- Command the motion ----
    ROS_INFO("Test: commanding v_CE = [%+.4f %+.4f %+.4f | %+.4f %+.4f %+.4f] for %.2f s",
             v_CE(0), v_CE(1), v_CE(2), v_CE(3), v_CE(4), v_CE(5), dt);

    if (!applyVelocityCommand(v_CE, dt)) {
        ROS_WARN("Test: velocity command failed.");
        g_busy.store(false);
        return;
    }

    ROS_INFO("Test: waiting %.1f s for the renderer to settle...",
             RENDER_SETTLE_SEC);
    ros::Duration(RENDER_SETTLE_SEC).sleep();
    ROS_INFO("Test: settling complete; grabbing post-motion frame.");
    
        
    // ---- Grab after-frame ----
    cv::Mat after;
    {
        std::lock_guard<std::mutex> lock(g_compositeMutex);
        after = g_latestComposite.clone();
    }
    
    // ---- Diagnostic: how much did the composite actually change? ----
    if (after.size() == before.size() && after.type() == before.type())
    {
        cv::Mat d;
        cv::absdiff(before, after, d);
        double md = cv::mean(d)[0];
        ROS_INFO("Test: composite mean|diff| before->after = %.4f "
                 "(0 = no change, >1 = real motion rendered).", md);
    }
    else
    {
        ROS_WARN("Test: composite size/type changed between before and after.");
    }

    // ---- Match features ----
    std::vector<Displacement> disp = matchFeatures(after, refs);
    ROS_INFO("Test: matched %zu / %zu features.", disp.size(), refs.size());

    if (disp.empty()) {
        ROS_WARN("Test: no matches; cannot compute displacement.");
        g_busy.store(false);
        return;
    }

    // ---- Observed mean displacement (received / mirrored frame) ----
    double sum_du_obs = 0.0, sum_dv_obs = 0.0;
    for (const auto& d : disp) {
        sum_du_obs += (d.cur_xy.x - d.ref_xy.x);
        sum_dv_obs += (d.cur_xy.y - d.ref_xy.y);
    }
    double mean_du_obs = sum_du_obs / disp.size();
    double mean_dv_obs = sum_dv_obs / disp.size();

    // ---- Predicted mean displacement (received / mirrored frame) ----
    //
    // Physics:
    //   L(x_phys, y_phys, Z) is defined by   d/dt (x_phys, y_phys) = L · v_lens
    //   In pixels,                          du_phys/dt = fu * (L · v_lens)(0)
    //   For centre lens,                    v_lens = v_CE
    //   The received sub-image is mirrored: u_rx = 2·cu - u_phys
    //     =>                                 du_rx/dt  = -fu * (L · v_CE)(0)
    //
    // We compute L at each reference feature (in physical normalised coords,
    // obtained by flipping the received pixel coords -- same as the controller
    // does) and average the predictions.
    double sum_du_prd = 0.0, sum_dv_prd = 0.0;
    for (const auto& rf : refs)
    {
        // Received pixel coords -> normalised (received frame)
        double x_rx = (rf.ref_xy.x - CAM_CU) / CAM_FU;
        double y_rx = (rf.ref_xy.y - CAM_CV) / CAM_FV;

        // Received -> physical (un-mirror), matching the controller
        double x_phys = MIRROR_LENS_IMAGE ? -x_rx : x_rx;
        double y_phys = MIRROR_LENS_IMAGE ? -y_rx : y_rx;

        Eigen::Matrix<double,2,6> L = interactionMatrix(x_phys, y_phys, Z_CONSTANT);
        Eigen::Matrix<double,2,1> p_dot = L * v_CE;   // d/dt (x_phys, y_phys)

        // Received-frame prediction
        double du_prd = (MIRROR_LENS_IMAGE ? -1.0 : 1.0) * CAM_FU * p_dot(0) * dt;
        double dv_prd = (MIRROR_LENS_IMAGE ? -1.0 : 1.0) * CAM_FV * p_dot(1) * dt;

        sum_du_prd += du_prd;
        sum_dv_prd += dv_prd;
    }
    double mean_du_prd = sum_du_prd / refs.size();
    double mean_dv_prd = sum_dv_prd / refs.size();

    // ---- Report ----
    ROS_INFO("==================================================");
    ROS_INFO(" IBVS sign test -- centre lens %d, %zu features",
             centerIdx, disp.size());
    ROS_INFO("--------------------------------------------------");
    ROS_INFO(" Commanded CE velocity:");
    ROS_INFO("   linear  = [%+.4f %+.4f %+.4f] m/s",
             v_CE(0), v_CE(1), v_CE(2));
    ROS_INFO("   angular = [%+.4f %+.4f %+.4f] rad/s",
             v_CE(3), v_CE(4), v_CE(5));
    ROS_INFO(" dt = %.2f s", dt);
    ROS_INFO("--------------------------------------------------");
    ROS_INFO(" Observed mean pixel displacement (received frame):");
    ROS_INFO("   du = %+.3f px    dv = %+.3f px", mean_du_obs, mean_dv_obs);
    ROS_INFO(" Predicted mean pixel displacement (received frame):");
    ROS_INFO("   du = %+.3f px    dv = %+.3f px", mean_du_prd, mean_dv_prd);
    ROS_INFO("--------------------------------------------------");

    auto verdict = [](double obs, double prd, const char* name) {
        if (std::abs(obs) < 0.5 || std::abs(prd) < 0.5) {
            ROS_INFO("  %-4s : INCONCLUSIVE  (obs=%+.2f, prd=%+.2f)", name, obs, prd);
            return;
        }
        if (obs * prd > 0.0)
            ROS_INFO("  %-4s : SIGN OK       (obs=%+.2f, prd=%+.2f)", name, obs, prd);
        else
            ROS_WARN("  %-4s : SIGN FLIP     (obs=%+.2f, prd=%+.2f)", name, obs, prd);
    };
    verdict(mean_du_obs, mean_du_prd, "du");
    verdict(mean_dv_obs, mean_dv_prd, "dv");
    ROS_INFO("==================================================");

    g_busy.store(false);
}

// --------------------------------------------------------------------------
// Trigger callback
// --------------------------------------------------------------------------
void commandCallback(const geometry_msgs::Twist::ConstPtr& msg)
{
    Eigen::VectorXd v_CE(6);
    v_CE << msg->linear.x,  msg->linear.y,  msg->linear.z,
            msg->angular.x, msg->angular.y, msg->angular.z;
    runTest(v_CE, DT_TEST);
}

// --------------------------------------------------------------------------
// main
// --------------------------------------------------------------------------
int main(int argc, char** argv)
{
    ros::init(argc, argv, "ibvs_sign_test");
    ros::NodeHandle nh;

    ros::AsyncSpinner spinner(4);
    spinner.start();

    static moveit::planning_interface::MoveGroupInterface moveGroup(GROUP_NAME);
    moveGroup.setEndEffectorLink(END_EFFECTOR_LINK);
    moveGroup.setPoseReferenceFrame(WORLD_FRAME);
    moveGroup.setMaxVelocityScalingFactor(0.1);
    moveGroup.setMaxAccelerationScalingFactor(0.1);
    g_moveGroup = &moveGroup;

    static tf2_ros::Buffer tfBuffer;
    static tf2_ros::TransformListener tfListener(tfBuffer);
    g_tfBuffer = &tfBuffer;

    ros::Subscriber subImage =
        nh.subscribe("/compound_eye/composite_image", 1, compositeCallback);
    ros::Subscriber subCmd =
        nh.subscribe("/compound_eye/test/command", 1, commandCallback);

    ROS_INFO("==================================================");
    ROS_INFO(" ibvs_sign_test -- IBVS interaction-sign checker");
    ROS_INFO("==================================================");
    ROS_INFO(" Publish a geometry_msgs/Twist to trigger a test.");
    ROS_INFO(" The node will: grab a frame, command the motion,");
    ROS_INFO(" grab another frame, and report SIGN OK / SIGN FLIP");
    ROS_INFO(" per pixel axis.");
    ROS_INFO("--------------------------------------------------");
    ROS_INFO(" Run this INSTEAD of the controller (Ctrl-C the");
    ROS_INFO(" controller first -- both nodes command the robot).");
    ROS_INFO("==================================================");

    ros::waitForShutdown();
    spinner.stop();
    return 0;
}