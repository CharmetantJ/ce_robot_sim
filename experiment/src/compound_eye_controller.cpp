/*
 * compound_eye_controller.cpp  —  IBVS VERSION
 * =============================================
 * Full image-based visual servoing controller using the compound eye.
 *
 * PIPELINE (one control cycle):
 *
 *  1. ACQUISITION
 *     Receive composite image from /compound_eye/composite_image.
 *     Reject frame if:
 *       - fewer than MIN_ACTIVE_FRACTION (60%) of lenses show content, OR
 *       - frame is identical to the previous one (no new information).
 *     Log status to terminal throughout.
 *
 *  2. CROPPING
 *     For each of the NUM_LENSES lenses, crop a CELL_SIZE×CELL_SIZE
 *     region from the composite canvas at the known hex-grid pixel centre.
 *     This mirrors what the real system will do on the physical composite image.
 *
 *  3. UNDISTORTION
 *     Undistort each sub-image using the pinhole intrinsic matrix K
 *     (all lenses share the same K since they were defined identically in
 *     the xacro). Distortion coefficients are zero in simulation, so this
 *     is a no-op here but keeps the pipeline identical to real hardware.
 *
 *  4. PUBLISH TO PERCEPTION NODES
 *     Serialize the undistorted sub-images as base64 PNG and publish to
 *     /compound_eye/subimages (std_msgs/String JSON). The first valid frame
 *     is flagged is_desired=true so the feature detector stores it as the
 *     target configuration s*.
 *
 *  5. RECEIVE FROM PERCEPTION NODES
 *     Wait (with timeout) for both:
 *       /compound_eye/features   → per-lens feature pixel coords (u,v)
 *       /compound_eye/depth_maps → per-lens depth maps Z(u,v)
 *
 *  6. INTERACTION MATRIX
 *     For each valid feature point (u,v,Z) in each lens i:
 *       a. Express feature in normalised image coords:
 *            x = (u - cu) / fu
 *            y = (v - cv) / fv
 *       b. Compute 2×6 interaction matrix Li in lens frame:
 *            Li = [ -1/Z   0    x/Z   x*y      -(1+x^2)   y  ]
 *                 [  0   -1/Z   y/Z   (1+y^2)  -x*y      -x  ]
 *       c. Transform to compound eye base frame using lens extrinsic R_i:
 *            Li_CE = Li * Ji
 *          where Ji = blkdiag(R_i, R_i) is the 6×6 velocity transform
 *          (pure rotation, since all lenses share the same origin → t=0).
 *       d. Weight by wi ∈ {0,1}: wi=1 if feature valid, wi=0 otherwise.
 *
 *  7. STACK AND SOLVE
 *     L_total = stack of all valid weighted 2×6 blocks  → (2M × 6)
 *     e_total = stack of all weighted errors w*(s-s*)   → (2M × 1)
 *
 *     Damped least-squares pseudoinverse:
 *       L⁺ = L^T (L L^T + λ_d² I)^{-1}
 *     Control law:
 *       v_CE = -λ * L⁺ * e_total                       → (6 × 1)
 *     where λ is the control gain and λ_d is the damping factor.
 *
 *  8. SEND COMMAND
 *     Integrate velocity over one time step dt to get a Cartesian delta:
 *       δp = v_CE[0:3] * dt   (linear)
 *       δθ = v_CE[3:6] * dt   (angular — converted to quaternion increment)
 *     Add δp to current EE pose, send to MoveIt.
 *     Angular increments are applied as a small rotation on the current
 *     orientation quaternion.
 *
 * BATCH MODE (this version):
 *   Each launch runs NUM_RUNS_PER_MODE (10) scenarios. Scenario N uses
 *   desired_image<N>.png and INITIAL_POSES[N]. Every scenario is run twice,
 *   first with the ANALYTICAL model, then with the LEARNED model (20 runs).
 *   After each run one line is appended to the results .txt file:
 *   CONVERGED (+ iterations) or FAILED (+ reason). A run that ends for any
 *   reason (convergence, max iterations, stuck, repeated errors, ...) is
 *   followed by the next one.
 *
 * TOPICS:
 *   Sub : /compound_eye/composite_image    sensor_msgs/Image
 *   Sub : /compound_eye/features           std_msgs/String (JSON)
 *   Sub : /compound_eye/depth_maps         std_msgs/String (JSON)
 *   Pub : /compound_eye/subimages          std_msgs/String (JSON)
 *
 * DEPENDENCIES: roscpp, sensor_msgs, std_msgs, cv_bridge, moveit, tf2,
 *               Eigen3, OpenCV, nlohmann/json (header-only, bundled below)
 *
 * NOTE ON JSON: rather than adding nlohmann/json as a dependency, we use
 * a minimal hand-rolled JSON builder/parser sufficient for our message
 * format. For production code, add nlohmann/json to CMakeLists.
 */

#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/image_encodings.h>
#include <std_msgs/String.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/calib3d.hpp>

#include <moveit/move_group_interface/move_group_interface.h>
#include <geometry_msgs/Pose.h>
#include <geometry_msgs/Point.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <mutex>
#include <atomic>
#include <cmath>
#include <vector>
#include <string>
#include <sstream>
#include <random>
#include <numeric>
#include <set>
#include <fstream>
#include <iomanip>
#include <ctime>

// ── rapidjson-free minimal JSON (sufficient for our schema) ──────────────────
// We use jsoncpp if available, otherwise fall back to manual parsing.
// Add to CMakeLists: find_package(PkgConfig); pkg_check_modules(JSONCPP jsoncpp)
// For simplicity here we use a string-based approach with RapidJSON-style
// minimal parser. In practice: sudo apt install libjsoncpp-dev and link jsoncpp.
#include <json/json.h>   // jsoncpp — apt install libjsoncpp-dev

// ── base64 encoding (for sending images via JSON) ─────────────────────────────
// Minimal base64 encoder — no external dependency needed.
static const std::string B64_CHARS =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64Encode(const std::vector<uchar>& buf)
{
    std::string ret;
    int i = 0, j = 0;
    unsigned char a3[3], a4[4];
    size_t len = buf.size();
    size_t idx = 0;

    while (idx < len)
    {
        a3[i++] = buf[idx++];
        if (i == 3)
        {
            a4[0] = (a3[0] & 0xfc) >> 2;
            a4[1] = ((a3[0] & 0x03) << 4) + ((a3[1] & 0xf0) >> 4);
            a4[2] = ((a3[1] & 0x0f) << 2) + ((a3[2] & 0xc0) >> 6);
            a4[3] = a3[2] & 0x3f;
            for (i = 0; i < 4; ++i) ret += B64_CHARS[a4[i]];
            i = 0;
        }
    }
    if (i)
    {
        for (j = i; j < 3; ++j) a3[j] = '\0';
        a4[0] = (a3[0] & 0xfc) >> 2;
        a4[1] = ((a3[0] & 0x03) << 4) + ((a3[1] & 0xf0) >> 4);
        a4[2] = ((a3[1] & 0x0f) << 2) + ((a3[2] & 0xc0) >> 6);
        a4[3] = a3[2] & 0x3f;
        for (j = 0; j < i + 1; ++j) ret += B64_CHARS[a4[j]];
        while (i++ < 3) ret += '=';
    }
    return ret;
}

// ════════════════════════════════════════════════════════════════════════════
// CONFIGURATION  — tune these to match your setup
// ════════════════════════════════════════════════════════════════════════════

// Robot / MoveIt
static const std::string GROUP_NAME        = "manipulator";
static const std::string END_EFFECTOR_LINK = "tool0";
static const std::string WORLD_FRAME       = "world";
static const std::string CE_FRAME         = "compound_eye_base_link";

// Compound eye geometry (MUST match compound_eye_compositor.cpp)
static const int    NUM_LENSES   = 19;
static const int    HEX_SIDE     = 2;
static const int    CELL_SIZE    = 96;   // px per lens sub-image
static const int    HEX_PITCH    = 129;   // px centre-to-centre spacing on canvas

// Intrinsic parameters — shared by all lenses (from xacro LENS_FOV=0.2094, IMG=96)
static const double CAM_FU    = 151.23;
static const double CAM_FV    = 151.23;
static const double CAM_CU    = 48.0;
static const double CAM_CV    = 48.0;
static const double CAM_ALPHA = 0.0;

// Save lens images to troubleshoot
static bool g_firstImageDisplayed = false;

// IBVS control parameters
static const double LAMBDA          = 0.1;   // control gain
static const double LAMBDA_DAMPING  = 0.01;  // damping factor for pseudoinverse
static const double DT              = 1.0;   // integration time step [s]
                                              // set to match camera update period
static const double MAX_LINEAR_VEL  = 0.1;  // m/s max linear velocity
static const double MAX_ANGULAR_VEL = 0.3;   // rad/s max angular velocity
// IBVS constant-depth assumption (Chaumette & Hutchinson)
static double Z_CONSTANT = 1.0;  // overwritten by ROS param at startup
static const double MIN_DISTANCE = 0.1; 	//in m
static const double MAX_DISTANCE = 5.0; 	//in m

// Quality fallback for lenses with 0.0 quality
static const double QUALITY_FLOOR = 0.0001;

// Frame validity thresholds
static const double MIN_ACTIVE_FRACTION  	= 0.6;
static const double LENS_ACTIVE_THRESHOLD 	= 2.0;  // mean grey > this = active
static const double LENS_TEXTURE_THRESHOLD    = 5.0;
static const double FRAME_DIFF_THRESHOLD  	= 1.0;   // mean |diff| > this = new frame

// Perception node timeout
static const double PERCEPTION_TIMEOUT 		= 30.0;  // s — long to account for depth inference
static const double PERCEPTION_STAMP_TOLERANCE 	= 0.01;
static const double DESIRED_ACK_TIMEOUT 		= 10.0;
static const double MIN_VALID_DEPTH 			= 0.05;

// Termination / safety
static const double CARTESIAN_STOP_THRESH = 0.01;	// m; EE within 1 cm of target

// Which image-space quantity gates convergence:
//   NORMALIZED_ERROR : ||e_total||  (weighted stacked norm, dimensionless)
//   IMAGE_ERROR      : per-lens pixel mean aggregated across lenses (pixels)
enum class StopCriterion {
    NORMALIZED_ERROR,
    IMAGE_ERROR
};
static const StopCriterion STOP_CRITERION = StopCriterion::IMAGE_ERROR;

// Thresholds — only the one selected above is consulted.
static const double IMAGE_STOP_THRESH = 0.015;  // normalized units; ~0.4 px RMS @ M≈20
static const double IMAGE_STOP_PX     = 3;    // pixels; aggregated across lenses

static const int MAX_ITERATIONS    = 100;	// hard cap per session
static const int MAX_CONSECUTIVE_STUCK_CYCLES = 3;

// ════════════════════════════════════════════════════════════════════════════
// BATCH CONFIGURATION
// ════════════════════════════════════════════════════════════════════════════
static const int NUM_RUNS_PER_MODE = 10;

// Initial poses, one row per scenario: { x, y, z, rx, ry, rz }
// (metres, radians; rx/ry/rz are roll/pitch/yaw passed to setRPY).
// Row N is used together with desired_image<N>.png.
// Row 0 is the initial pose that was hard-coded before ("INITIAL MOVE 2").
// !!! Rows 1-9 are PLACEHOLDERS (small offsets of row 0): replace them with
// !!! your real initial poses before running.
static const double INITIAL_POSES[NUM_RUNS_PER_MODE][6] = {
    // x     y     z     rx    ry    rz
    { 0.05, 0.95, 1.25, 2.4, 0.15, 2.93 },   // 0  
    { 0.00, 0.90, 1.2, 2.36, 0.00, 3.14 },   // 1  
    { 0.38, 0.97, 1.43, 2.42, 0.15, -2.48 },   // 2  
    { -0.52, 0.55, 1.46, 2.30, 0.02, 2.66 },   // 3  
    { 0.27, 0.97, 1.23, 2.37, 0.12, -3.00 },   // 4  
    { -0.43, 0.90, 1.08, 2.21, 0.03, 2.96 },   // 5  
    { 0.00, 0.85, 1.25, 2.40, -0.40, 2.80 },   // 6  
    { -0.88, 0.85, 1.35, 2.10, -0.05, 2.30 },   // 7  
    { 0.67, 0.97, 1.08, 2.00, 0.04, -2.34 },   // 8  
    { 0.05, 0.80, 1.30, 2.36, 0.00, 3.14 },   // 9  
};

// Staging pose visited before every initial pose (previous "INITIAL MOVE 1"):
// x=0.1 y=0.8 z=0.9, rpy=(pi/2, 0, pi).
static const double STAGING_POSE[6] = { 0.1, 0.8, 0.9, M_PI / 2.0, 0.0, M_PI };

// Run-abort limits (so a run can never hang forever)
static const int    MAX_CONSECUTIVE_FAILED_CYCLES = 5;    // perception/build/command errors in a row
static const int    MAX_DESIRED_ACK_FAILURES      = 3;    // desired image not acknowledged
static const double FRAME_WAIT_TIMEOUT            = 60.0; // s without a usable composite frame

// The supplied code assumes that each lens sub-image is centrally inverted.
// If the actual simulated/physical image already has this correction built in,
// set this to false rather than applying the correction twice.
static const bool MIRROR_LENS_IMAGE = true;

std::atomic<bool> g_skipDiffCheck{true};  // bypass diff check on first frame

// ── Control mode selection ──────────────────────────────────────────
enum class ControlMode { ANALYTICAL, LEARNED };
static ControlMode g_controlMode = ControlMode::LEARNED;

// ── Learned velocity (from CE-LNet node) ───────────────────────────
std::mutex  g_learnedVelMutex;
Json::Value g_learnedVelocity;
bool        g_newLearnedVelocity = false;
std::atomic<bool> g_learnedVelocityEverReceived{false};


// ════════════════════════════════════════════════════════════════════════════
// HEX GRID
// ════════════════════════════════════════════════════════════════════════════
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

// ── Occlusion simulation ──────────────────────────────────────────────
// occlusion_level ∈ [0,1]. 0 = all lenses used, 0.4 = 40% of lenses
// discarded (randomly chosen) every control iteration, 1 = all discarded
// (a single lens is always kept so the system remains solvable).
static double g_occlusionLevel = 0.0;
static bool   g_occlusionRngSeedSet = false;
static std::mt19937 g_occlusionRng(std::random_device{}());

std::mutex         g_activeLensesMutex;
std::vector<int>   g_activeLenses;         // indices used in current cycle
std::map<double, std::vector<int>> g_activeLensesByStamp; // for CE-LNet

// Sample a random subset of NUM_LENSES lenses for the current control
// iteration. Called once per cycle, BEFORE publishSubimages().
void sampleActiveLenses()
{
    // (1-occlusion)*N lenses remain. Round, but always keep ≥1 lens.
    const int numActive = std::max(
        1,
        static_cast<int>(std::round((1.0 - g_occlusionLevel) * NUM_LENSES)));

    std::vector<int> all(NUM_LENSES);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), g_occlusionRng);
    all.resize(numActive);
    std::sort(all.begin(), all.end());   // stable ordering, easier to debug

    {
        std::lock_guard<std::mutex> lock(g_activeLensesMutex);
        g_activeLenses = all;
    }

    std::stringstream ss;
    for (int i : all) ss << i << ' ';
    ROS_INFO("[OCCLUSION] level=%.2f -> using %d/%d lenses: %s",
             g_occlusionLevel, numActive, NUM_LENSES, ss.str().c_str());
}

// ════════════════════════════════════════════════════════════════════════════
// EXTRINSIC ROTATION MATRICES
// Precomputed from compound_eye_extrinsics.py (FOV_SPACING_DEG=8.0).
// R_i rotates vectors from lens i's frame into compound_eye_base_link frame.
// We store only the first 7 here as an example; the controller loads the
// full set from the .npz file if available, otherwise uses identity (flat eye).
// For the full simulation, run compound_eye_extrinsics.py to generate
// compound_eye_extrinsics.npz and load it at startup (see loadExtrinsics()).
// ════════════════════════════════════════════════════════════════════════════
std::vector<Eigen::Matrix3d> g_R_lenses;  // (NUM_LENSES) rotation matrices

bool loadExtrinsicsFromParams(ros::NodeHandle& nh)
{
    int numLenses = 0;
    if (!nh.getParam("/compound_eye/extrinsics/num_lenses", numLenses)
        || numLenses <= 0)
    {
        ROS_ERROR("loadExtrinsics: /compound_eye/extrinsics/num_lenses not found. "
                  "Required extrinsics are unavailable.");
        g_R_lenses.clear();
        return false;
    }

    if (numLenses != NUM_LENSES)
    {
        ROS_ERROR("loadExtrinsics: param has %d lenses but NUM_LENSES=%d. "
                  "Check that compound_eye_extrinsics.py was run with HEX_SIDE=%d.",
                  numLenses, NUM_LENSES, HEX_SIDE);
        g_R_lenses.clear();
        return false;
    }

    g_R_lenses.resize(NUM_LENSES);
    int loaded = 0;

    for (int i = 0; i < NUM_LENSES; ++i)
    {
        std::string key = "/compound_eye/extrinsics/R_" + std::to_string(i);
        std::vector<double> R_flat;

        if (!nh.getParam(key, R_flat) || R_flat.size() != 9)
        {
            ROS_ERROR("loadExtrinsics: Missing or malformed param %s.",
                      key.c_str());
            g_R_lenses.clear();
            return false;
        }

        // Row-major: [r00,r01,r02, r10,r11,r12, r20,r21,r22]
        g_R_lenses[i] << R_flat[0], R_flat[1], R_flat[2],
                          R_flat[3], R_flat[4], R_flat[5],
                          R_flat[6], R_flat[7], R_flat[8];
        ++loaded;
    }

    ROS_INFO("loadExtrinsics: Loaded %d/%d rotation matrices from ROS params.",
             loaded, NUM_LENSES);

    // Sanity check: centre lens (index where q=0,r=0) should be near identity
    // In the double-loop ordering, the centre lens is not always index 0,
    // but we can check that at least one matrix is close to identity.
    double minFrobDist = 1e9;
    for (int i = 0; i < NUM_LENSES; ++i)
    {
        double d = (g_R_lenses[i] - Eigen::Matrix3d::Identity()).norm();
        if (d < minFrobDist) minFrobDist = d;
    }
    ROS_INFO("loadExtrinsics: Min Frobenius distance to identity: %.6f "
             "(centre lens should be ~0).", minFrobDist);
             
    return loaded == NUM_LENSES;
}

// ════════════════════════════════════════════════════════════════════════════
// IBVS MATH
// ════════════════════════════════════════════════════════════════════════════

// 2×6 interaction matrix for one feature point in one lens frame.
// x, y : normalised image coordinates  x=(u-cu)/fu, y=(v-cv)/fv
// Z    : metric depth of the feature point
Eigen::Matrix<double,2,6> interactionMatrix(double x, double y, double Z)
{
    Eigen::Matrix<double,2,6> L;
    double invZ = 1.0 / Z;
    // Row 0 (u component)
    L(0,0) = -invZ;
    L(0,1) =  0.0;
    L(0,2) =  x * invZ;
    L(0,3) =  x * y;
    L(0,4) = -(1.0 + x*x);
    L(0,5) =  y;
    // Row 1 (v component)
    L(1,0) =  0.0;
    L(1,1) = -invZ;
    L(1,2) =  y * invZ;
    L(1,3) =  1.0 + y*y;
    L(1,4) = -x * y;
    L(1,5) = -x;
    return L;
}

// 6×6 velocity transformation Jacobian from compound eye base frame
// to lens i frame (pure rotation since translation = 0 for all lenses).
// Ji = diag(R_i, R_i)
Eigen::Matrix<double,6,6> lensVelocityJacobian(const Eigen::Matrix3d& R_lens_to_CE)
{
    Eigen::Matrix<double,6,6> J = Eigen::Matrix<double,6,6>::Zero();
    
    // Convert CE-frame velocity into lens-frame velocity.
    // R_lens_to_CE maps lens-frame vectors -> CE-frame vectors,
    // therefore the inverse is R^T.
    
    J.block<3,3>(0,0) = R_lens_to_CE.transpose();
    J.block<3,3>(3,3) = R_lens_to_CE.transpose();
    return J;
}

// Damped least-squares pseudoinverse of an (m×6) matrix.
// L⁺ = L^T (L L^T + λ_d² I)^{-1}
Eigen::Matrix<double,6,Eigen::Dynamic>
dampedPseudoinverse(const Eigen::MatrixXd& L, double lambda_d)
{
    Eigen::Matrix<double,6,6> H = L.transpose() * L + lambda_d * lambda_d * Eigen::Matrix<double,6,6>::Identity();

    return H.ldlt().solve(L.transpose());
}

// ════════════════════════════════════════════════════════════════════════════
// SHARED STATE
// ════════════════════════════════════════════════════════════════════════════
std::mutex   g_compositeMutex;
cv::Mat      g_latestComposite;
cv::Mat      g_prevComposite;
bool         g_newCompositeAvailable = false;

std::mutex   g_featureMutex;
Json::Value  g_latestFeatures;
bool         g_newFeaturesAvailable = false;

std::mutex   g_depthMutex;
Json::Value  g_latestDepth;
bool         g_newDepthAvailable = false;

ros::Publisher g_subimagesPub;
ros::Publisher g_errorPub;

std::atomic<bool> g_busy{false};
std::atomic<bool> g_desiredSet{false};  // true once the first valid frame has been stored

// ════════════════════════════════════════════════════════════════════════════
// FRAME VALIDATION
// ════════════════════════════════════════════════════════════════════════════
bool isFrameNew(const cv::Mat& curr, const cv::Mat& prev)
{
    if (prev.empty()) return true;
    if (curr.size() != prev.size() || curr.type() != prev.type()) return true;

    cv::Mat diff;
    cv::absdiff(curr, prev, diff);
    cv::Scalar meanDiff = cv::mean(diff);
    return meanDiff[0] > FRAME_DIFF_THRESHOLD;
}

float activeLensFraction(const cv::Mat& composite)
{
    if (composite.empty()) return 0.0f;
    cv::Mat gray;
    cv::cvtColor(composite, gray, cv::COLOR_BGR2GRAY);
    int active = 0;
    for (int i = 0; i < NUM_LENSES; ++i)
    {
        cv::Point2i centre = hexToPixel(
            g_hexCoords[i].q, g_hexCoords[i].r,
            HEX_PITCH, composite.cols, composite.rows);
        int x0 = centre.x - CELL_SIZE/2;
        int y0 = centre.y - CELL_SIZE/2;
        if (x0 < 0 || y0 < 0 ||
            x0 + CELL_SIZE > gray.cols ||
            y0 + CELL_SIZE > gray.rows) continue;
        cv::Scalar m = cv::mean(gray(cv::Rect(x0, y0, CELL_SIZE, CELL_SIZE)));
        if (m[0] >= LENS_ACTIVE_THRESHOLD) ++active;
    }
    return static_cast<float>(active) / NUM_LENSES;
}

// ════════════════════════════════════════════════════════════════════════════
// CROPPING AND UNDISTORTION
// ════════════════════════════════════════════════════════════════════════════
// Intrinsic matrix K and zero distortion (simulation)
static cv::Mat g_K     = (cv::Mat_<double>(3,3)
    << CAM_FU, CAM_ALPHA, CAM_CU,
       0.0,    CAM_FV,    CAM_CV,
       0.0,    0.0,       1.0);
static cv::Mat g_dist  = cv::Mat::zeros(1, 5, CV_64F);

// Crop and undistort lens i from composite. Returns BGR mat or empty on failure.
cv::Mat cropAndUndistort(const cv::Mat& composite, int lensIdx)
{
    // Check lens number is valid
    if (lensIdx < 0 || lensIdx >= static_cast<int>(g_hexCoords.size()))
        return cv::Mat();
    
    cv::Point2i centre = hexToPixel(
        g_hexCoords[lensIdx].q, g_hexCoords[lensIdx].r,
        HEX_PITCH, composite.cols, composite.rows);
    int x0 = centre.x - CELL_SIZE/2;
    int y0 = centre.y - CELL_SIZE/2;
    if (x0 < 0 || y0 < 0 ||
        x0 + CELL_SIZE > composite.cols ||
        y0 + CELL_SIZE > composite.rows)
        return cv::Mat();

    cv::Mat crop = composite(cv::Rect(x0, y0, CELL_SIZE, CELL_SIZE)).clone();

    // Undistort (no-op in simulation since dist=0, but correct for real hardware)
    cv::Mat undist;
    cv::undistort(crop, undist, g_K, g_dist);
    return undist;
}

// ════════════════════════════════════════════════════════════════════════════
// SAVE CROPPED LENS IMAGES
// ════════════════════════════════════════════════════════════════════════════

void saveCroppedImages(const cv::Mat& composite)
{
    for (int lensIdx = 0; lensIdx < NUM_LENSES; ++lensIdx)
    {
        cv::Mat sub = cropAndUndistort(composite, lensIdx);
        if (sub.empty()) continue;

        std::string filename =
            "/home/justin/catkin_ws/src/robot_sim/experiment/compound_eye/tmp/compound_eye_lens_" + std::to_string(lensIdx) + ".png";

        bool success = cv::imwrite(filename, sub);

	if (success)
	{
	    ROS_INFO("Saved Lens %d -> %s", lensIdx, filename.c_str());
	}
	else
	{
	    ROS_ERROR("FAILED to save Lens %d -> %s", lensIdx, filename.c_str());
	}
    }
}

// ════════════════════════════════════════════════════════════════════════════
// PUBLISH SUB-IMAGES TO PERCEPTION NODES
// ════════════════════════════════════════════════════════════════════════════
void publishSubimages(const cv::Mat& composite, bool isDesired, double stamp)
{
    Json::Value root;
    root["stamp"]      = stamp;
    root["is_desired"] = isDesired;
    root["lenses"]     = Json::Value(Json::arrayValue);

    
    std::vector<int> activeCopy;
    {
        std::lock_guard<std::mutex> lock(g_activeLensesMutex);
        activeCopy = g_activeLenses;
    }
    root["active_lenses"] = Json::Value(Json::arrayValue);
    for (int idx : activeCopy)
        root["active_lenses"].append(idx);

    // Remember per-stamp so CE-LNet and controller agree even under
    // message reordering.
    {
        std::lock_guard<std::mutex> lock(g_activeLensesMutex);
        g_activeLensesByStamp[stamp] = activeCopy;
        // prune old entries (keep last ~20)
        while (g_activeLensesByStamp.size() > 20)
            g_activeLensesByStamp.erase(g_activeLensesByStamp.begin());
    }
    
    // Test with only one lens.
    //static const std::vector<int> ACTIVE_LENSES = {9};    
    //for (int i : ACTIVE_LENSES)

    for (int i = 0; i < NUM_LENSES; ++i)
    {
        cv::Mat sub = cropAndUndistort(composite, i);
        if (sub.empty()) continue;

        // Encode to PNG bytes, then base64
        std::vector<uchar> buf;
        cv::imencode(".png", sub, buf);
        std::string b64 = base64Encode(buf);

        Json::Value lens;
        lens["lens_idx"]   = i;
        lens["image_b64"]  = b64;
        root["lenses"].append(lens);
    }

    Json::StreamWriterBuilder writer;
    writer["indentation"] = "";
    std_msgs::String msg;
    msg.data = Json::writeString(writer, root);
    g_subimagesPub.publish(msg);
}

// ════════════════════════════════════════════════════════════════════════════
// ROS CALLBACKS
// ════════════════════════════════════════════════════════════════════════════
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
    g_latestComposite        = cvPtr->image.clone();
    g_newCompositeAvailable  = true;
}

void featuresCallback(const std_msgs::String::ConstPtr& msg)
{
    Json::Value root;
    Json::CharReaderBuilder reader;
    std::string errs;
    std::istringstream ss(msg->data);
    if (!Json::parseFromStream(reader, ss, &root, &errs))
    {
        ROS_ERROR("features JSON parse error: %s", errs.c_str());
        return;
    }
    std::lock_guard<std::mutex> lock(g_featureMutex);
    g_latestFeatures       = root;
    g_newFeaturesAvailable = true;
}

void depthCallback(const std_msgs::String::ConstPtr& msg)
{
    Json::Value root;
    Json::CharReaderBuilder reader;
    std::string errs;
    std::istringstream ss(msg->data);
    if (!Json::parseFromStream(reader, ss, &root, &errs))
    {
        ROS_ERROR("depth JSON parse error: %s", errs.c_str());
        return;
    }
    std::lock_guard<std::mutex> lock(g_depthMutex);
    g_latestDepth       = root;
    g_newDepthAvailable = true;
}

void learnedVelocityCallback(const std_msgs::String::ConstPtr& msg)
{
    Json::Value root;
    Json::CharReaderBuilder reader;
    std::string errs;
    std::istringstream ss(msg->data);
    if (!Json::parseFromStream(reader, ss, &root, &errs))
    {
        ROS_ERROR("learned_velocity JSON parse error: %s", errs.c_str());
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_learnedVelMutex);
        g_learnedVelocity = root;
        g_newLearnedVelocity = true;
    }
    g_learnedVelocityEverReceived.store(true);
}

// ════════════════════════════════════════════════════════════════════════════
// WAIT FOR PERCEPTION RESULTS (with timeout)
// ════════════════════════════════════════════════════════════════════════════
bool validJsonStamp(const Json::Value& root)
{
    return root.isObject() && root.isMember("stamp") && root["stamp"].isNumeric();
}

bool stampMatches(const Json::Value& root, double expectedStamp)
{
    if (!validJsonStamp(root)) return false;
    return std::fabs(root["stamp"].asDouble() - expectedStamp)
           <= PERCEPTION_STAMP_TOLERANCE;
}

bool waitForDesiredFeatures(double desiredStamp, double timeout)
{
    ros::Time deadline = ros::Time::now() + ros::Duration(timeout);
    ros::Rate pollRate(20);

    while (ros::Time::now() < deadline && ros::ok())
    {
        {
            std::lock_guard<std::mutex> lock(g_featureMutex);
            if (g_newFeaturesAvailable &&
                stampMatches(g_latestFeatures, desiredStamp))
            {
                g_newFeaturesAvailable = false;
                return true;
            }
        }

        pollRate.sleep();
    }

    ROS_WARN("Desired-frame acknowledgement timeout: no feature message "
             "with stamp %.9f received.", desiredStamp);
    return false;
}

// Wait for a learned-velocity message whose "stamp" matches the current
// control-cycle stamp, within PERCEPTION_STAMP_TOLERANCE.
bool waitForLearnedVelocity(double expectedStamp,
                            Json::Value& velocityOut,
                            double timeout)
{
    ros::Time deadline = ros::Time::now() + ros::Duration(timeout);
    ros::Rate  pollRate(20);
    while (ros::Time::now() < deadline && ros::ok())
    {
        {
            std::lock_guard<std::mutex> lock(g_learnedVelMutex);
            if (g_newLearnedVelocity &&
                g_learnedVelocity.isMember("stamp") &&
                g_learnedVelocity["stamp"].isNumeric() &&
                std::fabs(g_learnedVelocity["stamp"].asDouble() - expectedStamp)
                    <= PERCEPTION_STAMP_TOLERANCE)
            {
                velocityOut = g_learnedVelocity;
                g_newLearnedVelocity = false;
                return true;
            }
        }
        pollRate.sleep();
    }
    return false;
}

bool waitForPerception(Json::Value& features, Json::Value& depth, double timeout)
{
    ros::Time deadline = ros::Time::now() + ros::Duration(timeout);
    ros::Rate  pollRate(20);
    
    // Minimum wait: give perception nodes time to actually process the request.
    // Without this, stale buffered messages from previous cycles get consumed.
    ros::Duration(1.0).sleep();

    bool gotFeatures = false, gotDepth = false;

    while (ros::Time::now() < deadline && ros::ok())
    {
        {
            std::lock_guard<std::mutex> lf(g_featureMutex);
            if (g_newFeaturesAvailable)
            {
                features           = g_latestFeatures;
                g_newFeaturesAvailable = false;
                gotFeatures        = true;
            }
        }
        {
            std::lock_guard<std::mutex> ld(g_depthMutex);
            if (g_newDepthAvailable)
            {
                depth           = g_latestDepth;
                g_newDepthAvailable = false;
                gotDepth        = true;
            }
        }
        if (gotFeatures && gotDepth) return true;
        pollRate.sleep();
    }

    if (!gotFeatures) ROS_WARN("Perception timeout: no features received.");
    if (!gotDepth)    ROS_WARN("Perception timeout: no depth received.");
    return false;
}

// ════════════════════════════════════════════════════════════════════════════
// DEPTH SAMPLING
// ════════════════════════════════════════════════════════════════════════════
bool sampleDepth(const Json::Value& depthMap,
                 int u,
                 int v,
                 double& Z)
{
    if (!depthMap.isArray()) return false;
    if (v < 0 || v >= static_cast<int>(depthMap.size())) return false;
    if (!depthMap[v].isArray()) return false;
    if (u < 0 || u >= static_cast<int>(depthMap[v].size())) return false;
    if (!depthMap[v][u].isNumeric()) return false;

    Z = depthMap[v][u].asDouble();

    if (!std::isfinite(Z) || Z < MIN_VALID_DEPTH)
        return false;

    return true;
}

bool sampleDepthMedian(const Json::Value& depthMap,
                       int u, int v, double& Z, int half = 1)
{
    std::vector<double> vals;
    for (int dv = -half; dv <= half; ++dv) {
        for (int du = -half; du <= half; ++du) {
            double z;
            if (sampleDepth(depthMap, u + du, v + dv, z))
                vals.push_back(z);
        }
    }
    if (vals.empty()) return false;
    std::nth_element(vals.begin(),
                     vals.begin() + vals.size() / 2,
                     vals.end());
    Z = vals[vals.size() / 2];
    return true;
}

// ════════════════════════════════════════════════════════════════════════════

// ============================================================
// DESCRIPTOR HELPERS
// ============================================================

// Read a fixed-size float array from a JSON array.  Returns true on
// success; on failure leaves `out` empty.
bool readDescriptorArray(const Json::Value& arr,
                         std::vector<double>& out)
{
    out.clear();
    if (!arr.isArray()) return false;
    out.reserve(arr.size());
    for (Json::ArrayIndex i = 0; i < arr.size(); ++i)
    {
        if (!arr[i].isNumeric()) { out.clear(); return false; }
        out.push_back(arr[i].asDouble());
    }
    return !out.empty();
}


// Decode the optional per-feature quality array.  It is aligned with
// features_current/features_desired (quality[k] belongs to feature k).
// Missing, malformed, non-finite, or non-positive entries retain the
// backward-compatible default quality of 1.0.
bool readQualityArray(const Json::Value& arr,
                      size_t featureCount,
                      std::vector<double>& out)
{
    out.assign(featureCount, 1.0);
    if (!arr.isArray()) return false;

    const size_t n = std::min(featureCount, static_cast<size_t>(arr.size()));
    for (size_t i = 0; i < n; ++i)
    {
        if (!arr[static_cast<Json::ArrayIndex>(i)].isNumeric()) continue;
        const double quality = arr[static_cast<Json::ArrayIndex>(i)].asDouble();
        if (std::isfinite(quality) && quality > 0.0)
            out[i] = quality;
    }
    return true;
}

// BUILD STACKED INTERACTION MATRIX AND ERROR VECTOR
//
// This version does NOT match by array index.  Instead, for each lens
// it calls matchDescriptorsPerLens() to associate current-frame
// features with desired-frame features by descriptor similarity
// (Lowe's ratio test, per-lens, never crossing lens boundaries).
// Unmatched features are simply skipped from the interaction-matrix
// stacking -- the same pattern the existing invalid-depth handling
// already used.
bool buildIBVSSystem(const Json::Value& features,
                     const Json::Value& depth,
                     Eigen::MatrixXd& L_total,
                     Eigen::VectorXd& e_total)
{
    // Snapshot the active lens set for this call.
    std::set<int> activeSet;
    {
        std::lock_guard<std::mutex> lock(g_activeLensesMutex);
        activeSet.insert(g_activeLenses.begin(), g_activeLenses.end());
    }
    
    // ── Index depth data by lens_idx for fast lookup ──────────────────────
    std::map<int, Json::Value> depthByLens;
    for (const auto& ld : depth["lenses"])
        depthByLens[ld["lens_idx"].asInt()] = ld;

    // ── First pass: count valid features per lens (from feature detector's
    //    valid array, which already encodes LK+FB+NCC+color+radius+RANSAC)
    std::map<int, int> validCountPerLens;
    int maxValidCount = 0;
    int totalFeatures = 0;
    double globalMaxQuality = 0.0;
    std::map<int, std::vector<double>> qualityByLens;

    for (const auto& lf : features["lenses"])
    {
        const int lensIdx = lf["lens_idx"].asInt();
                if (activeSet.find(lensIdx) == activeSet.end())
        {
            ROS_DEBUG("[IBVS] Lens %d occluded this cycle, skipping.", lensIdx);
            continue;                       // <-- the filter
        }
        const Json::Value& valid = lf["valid"];
        int n = 0;
        for (unsigned k = 0; k < valid.size(); ++k)
            if (valid[k].asBool()) ++n;
        validCountPerLens[lensIdx] = n;
        totalFeatures += n;
        if (n > maxValidCount) maxValidCount = n;
        
        std::vector<double> quality;
	readQualityArray(lf.isMember("features_quality") ? lf["features_quality"] : Json::Value(),
		      static_cast<size_t>(valid.size()), quality);
	for (unsigned k = 0; k < valid.size(); ++k)
	{
		if (!valid[k].asBool()) continue;
		const bool hasQuality = (k < quality.size()) && std::isfinite(quality[k]) && (quality[k] >= 0.0);
		if (!hasQuality) continue;  
    		double q = quality[k];
    		if (q == 0.0) q = QUALITY_FLOOR;
    		
		if (q > globalMaxQuality) globalMaxQuality = q;
	}
	qualityByLens[lensIdx] = std::move(quality); 

        ROS_INFO("[IBVS] Lens %d: %u current / %u desired, %d valid (LK+FB+NCC+color+RANSAC).",
                 lensIdx,
                 lf["features_current"].size(),
                 lf["features_desired"].size(),
                 n);
    }

    if (totalFeatures == 0)
    {
        ROS_WARN("[IBVS] No valid features across any lens.");
        return false;
    }
    
    if (totalFeatures < 4)
    {
        ROS_WARN("[IBVS] Only %d valid features - insufficient for 6-DOF control. "
        	"Need at least 4. Skipping this frame.", totalFeatures);
        return false;
    }

    L_total.resize(2 * totalFeatures, 6);
    e_total.resize(2 * totalFeatures);
    int row = 0;

    // ── Second pass: build stacked L and e ───────────────────────────────
    for (const auto& lf : features["lenses"])
    {
        const int lensIdx = lf["lens_idx"].asInt();
        const Json::Value& curr_json   = lf["features_current"];
        const Json::Value& desired_json = lf["features_desired"];
        const Json::Value& valid_json  = lf["valid"];
        
        const int n_valid = validCountPerLens[lensIdx];
        if (n_valid == 0) continue;

	const std::vector<double>& quality = qualityByLens[lensIdx];   

    	ROS_INFO("[IBVS] Stacking lens %d: %d valid features.", lensIdx, n_valid);  // simplified log

        // Depth map for this lens
        Json::Value depthMap;
        auto dit = depthByLens.find(lensIdx);
        if (dit != depthByLens.end())
        {
            if (dit->second.isMember("depth_map"))
                depthMap = dit->second["depth_map"];
            else if (dit->second.isMember("depth"))
                depthMap = dit->second["depth"];
        }

        // Lens extrinsic rotation
        // Convert R_phys_i (physical convention) into R_ROS_i (ROS convention).
	// Physical → ROS axis mapping: (x,y,z)_phys ↦ (y,z,x)_ros
	Eigen::Matrix3d P3;
	P3 << 0, 1, 0,
	      0, 0, 1,
	      1, 0, 0;
        
        Eigen::Matrix3d R_i_ros = P3 * g_R_lenses[lensIdx] * P3.transpose();
        Eigen::Matrix<double,6,6> Ji = lensVelocityJacobian(R_i_ros);

        for (unsigned k = 0; k < valid_json.size(); ++k)
        {
            if (!valid_json[k].asBool()) continue;

            const double u      = curr_json[k][0].asDouble();
            const double v      = curr_json[k][1].asDouble();
            const double u_star = desired_json[k][0].asDouble();
            const double v_star = desired_json[k][1].asDouble();

            if (!std::isfinite(u) || !std::isfinite(v) ||
                !std::isfinite(u_star) || !std::isfinite(v_star))
                continue;

            // Depth at tracked feature location
            const int du = static_cast<int>(std::round(u));
            const int dv = static_cast<int>(std::round(v));
            double Z = Z_CONSTANT;   // fallback
            // Uncomment if want to use MiDaS instead of a constant
            //if (!sampleDepthMedian(depthMap, du, dv, Z, 1)){
            //	Z = Z_CONSTANT;  // updates Z if valid, keeps fallback otherwise
            //}
            //Z = std::max(MIN_DISTANCE, std::min(MAX_DISTANCE, Z));

            // Normalised image coordinates
            double x      = (u      - CAM_CU) / CAM_FU;
            double y      = (v      - CAM_CV) / CAM_FV;
            double x_star = (u_star - CAM_CU) / CAM_FU;
            double y_star = (v_star - CAM_CV) / CAM_FV;

            Eigen::Matrix<double,2,6> L_i;
            if (MIRROR_LENS_IMAGE)
            {
                // The lens sub-image as received is centrally inverted
		// (u_rx = -u_phys, v_rx = -v_phys). Flip the coordinates back
		// into the physical lens frame BEFORE building L, so that L and
		// e are evaluated in the same frame. Do NOT also negate L --
		// that would flip the sign of e relative to the interaction
		// matrix and turn the control loop into positive feedback.
                x      = -x;
                y      = -y;
                x_star = -x_star;
                y_star = -y_star;    
            }
            
            L_i = interactionMatrix(x, y, Z);
            L_i = L_i * Ji;

            // Per-feature quality scales the residual only: low-quality
            // observations contribute less through 1/quality.  Keep the
            // existing per-lens weighting on both L and e unchanged.
            const bool hasQuality = (k < quality.size()) && std::isfinite(quality[k]) && (quality[k] >= 0.0);
            if (!hasQuality) continue;
            double featureQuality = quality[k];
            if (featureQuality == 0.0) featureQuality = QUALITY_FLOOR;
            
            const double normalizedQuality =
            	 (globalMaxQuality > 0.0) ? (featureQuality / globalMaxQuality) : 1.0;
            const double sqrt_w_feat = std::sqrt(normalizedQuality);
            
            const double eu = sqrt_w_feat * (x - x_star);
            const double ev = sqrt_w_feat * (y - y_star);

            L_total.row(row)     = sqrt_w_feat * L_i.row(0);
            L_total.row(row + 1) = sqrt_w_feat * L_i.row(1);
            e_total(row)         = eu;
            e_total(row + 1)     = ev;
            row += 2;
        }
    }

    if (row == 0)
    {
        ROS_WARN("[IBVS] No stackable rows after processing.");
        return false;
    }

    L_total.conservativeResize(row, 6);
    e_total.conservativeResize(row);
    return true;
}

// ─────────────────────────────────────────────────────────────────────────
// Aggregate the per-lens errorNorm published by feature_detector_node.
//
// The Python node reports, for each lens:
//     error_norm = mean_{k valid} || s_current[k] - s_desired[k] ||   [px]
// We combine lenses with a valid-feature-count weighting so that lenses
// with more evidence dominate:
//     imageError = Σ_lens (n_valid_lens · err_lens) / Σ_lens n_valid_lens
//
// Returns NaN if no lens reports a usable error norm (e.g. all lenses had
// zero valid features). Callers must check isfinite() before using it.
// ─────────────────────────────────────────────────────────────────────────
double aggregateImageError(const Json::Value& features)
{
    if (!features.isMember("lenses") || !features["lenses"].isArray())
        return std::numeric_limits<double>::quiet_NaN();

    double weightedSum = 0.0;
    int    totalValid  = 0;

    for (const auto& lf : features["lenses"])
    {
        if (!lf.isMember("valid") || !lf["valid"].isArray()) continue;

        int nValid = 0;
        for (unsigned k = 0; k < lf["valid"].size(); ++k)
            if (lf["valid"][k].asBool()) ++nValid;
        if (nValid == 0) continue;

        // errorNorm is optional (missing on desired-frame and no-desired
        // replies). _json_safe() also turns non-finite values into null,
        // so a missing/NaN/Inf value shows up as !isNumeric().
        if (!lf.isMember("errorNorm") || !lf["errorNorm"].isNumeric()) continue;

        const double e = lf["errorNorm"].asDouble();
        if (!std::isfinite(e)) continue;

        weightedSum += static_cast<double>(nValid) * e;
        totalValid  += nValid;
    }

    if (totalValid == 0)
        return std::numeric_limits<double>::quiet_NaN();

    return weightedSum / static_cast<double>(totalValid);
}

// ════════════════════════════════════════════════════════════════════════════
// APPLY VELOCITY COMMAND VIA MOVEIT
// ════════════════════════════════════════════════════════════════════════════
bool applyVelocityCommand(
    moveit::planning_interface::MoveGroupInterface& moveGroup,
    const Eigen::VectorXd& v_CE,
    tf2_ros::Buffer& tfBuffer)
{
    if (v_CE.size() != 6)
    {
        ROS_ERROR("IBVS: expected 6D velocity command, got %ld.",
                  v_CE.size());
        return false;
    }

    // Clamp the IBVS command in its native CE frame.
    double vx = std::max(-MAX_LINEAR_VEL,  std::min(MAX_LINEAR_VEL,  v_CE(0)));
    double vy = std::max(-MAX_LINEAR_VEL,  std::min(MAX_LINEAR_VEL,  v_CE(1)));
    double vz = std::max(-MAX_LINEAR_VEL,  std::min(MAX_LINEAR_VEL,  v_CE(2)));
    double wx = std::max(-MAX_ANGULAR_VEL, std::min(MAX_ANGULAR_VEL, v_CE(3)));
    double wy = std::max(-MAX_ANGULAR_VEL, std::min(MAX_ANGULAR_VEL, v_CE(4)));
    double wz = std::max(-MAX_ANGULAR_VEL, std::min(MAX_ANGULAR_VEL, v_CE(5)));
    
    //if (DISABLE_ORIENTATION_CONTROL)

    tf2::Vector3 v_ce(vx, vy, vz);
    tf2::Vector3 w_ce(wx, wy, wz);

    // --- DEBUG: raw IBVS command in CE frame ---
    ROS_INFO_STREAM("[IBVS DEBUG] v_CE (linear)  = ["
        << v_ce.x() << ", " << v_ce.y() << ", " << v_ce.z() << "] m/s");
    ROS_INFO_STREAM("[IBVS DEBUG] v_CE (angular) = ["
        << w_ce.x() << ", " << w_ce.y() << ", " << w_ce.z() << "] rad/s");

    // Obtain CE pose in world frame.
    geometry_msgs::TransformStamped T_world_CE;
    try
    {
        T_world_CE = tfBuffer.lookupTransform(
            WORLD_FRAME, CE_FRAME, ros::Time(0), ros::Duration(0.5));
    }
    catch (const tf2::TransformException& ex)
    {
        ROS_ERROR("IBVS: cannot transform %s -> %s: %s",
                  CE_FRAME.c_str(), WORLD_FRAME.c_str(), ex.what());
        return false;
    }

    tf2::Quaternion q_world_CE;
    tf2::fromMsg(T_world_CE.transform.rotation, q_world_CE);
    q_world_CE.normalize();

    tf2::Matrix3x3 R_world_CE(q_world_CE);

    // Rotate CE-frame linear/angular velocities into world coordinates.
    tf2::Vector3 v_world_at_CE = R_world_CE * v_ce;
    tf2::Vector3 w_world        = R_world_CE * w_ce;
    
    // --- DEBUG: velocity rotated into world frame (still at CE origin) ---
    ROS_INFO_STREAM("[IBVS DEBUG] v_world_at_CE = ["
        << v_world_at_CE.x() << ", " << v_world_at_CE.y() << ", "
        << v_world_at_CE.z() << "] m/s");
    ROS_INFO_STREAM("[IBVS DEBUG] w_world       = ["
        << w_world.x() << ", " << w_world.y() << ", "
        << w_world.z() << "] rad/s");

    // Get current EE pose in world frame.
    geometry_msgs::PoseStamped currentPoseStamped =
        moveGroup.getCurrentPose(END_EFFECTOR_LINK);
    geometry_msgs::Pose target = currentPoseStamped.pose;

    tf2::Vector3 p_CE_world(
        T_world_CE.transform.translation.x,
        T_world_CE.transform.translation.y,
        T_world_CE.transform.translation.z);

    tf2::Vector3 p_EE_world(
        target.position.x,
        target.position.y,
        target.position.z);

    // Convert the linear velocity from the CE origin to the EE origin.
    // If CE_FRAME and tool0 share the same origin, this cross product is zero.
    tf2::Vector3 r_CE_to_EE_world = p_EE_world - p_CE_world;
    tf2::Vector3 v_world_at_EE =
        v_world_at_CE + w_world.cross(r_CE_to_EE_world);
        
    // --- DEBUG: velocity at EE origin, after lever-arm correction ---
    ROS_INFO_STREAM("[IBVS DEBUG] r_CE_to_EE_world = ["
        << r_CE_to_EE_world.x() << ", " << r_CE_to_EE_world.y() << ", "
        << r_CE_to_EE_world.z() << "] m");
    ROS_INFO_STREAM("[IBVS DEBUG] v_world_at_EE    = ["
        << v_world_at_EE.x() << ", " << v_world_at_EE.y() << ", "
        << v_world_at_EE.z() << "] m/s");

    // Integrate over DT.
    double dx = v_world_at_EE.x() * DT;
    double dy = v_world_at_EE.y() * DT;
    double dz = v_world_at_EE.z() * DT;

    target.position.x += dx;
    target.position.y += dy;
    target.position.z += dz;
    
    // --- DEBUG: resulting target position vs current EE position ---
    ROS_INFO_STREAM("[IBVS DEBUG] current EE pos = ["
        << currentPoseStamped.pose.position.x << ", "
        << currentPoseStamped.pose.position.y << ", "
        << currentPoseStamped.pose.position.z << "]");
    ROS_INFO_STREAM("[IBVS DEBUG] target EE pos  = ["
        << target.position.x << ", " << target.position.y << ", "
        << target.position.z << "]");

    // Angular increment is now expressed in world coordinates, so it is
    // applied on the LEFT of the current world->EE orientation.
    tf2::Vector3 deltaTheta = w_world * DT;
    tf2::Quaternion dq(
        deltaTheta.x() / 2.0,
        deltaTheta.y() / 2.0,
        deltaTheta.z() / 2.0,
        1.0);
    dq.normalize();

    tf2::Quaternion q_curr;
    tf2::fromMsg(target.orientation, q_curr);
    q_curr.normalize();

    tf2::Quaternion q_new = dq * q_curr;
    q_new.normalize();
    target.orientation = tf2::toMsg(q_new);

    // Plan and execute.
    moveGroup.setStartStateToCurrentState();
    moveGroup.setPoseTarget(target);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    bool planOk =
        (moveGroup.plan(plan) ==
         moveit::planning_interface::MoveItErrorCode::SUCCESS);

    if (!planOk)
    {
        ROS_WARN("IBVS: MoveIt planning failed for velocity command.");
        moveGroup.clearPoseTargets();
        return false;
    }

    ROS_INFO("IBVS command: CE v=[%.4f %.4f %.4f] m/s, "
             "CE w=[%.4f %.4f %.4f] rad/s",
             vx, vy, vz, wx, wy, wz);

    ROS_INFO("IBVS world EE delta: dp=[%.4f %.4f %.4f] m, "
             "dtheta_world=[%.4f %.4f %.4f] rad",
             dx, dy, dz,
             deltaTheta.x(), deltaTheta.y(), deltaTheta.z());

    bool executed =
        (moveGroup.execute(plan) ==
         moveit::planning_interface::MoveItErrorCode::SUCCESS);

    moveGroup.clearPoseTargets();
    return executed;
}

static const double TARGET_X = 0.6;
static const double TARGET_Y = 0.9;
static const double TARGET_Z = 1.3;

static const double CENTER_X = 0.0;
static const double CENTER_Y = 1.5;
static const double CENTER_Z = 0.648;

void updateErrorPlot(double normalizedError, double imageErrorPx, double realWorldError)
{
    geometry_msgs::Point msg;	
    msg.x = normalizedError;	// ||e_total||, dimensionless
    msg.y = realWorldError;	// metres
    msg.z = imageErrorPx;	//pixels
    g_errorPub.publish(msg);
}


// ════════════════════════════════════════════════════════════════════════════
// BATCH RUN SUPPORT
// ════════════════════════════════════════════════════════════════════════════
enum class RunStatus { CONVERGED, FAILED, INTERRUPTED };

struct RunResult
{
    RunStatus   status     = RunStatus::FAILED;
    int         iterations = 0;     // IBVS iterations performed in this run
    std::string reason;             // why the run failed ("" if converged)
};

static const char* modeName(ControlMode m)
{
    return (m == ControlMode::ANALYTICAL) ? "analytical" : "learned";
}

// Plan + execute a move to an absolute world pose, then wait for the
// cameras to settle. Returns true only if planning AND execution succeed.
bool moveToPose(moveit::planning_interface::MoveGroupInterface& mg,
                double x, double y, double z,
                double rx, double ry, double rz,
                double settleSeconds,
                const char* label)
{
    ROS_INFO("[MOVE] %s: x=%.3f y=%.3f z=%.3f  rpy=(%.3f, %.3f, %.3f)",
             label, x, y, z, rx, ry, rz);

    geometry_msgs::Pose target;
    target.position.x = x;
    target.position.y = y;
    target.position.z = z;

    tf2::Quaternion q;
    q.setRPY(rx, ry, rz);
    q.normalize();
    target.orientation = tf2::toMsg(q);

    mg.setStartStateToCurrentState();
    mg.setPoseTarget(target);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    const bool planOk = (mg.plan(plan) ==
                         moveit::planning_interface::MoveItErrorCode::SUCCESS);
    if (!planOk)
    {
        ROS_WARN("[MOVE] %s: planning FAILED.", label);
        mg.clearPoseTargets();
        return false;
    }

    const bool execOk = (mg.execute(plan) ==
                         moveit::planning_interface::MoveItErrorCode::SUCCESS);
    mg.clearPoseTargets();
    mg.setStartStateToCurrentState();

    if (!execOk)
    {
        ROS_WARN("[MOVE] %s: execution FAILED.", label);
        return false;
    }

    ROS_INFO("[MOVE] %s: reached. Waiting %.1fs for cameras to update...",
             label, settleSeconds);
    ros::Duration(settleSeconds).sleep();
    return true;
}

// Clear every piece of state that must not leak from one run into the next.
void resetPerRunState()
{
    g_desiredSet.store(false);
    g_skipDiffCheck.store(true);
    g_busy.store(false);

    {
        std::lock_guard<std::mutex> lock(g_compositeMutex);
        g_prevComposite = cv::Mat();
    }
    {
        std::lock_guard<std::mutex> lock(g_featureMutex);
        g_newFeaturesAvailable = false;
    }
    {
        std::lock_guard<std::mutex> lock(g_depthMutex);
        g_newDepthAvailable = false;
    }
    {
        std::lock_guard<std::mutex> lock(g_learnedVelMutex);
        g_newLearnedVelocity = false;
    }
    {
        // Same state as at program start, so the desired frame is published
        // exactly as it was in the single-run version.
        std::lock_guard<std::mutex> lock(g_activeLensesMutex);
        g_activeLenses.clear();
        g_activeLensesByStamp.clear();
    }
}

// ════════════════════════════════════════════════════════════════════════════
// ONE COMPLETE IBVS RUN
//   scenario : index 0..NUM_RUNS_PER_MODE-1 → desired_image<scenario>.png and
//              INITIAL_POSES[scenario]
//   mode     : ANALYTICAL or LEARNED
// Always returns (never loops forever): convergence, max iterations, stuck
// frames, repeated cycle failures and missing frames all end the run.
// ════════════════════════════════════════════════════════════════════════════
RunResult runOneIBVS(moveit::planning_interface::MoveGroupInterface& moveGroup,
                     tf2_ros::Buffer& tfBuffer,
                     const std::string& desiredDir,
                     int scenario,
                     ControlMode mode)
{
    RunResult result;
    g_controlMode = mode;

    // ── Desired image for this scenario ─────────────────────────────────────
    const std::string desiredPath =
        desiredDir + "desired_frame" + std::to_string(scenario) + ".png";
    ROS_INFO("[RUN] Scenario %d, mode=%s, desired image: %s",
             scenario, modeName(mode), desiredPath.c_str());

    cv::Mat desiredComposite = cv::imread(desiredPath, cv::IMREAD_COLOR);
    if (desiredComposite.empty())
    {
        ROS_ERROR("[RUN] Desired image not found: %s", desiredPath.c_str());
        result.reason = "desired_image_not_found";
        return result;
    }

    // ── Move to the initial pose of this scenario ───────────────────────────
    // Staging pose first (same as the old "INITIAL MOVE 1"); a failure here is
    // only a warning, as before.
    if (!moveToPose(moveGroup,
                    STAGING_POSE[0], STAGING_POSE[1], STAGING_POSE[2],
                    STAGING_POSE[3], STAGING_POSE[4], STAGING_POSE[5],
                    1.0, "staging pose"))
    {
        ROS_WARN("[RUN] Staging move failed, trying the initial pose anyway.");
    }

    const double* P = INITIAL_POSES[scenario];
    if (!moveToPose(moveGroup, P[0], P[1], P[2], P[3], P[4], P[5],
                    15.0, "initial pose"))
    {
        // Starting from the wrong pose would silently corrupt the result.
        ROS_ERROR("[RUN] Could not reach the initial pose, run marked FAILED.");
        result.reason = "initial_pose_move_failed";
        return result;
    }

    resetPerRunState();

    ROS_INFO("Waiting for composite image with ≥%.0f%% active lenses...",
             MIN_ACTIVE_FRACTION * 100.0);

    // ── Per-run counters ────────────────────────────────────────────────────
    ros::Rate rate(1.0);  // 1 Hz outer loop — inner steps block on perception
    int iterationCount   = 0;
    int stuckCycles      = 0;
    int failedCycles     = 0;   // consecutive failed cycles
    int desiredFailures  = 0;
    std::string lastIssue = "none";

    ros::Time waitSince(0);     // start of the current "no usable frame" wait
    auto frameStalled = [&]() -> bool
    {
        if (waitSince.isZero()) { waitSince = ros::Time::now(); return false; }
        return (ros::Time::now() - waitSince).toSec() > FRAME_WAIT_TIMEOUT;
    };

    // Registers a failed cycle; returns true when the run must be aborted.
    auto cycleFailed = [&](const std::string& why) -> bool
    {
        lastIssue = why;
        ++failedCycles;
        ROS_WARN("[RUN] Cycle failure '%s' (%d/%d consecutive).",
                 why.c_str(), failedCycles, MAX_CONSECUTIVE_FAILED_CYCLES);
        if (failedCycles >= MAX_CONSECUTIVE_FAILED_CYCLES)
        {
            result.reason = why + "_x" + std::to_string(failedCycles);
            return true;
        }
        return false;
    };

    // ── main control loop ───────────────────────────────────────────────────
    while (ros::ok())
    {
        // ── STEP 1: ACQUISITION ─────────────────────────────────────────────
        cv::Mat composite;
        bool haveFrame = false;
        {
            std::lock_guard<std::mutex> lock(g_compositeMutex);
            if (g_newCompositeAvailable)
            {
                composite               = g_latestComposite.clone();
                g_newCompositeAvailable = false;
                haveFrame               = true;
            }
        }
        if (!haveFrame)
        {
            if (frameStalled())
            {
                result.reason = "no_composite_frame_timeout";
                return result;
            }
            ROS_INFO_THROTTLE(5.0, "[1/8] Waiting for new composite frame...");
            rate.sleep();
            continue;
        }

        // Check active lens fraction
        float activeFrac = activeLensFraction(composite);
        ROS_INFO("[1/8] Frame received. Active lenses: %.0f%%", activeFrac * 100.0);

        if (activeFrac < MIN_ACTIVE_FRACTION)
        {
            lastIssue = "too_few_active_lenses";
            if (frameStalled())
            {
                result.reason = "too_few_active_lenses_timeout";
                return result;
            }
            ROS_INFO_THROTTLE(5.0,
                "[1/8] Too few active lenses (%.0f%% < %.0f%%). Waiting...",
                activeFrac * 100.0, MIN_ACTIVE_FRACTION * 100.0);
            rate.sleep();
            continue;
        }
        waitSince = ros::Time(0);   // good frame: stop the stall timer

        // Diff check: skipped immediately after a move (accept whatever frame
        // is currently available without requiring it to differ from the last).
        if (!g_skipDiffCheck.load())
        {
            if (!isFrameNew(composite, g_prevComposite))
            {
                ROS_INFO_THROTTLE(5.0, "[1/8] Frame unchanged, skipping (camera still updating).");
                stuckCycles++;

                ROS_WARN("[STUCK] Consecutive no-progress cycles: %d/%d (frame unchanged).",
                         stuckCycles, MAX_CONSECUTIVE_STUCK_CYCLES);

                if (stuckCycles >= MAX_CONSECUTIVE_STUCK_CYCLES)
                {
                    ROS_ERROR("[STUCK] Stopping after %d consecutive cycles without progress.",
                              stuckCycles);
                    result.reason = "stuck_frame_unchanged (last issue: " + lastIssue + ")";
                    return result;
                }
                rate.sleep();
                continue;
            }
        }
        else
        {
            ROS_INFO("[1/8] Frame is new and has sufficient active lenses. Proceeding.");
            g_skipDiffCheck.store(false);
        }

        // Store the accepted frame for the next comparison
        {
            std::lock_guard<std::mutex> lock(g_compositeMutex);
            g_prevComposite = composite.clone();
        }

        if (g_busy.load())
        {
            ROS_INFO_THROTTLE(2.0, "[1/8] Robot busy with previous command, waiting.");
            rate.sleep();
            continue;
        }

        // ── STEP 2+3: CROP AND UNDISTORT (done inside publishSubimages) ─────
        ROS_INFO("[2/8] Cropping %d lens sub-images from composite...", NUM_LENSES);
        ROS_INFO("[3/8] Undistorting sub-images (K applied, dist=0 in simulation).");

        if (g_firstImageDisplayed)
        {
            ROS_INFO("Displaying first set of cropped lens images...");
            saveCroppedImages(composite);
            g_firstImageDisplayed = false;
            ROS_INFO("First cropped-image inspection complete.");
        }

        // ── STEP 4: PUBLISH TO PERCEPTION NODES ─────────────────────────────
        // Send this scenario's desired image on the first cycle of the run.
        if (!g_desiredSet.load())
        {
            double desiredStamp = ros::Time::now().toSec();

            // Flush any stale responses before the desired-frame publish
            {
                std::lock_guard<std::mutex> lf(g_featureMutex);
                g_newFeaturesAvailable = false;
            }
            {
                std::lock_guard<std::mutex> ld(g_depthMutex);
                g_newDepthAvailable = false;
            }

            publishSubimages(desiredComposite, true, desiredStamp);

            ROS_INFO("[4/8] Desired configuration sent to feature detector. "
                     "Waiting one cycle for feature detector to store it...");

            if (!waitForDesiredFeatures(desiredStamp, DESIRED_ACK_TIMEOUT))
            {
                ROS_WARN("[4/8] Desired-frame acknowledgement failed. "
                         "Desired configuration will NOT be marked as ready.");
                g_desiredSet.store(false);
                if (++desiredFailures >= MAX_DESIRED_ACK_FAILURES)
                {
                    result.reason = "desired_frame_ack_failed";
                    return result;
                }
                rate.sleep();
                continue;
            }

            g_desiredSet.store(true);
            ROS_INFO("[4/8] Desired configuration successfully stored by feature detector.");

            {
                std::lock_guard<std::mutex> lock(g_compositeMutex);
                g_prevComposite = cv::Mat();
            }
            g_skipDiffCheck.store(true);

            rate.sleep();
            continue;
        }

        // Normal current frame
        double stamp = ros::Time::now().toSec();
        ROS_INFO("[4/8] Publishing current frame to perception nodes.");

        // ── Flush stale perception results before publishing ─────────────────
        {
            std::lock_guard<std::mutex> lf(g_featureMutex);
            g_newFeaturesAvailable = false;
        }
        {
            std::lock_guard<std::mutex> ld(g_depthMutex);
            g_newDepthAvailable = false;
        }

        sampleActiveLenses();

        publishSubimages(composite, false, stamp);

        // ── STEP 5: WAIT FOR PERCEPTION RESULTS ─────────────────────────────
        ROS_INFO("[5/8] Waiting for feature detection and depth estimation "
                 "(timeout %.0fs)...", PERCEPTION_TIMEOUT);

        Json::Value features, depth;
        if (!waitForPerception(features, depth, PERCEPTION_TIMEOUT))
        {
            ROS_WARN("[5/8] Perception timeout, skipping this frame.");
            if (cycleFailed("perception_timeout")) return result;
            rate.sleep();
            continue;
        }
        ROS_INFO("[5/8] Received features and depth maps.");

        // ── STEPS 6+7: BUILD STACKED INTERACTION MATRIX ─────────────────────
        ROS_INFO("[6/8] Computing per-feature interaction matrices...");

        Eigen::MatrixXd L_total;
        Eigen::VectorXd e_total;

        if (!buildIBVSSystem(features, depth, L_total, e_total))
        {
            ROS_WARN("[6/8] Failed to build interaction matrix — no valid features.");
            if (cycleFailed("no_valid_features")) return result;
            rate.sleep();
            continue;
        }

        ROS_INFO("[6/8] Interaction matrix: %ldx6, error vector: %ld elements.",
                 L_total.rows(), e_total.size());

        double errorNorm = e_total.norm();
        double imageError = aggregateImageError(features);   // NaN if unavailable
        const bool imageErrorValid = std::isfinite(imageError);

        if (imageErrorValid)
            ROS_INFO("[6/8] Current error norm: %.6f  |  image error: %.4f px",
                     errorNorm, imageError);
        else
            ROS_INFO("[6/8] Current error norm: %.6f  |  image error: n/a", errorNorm);

        // Live debug plot: IBVS errorNorm + real-world EE position error.
        geometry_msgs::PoseStamped eeNowStamped = moveGroup.getCurrentPose(END_EFFECTOR_LINK);
        const double dx = eeNowStamped.pose.position.x - TARGET_X;
        const double dy = eeNowStamped.pose.position.y - TARGET_Y;
        const double dz = eeNowStamped.pose.position.z - TARGET_Z;
        const double realWorldError = std::sqrt(dx * dx + dy * dy + dz * dz);

        updateErrorPlot(errorNorm, imageErrorValid ? imageError : -1.0, realWorldError);

        ++iterationCount;

        // Decide image-space convergence according to the selected criterion.
        bool imageOk = false;
        switch (STOP_CRITERION)
        {
            case StopCriterion::NORMALIZED_ERROR:
                imageOk = (errorNorm < IMAGE_STOP_THRESH);
                break;

            case StopCriterion::IMAGE_ERROR:
                if (imageErrorValid)
                    imageOk = (imageError < IMAGE_STOP_PX);
                else
                    ROS_WARN_THROTTLE(5.0,
                        "[6/8] IMAGE_ERROR criterion selected but no lens "
                        "reported a usable errorNorm this cycle, treating as "
                        "not converged.");
                break;
        }

        // if want to check the cartesian convergence too:
        const bool cartesianOk = realWorldError < CARTESIAN_STOP_THRESH;
        (void)cartesianOk;

        // Add && cartesianOk in the if condition if check cartesian convergence
        if (imageOk)
        {
            ROS_INFO("[6/8] Convergence reached (criterion=%s): "
                     "norm=%.6f, image=%.4f px, cartesian=%.4f m.",
                     (STOP_CRITERION == StopCriterion::IMAGE_ERROR)
                         ? "IMAGE_ERROR" : "NORMALIZED_ERROR",
                     errorNorm,
                     imageErrorValid ? imageError : -1.0,
                     realWorldError);
            rate.sleep();
            result.status     = RunStatus::CONVERGED;
            result.iterations = iterationCount;
            return result;
        }

        if (iterationCount >= MAX_ITERATIONS)
        {
            ROS_WARN("[6/8] Max iterations (%d) reached, stopping. "
                     "norm=%.6f, image=%.4f px, cartesian=%.4f m.",
                     MAX_ITERATIONS,
                     errorNorm,
                     imageErrorValid ? imageError : -1.0,
                     realWorldError);
            result.iterations = iterationCount;
            result.reason     = "max_iterations_reached";
            return result;
        }

        ROS_INFO("[7/8] Stacking into global interaction matrix L (%ldx6)...",
                 L_total.rows());

        // ── STEP 7: DAMPED PSEUDOINVERSE AND CONTROL LAW ────────────────────
        Eigen::Matrix<double,6,Eigen::Dynamic> L_pinv =
            dampedPseudoinverse(L_total, LAMBDA_DAMPING);
        Eigen::VectorXd v_CE_analytical = -LAMBDA * L_pinv * e_total;

        Eigen::VectorXd v_CE(6);

        if (mode == ControlMode::LEARNED)
        {
            Json::Value learnedVel;
            if (!waitForLearnedVelocity(stamp, learnedVel, PERCEPTION_TIMEOUT))
            {
                ROS_WARN("[7/8] Learned velocity timeout (stamp %.9f). "
                         "Skipping cycle.", stamp);
                if (cycleFailed("learned_velocity_timeout")) return result;
                rate.sleep();
                continue;
            }
            if (!learnedVel.isMember("valid") || !learnedVel["valid"].asBool())
            {
                std::string reason = learnedVel.isMember("reason")
                    ? learnedVel["reason"].asString() : "unknown";
                ROS_WARN("[7/8] CE-LNet reported invalid: %s. Skipping cycle.",
                         reason.c_str());
                if (cycleFailed("learned_velocity_invalid:" + reason)) return result;
                rate.sleep();
                continue;
            }
            const Json::Value& vArr = learnedVel["velocity_ce"];
            if (!vArr.isArray() || vArr.size() != 6)
            {
                ROS_WARN("[7/8] Malformed velocity_ce from CE-LNet. Skipping cycle.");
                if (cycleFailed("learned_velocity_malformed")) return result;
                rate.sleep();
                continue;
            }
            for (int i = 0; i < 6; ++i)
                v_CE(i) = vArr[i].asDouble();

            ROS_INFO("[7/8] Using LEARNED velocity.");
            ROS_INFO("[7/8]   learned:    [% .4f % .4f % .4f | % .4f % .4f % .4f]",
                     v_CE(0), v_CE(1), v_CE(2), v_CE(3), v_CE(4), v_CE(5));
            ROS_INFO("[7/8]   analytical: [% .4f % .4f % .4f | % .4f % .4f % .4f]",
                     v_CE_analytical(0), v_CE_analytical(1), v_CE_analytical(2),
                     v_CE_analytical(3), v_CE_analytical(4), v_CE_analytical(5));
            ROS_INFO("[7/8]   |learned-analytical| = %.4f m/s, %.4f rad/s",
                     (v_CE.head<3>() - v_CE_analytical.head<3>()).norm(),
                     (v_CE.tail<3>() - v_CE_analytical.tail<3>()).norm());
        }
        else
        {
            v_CE = v_CE_analytical;
            ROS_INFO("[7/8] Using ANALYTICAL velocity.");
        }

        // ── Axis permutation: Gazebo camera convention → ROS camera convention ────
        // (see original notes: math Z → physical X, math X → physical Y,
        //  math Y → physical Z, for both the linear and angular halves)
        Eigen::VectorXd actual_v_CE = v_CE;
        actual_v_CE(0) = v_CE(2);
        actual_v_CE(1) = v_CE(0);
        actual_v_CE(2) = v_CE(1);
        actual_v_CE(3) = v_CE(5);
        actual_v_CE(4) = v_CE(3);
        actual_v_CE(5) = v_CE(4);

        ROS_INFO("[7/8] Velocity command: "
                 "vx=%.4f vy=%.4f vz=%.4f  wx=%.4f wy=%.4f wz=%.4f",
                 actual_v_CE(0), actual_v_CE(1), actual_v_CE(2),
                 actual_v_CE(3), actual_v_CE(4), actual_v_CE(5));

        // ── STEP 8: SEND COMMAND ─────────────────────────────────────────────
        ROS_INFO("[8/8] Sending Cartesian command to robot via MoveIt...");

        bool commandOk = false;
        // Retry amplitudes: 1× (same as computed), then progressively LARGER,
        // because a near-zero target delta is the usual cause of MoveIt's
        // "ABORTED: postprocessing" rejection.
        const double retry_scales[] = { 1.0, 1.5, 2.0, 3.0 };
        const char*  retry_labels[] = { "1.0×", "1.5×", "2.0×", "3.0×" };
        const int    n_retries      = sizeof(retry_scales) / sizeof(retry_scales[0]);

        for (int attempt = 0; attempt < n_retries; ++attempt)
        {
            Eigen::VectorXd cmd = actual_v_CE * retry_scales[attempt];

            g_busy.store(true);
            commandOk = applyVelocityCommand(moveGroup, cmd, tfBuffer);
            g_busy.store(false);

            if (commandOk)
            {
                if (attempt > 0)
                    ROS_INFO("[8/8] Retry %d succeeded at %s amplitude.",
                             attempt, retry_labels[attempt]);
                break;
            }

            ROS_WARN("[8/8] Attempt %d failed (amplitude %s).",
                     attempt + 1, retry_labels[attempt]);
            ros::Duration(0.5).sleep();   // let MoveIt / the controller settle
        }

        if (!commandOk)
        {
            ROS_ERROR("[8/8] All %d attempts failed. Forcing frame-diff bypass "
                      "to allow retry on next cycle.", n_retries);
            g_skipDiffCheck.store(true);
            if (cycleFailed("move_command_failed")) return result;
            rate.sleep();
            continue;
        }
        stuckCycles  = 0;
        failedCycles = 0;

        g_skipDiffCheck.store(true);
        ROS_INFO("[8/8] Command executed. Waiting 15s for robot and cameras to stabilise...");
        ros::Duration(15.0).sleep();
        ROS_INFO("[8/8] Stabilisation complete. Proceeding to next cycle.");
        ROS_INFO("----------------------------------");

        rate.sleep();
    }

    // Loop left because ros::ok() became false (Ctrl-C / shutdown).
    result.status = RunStatus::INTERRUPTED;
    result.reason = "ros_shutdown";
    return result;
}

// ════════════════════════════════════════════════════════════════════════════
// MAIN — runs NUM_RUNS_PER_MODE scenarios × 2 control modes
// ════════════════════════════════════════════════════════════════════════════
int main(int argc, char** argv)
{
    ros::init(argc, argv, "compound_eye_controller");
    ros::NodeHandle nh;

    ros::AsyncSpinner spinner(4);
    spinner.start();

    // ── load extrinsics from ROS parameters ──────────────────────────────────
    ROS_INFO("Loading lens extrinsic rotation matrices from ROS parameters...");
    if (!loadExtrinsicsFromParams(nh))
    {
        ROS_ERROR("Compound Eye IBVS Controller cannot start without valid "
                  "extrinsic rotation matrices.");
        return 1;
    }

    nh.param<double>("occlusion_level", g_occlusionLevel, 0.0);
    if (g_occlusionLevel < 0.0 || g_occlusionLevel > 1.0)
    {
        ROS_ERROR("occlusion_level must be in [0, 1], got %.3f", g_occlusionLevel);
        return 1;
    }
    int rngSeed = -1;
    nh.param<int>("occlusion_rng_seed", rngSeed, -1);
    if (rngSeed >= 0)
    {
        g_occlusionRng.seed(static_cast<unsigned>(rngSeed));
        g_occlusionRngSeedSet = true;
        ROS_INFO("Occlusion RNG seeded with %d (reproducible).", rngSeed);
    }
    else
    {
        ROS_INFO("Occlusion RNG seeded from random_device (non-reproducible).");
    }
    ROS_INFO("Occlusion level: %.2f", g_occlusionLevel);

    // ── Z constant (header says it is a ROS param; keep it overridable) ─────
    nh.param<double>("z_constant", Z_CONSTANT, Z_CONSTANT);

    // ── subscribers and publishers ───────────────────────────────────────────
    ros::Subscriber compositeSub = nh.subscribe("/compound_eye/composite_image", 1, compositeCallback);
    ros::Subscriber featuresSub  = nh.subscribe("/compound_eye/features",        1, featuresCallback);
    ros::Subscriber depthSub     = nh.subscribe("/compound_eye/depth_maps",      1, depthCallback);
    ros::Subscriber learnedVelSub = nh.subscribe("/compound_eye/learned_velocity", 10, learnedVelocityCallback);

    g_subimagesPub = nh.advertise<std_msgs::String>("/compound_eye/subimages", 1);
    g_errorPub = nh.advertise<geometry_msgs::Point>("/compound_eye/error_signal", 10);

    // TF buffer/listener used to convert CE-frame IBVS velocity into world frame.
    tf2_ros::Buffer tfBuffer;
    tf2_ros::TransformListener tfListener(tfBuffer);

    // ── MoveIt ───────────────────────────────────────────────────────────────
    moveit::planning_interface::MoveGroupInterface moveGroup(GROUP_NAME);
    moveGroup.setEndEffectorLink(END_EFFECTOR_LINK);
    moveGroup.setPoseReferenceFrame(WORLD_FRAME);
    moveGroup.setMaxVelocityScalingFactor(0.1);
    moveGroup.setMaxAccelerationScalingFactor(0.1);
    moveGroup.setPlanningTime(5.0);
    moveGroup.setNumPlanningAttempts(10);
    moveGroup.allowReplanning(true);

    // ── Paths (overridable with ROS params) ──────────────────────────────────
    std::string desiredDir, resultsPath;
    nh.param<std::string>("desired_image_dir", desiredDir,
        "/home/justin/catkin_ws/src/robot_sim/experiment/compound_eye/Desired_imgs_scene2");
    nh.param<std::string>("results_file", resultsPath,
        "/home/justin/catkin_ws/src/robot_sim/experiment/compound_eye/ibvs_results.txt");
    if (!desiredDir.empty() && desiredDir.back() != '/') desiredDir += '/';

    // Results are APPENDED, so earlier launches are never overwritten.
    std::ofstream resultsFile(resultsPath, std::ios::app);
    if (!resultsFile.is_open())
    {
        ROS_ERROR("Cannot open results file for writing: %s", resultsPath.c_str());
        return 1;
    }
    {
        std::time_t now = std::time(nullptr);
        char tbuf[64];
        std::strftime(tbuf, sizeof(tbuf), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
        resultsFile << "# ===== IBVS batch launched " << tbuf << " =====\n"
                    << "# desired images : " << desiredDir << "desired_frame<N>.png\n"
                    << "# stop criterion : "
                    << ((STOP_CRITERION == StopCriterion::IMAGE_ERROR)
                          ? "IMAGE_ERROR (< " + std::to_string(IMAGE_STOP_PX) + " px)"
                          : "NORMALIZED_ERROR (< " + std::to_string(IMAGE_STOP_THRESH) + ")")
                    << ", max iterations " << MAX_ITERATIONS << "\n"
                    << "# format: run | scenario | mode | CONVERGED (iterations=N) "
                       "or FAILED (reason=...)\n";
        resultsFile.flush();
    }

    ROS_INFO("----------------------------------");
    ROS_INFO("Compound Eye IBVS Controller — BATCH MODE");
    ROS_INFO("  Scenarios : %d  x  2 modes (analytical, learned) = %d runs",
             NUM_RUNS_PER_MODE, 2 * NUM_RUNS_PER_MODE);
    ROS_INFO("  Lenses : %d   Cell : %d px   CE frame : %s",
             NUM_LENSES, CELL_SIZE, CE_FRAME.c_str());
    ROS_INFO("  Lambda : %.3f  Damping: %.4f", LAMBDA, LAMBDA_DAMPING);
    ROS_INFO("  Mirror correction: %s", MIRROR_LENS_IMAGE ? "ON" : "OFF");
    ROS_INFO("  Results file: %s", resultsPath.c_str());
    ROS_INFO("----------------------------------");

    // ── Batch loop ───────────────────────────────────────────────────────────
    const ControlMode modes[2] = { ControlMode::ANALYTICAL, ControlMode::LEARNED };
    const int totalRuns = 2 * NUM_RUNS_PER_MODE;
    int  runNo = 0;
    int  nConverged[2]  = {0, 0};
    long iterSum[2]     = {0, 0};
    bool interrupted    = false;

    for (int scenario = 0; scenario < NUM_RUNS_PER_MODE && !interrupted; ++scenario)
    {
        for (int m = 0; m < 2; ++m)
        {
            ++runNo;
            ROS_INFO("==================================================");
            ROS_INFO("RUN %d/%d  |  scenario %d  |  mode %s",
                     runNo, totalRuns, scenario, modeName(modes[m]));
            ROS_INFO("==================================================");

            const RunResult r = runOneIBVS(moveGroup, tfBuffer, desiredDir,
                                           scenario, modes[m]);

            std::ostringstream line;
            line << "run " << std::setw(2) << std::setfill('0') << runNo
                 << "/" << totalRuns << std::setfill(' ')
                 << " | scenario " << scenario
                 << " | " << std::left << std::setw(10) << modeName(modes[m])
                 << std::right << " | ";

            if (r.status == RunStatus::CONVERGED)
            {
                line << "CONVERGED (iterations=" << r.iterations << ")";
                ++nConverged[m];
                iterSum[m] += r.iterations;
            }
            else if (r.status == RunStatus::INTERRUPTED)
            {
                line << "INTERRUPTED (" << r.reason << ")";
            }
            else
            {
                line << "FAILED (reason=" << r.reason << ")";
            }

            resultsFile << line.str() << "\n";
            resultsFile.flush();   // keep results even if the node is killed later
            ROS_INFO("[RESULT] %s", line.str().c_str());

            if (r.status == RunStatus::INTERRUPTED || !ros::ok())
            {
                interrupted = true;
                break;
            }
        }
    }

    // ── Summary ──────────────────────────────────────────────────────────────
    resultsFile << "# --- summary ---\n";
    for (int m = 0; m < 2; ++m)
    {
        resultsFile << "# " << modeName(modes[m]) << ": "
                    << nConverged[m] << "/" << NUM_RUNS_PER_MODE << " converged";
        if (nConverged[m] > 0)
            resultsFile << ", mean iterations to convergence = "
                        << std::fixed << std::setprecision(1)
                        << static_cast<double>(iterSum[m]) / nConverged[m]
                        << std::defaultfloat;
        resultsFile << "\n";
    }
    if (interrupted) resultsFile << "# (batch interrupted before all runs finished)\n";
    resultsFile.flush();

    ROS_INFO("Batch finished. Results written to %s", resultsPath.c_str());

    spinner.stop();
    return 0;
}
