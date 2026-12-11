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
static const double IMAGE_STOP_PX     = 1;    // pixels; aggregated across lenses

static const int MAX_ITERATIONS    = 250;	// hard cap per session
static const int MAX_CONSECUTIVE_STUCK_CYCLES = 3;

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

void updateErrorPlot(double normalizedError, double imageErrorPx, double realWorldError)
{
    geometry_msgs::Point msg;	
    msg.x = normalizedError;	// ||e_total||, dimensionless
    msg.y = realWorldError;	// metres
    msg.z = imageErrorPx;	//pixels
    g_errorPub.publish(msg);
}

// ════════════════════════════════════════════════════════════════════════════
// MAIN
// ════════════════════════════════════════════════════════════════════════════
int main(int argc, char** argv)
{
    ros::init(argc, argv, "compound_eye_controller");
    ros::NodeHandle nh;
    
    static int g_iterationCount = 0;
    
    static int g_consecutiveStuckCycles = 0;

    ros::AsyncSpinner spinner(4);
    spinner.start();

    // ── load extrinsics from ROS parameters ──────────────────────────────────
    // publish_extrinsics_node.py must be running before this node starts.
    // It reads compound_eye_extrinsics.npz and publishes the rotation matrices.
    ROS_INFO("Loading lens extrinsic rotation matrices from ROS parameters...");
    if (!loadExtrinsicsFromParams(nh))
    {
        ROS_ERROR("Compound Eye IBVS Controller cannot start without valid "
                  "extrinsic rotation matrices.");
        return 1;
    }
    
    std::string modeStr;
    nh.param<std::string>("control_mode", modeStr, "learned");
    if (modeStr == "analytical")
    	g_controlMode = ControlMode::ANALYTICAL;
    else if (modeStr == "learned")
    	g_controlMode = ControlMode::LEARNED;
    else
    {
    	ROS_ERROR("Invalid control_mode '%s' (must be 'analytical' or 'learned').", modeStr.c_str());
    	return 1;
    }
    ROS_INFO("Control mode: %s", modeStr.c_str());
    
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
    moveGroup.setPlanningTime(5.0);            // was default (~5 s, but explicit)
    moveGroup.setNumPlanningAttempts(10);      // more attempts within a single plan() call
    moveGroup.allowReplanning(true);           // try again if first plan is rejected

    ROS_INFO("----------------------------------");
    ROS_INFO("Compound Eye IBVS Controller. Starting up");
    ROS_INFO("  Lenses : %d", NUM_LENSES);
    ROS_INFO("  Cell   : %d px", CELL_SIZE);
    ROS_INFO("  CE frame: %s", CE_FRAME.c_str());
    ROS_INFO("  Lambda : %.3f  Damping: %.4f", LAMBDA, LAMBDA_DAMPING);
    ROS_INFO("  Mirror correction: %s", MIRROR_LENS_IMAGE ? "ON" : "OFF");
    ROS_INFO("----------------------------------");

    std::string desiredImagePath;
    nh.param<std::string>("desired_image_path", desiredImagePath, "");
    ROS_INFO("Desired image path: %s",
            desiredImagePath.empty() ? "(will use ROS param)" : desiredImagePath.c_str());

    // ── INITIAL MOVE — bring robot to starting pose before IBVS loop ─────────
    // Target: x=0.1, y=0.8, z=0.9 with rpy=(pi/2, 0, pi)
    {
        ROS_INFO("----------------------------------");
        ROS_INFO("INITIAL MOVE: moving to starting pose...");
        ROS_INFO("  Target: x=0.100  y=0.800  z=0.900");
        ROS_INFO("  RPY:    roll=pi/2  pitch=0  yaw=pi");

        geometry_msgs::Pose initTarget;
        initTarget.position.x = 0.1;
        initTarget.position.y = 0.8;
        initTarget.position.z = 0.9;

        tf2::Quaternion initQ;
        initQ.setRPY(M_PI / 2.0, 0.0, M_PI);
        initQ.normalize();
        initTarget.orientation = tf2::toMsg(initQ);

        moveGroup.setStartStateToCurrentState();
        moveGroup.setPoseTarget(initTarget);

        moveit::planning_interface::MoveGroupInterface::Plan initPlan;
        bool initOk = (moveGroup.plan(initPlan) ==
                       moveit::planning_interface::MoveItErrorCode::SUCCESS);

        if (initOk)
        {
            ROS_INFO("Initial move 1st step: plan found. Executing...");
            moveGroup.execute(initPlan);
            moveGroup.setStartStateToCurrentState();
            ROS_INFO("Initial move 1st step: complete.");
            ROS_INFO("Waiting 5s for Gazebo cameras to update to new position...");
            ros::Duration(1.0).sleep();
            // Discard composite frames buffered before the robot moved
            {
                std::lock_guard<std::mutex> lock(g_compositeMutex);
                //g_newCompositeAvailable = false;
                g_prevComposite         = cv::Mat();
            }
            ROS_INFO("Camera stabilisation complete. Starting IBVS loop.");
        }
        else
        {
            ROS_WARN("Initial move 1st step: planning FAILED. "
                     "The robot may not be in the correct starting pose. "
                     "Proceeding to next step anyway, check robot position.");
        }
        ROS_INFO("----------------------------------");
    
    	ROS_INFO("INITIAL MOVE 2: moving to the starting pose...");
        ROS_INFO("  Target: x=0.000  y=0.900  z=1.200");
        ROS_INFO("  RPY:    roll=3pi/4  pitch=0  yaw=pi");
        
        geometry_msgs::Pose initTarget2;
        initTarget2.position.x = 0.5;
        initTarget2.position.y = 0.8;
        initTarget2.position.z = 1.2;
        
        tf2::Quaternion initQ2;
//        initQ2.setRPY((3*M_PI) / 4.0, 0.0, M_PI);
        initQ2.setRPY(2.35, 0.15, -2.6);
        initQ2.normalize();
        initTarget2.orientation = tf2::toMsg(initQ2);
        
        moveGroup.setStartStateToCurrentState();
        moveGroup.setPoseTarget(initTarget2);

        moveit::planning_interface::MoveGroupInterface::Plan initPlan2;
        bool initOk2 = (moveGroup.plan(initPlan2) ==
                       moveit::planning_interface::MoveItErrorCode::SUCCESS);

        if (initOk2)
        {
            ROS_INFO("Initial move 2nd step: plan found. Executing...");
            moveGroup.execute(initPlan2);
            moveGroup.setStartStateToCurrentState();
            ROS_INFO("Initial move 2nd step: complete.");
            ROS_INFO("Waiting 15s for Gazebo cameras to update to new position...");
            ros::Duration(15.0).sleep();
            
            {
		std::lock_guard<std::mutex> lock(g_compositeMutex);
		//g_newCompositeAvailable = false;
		g_prevComposite         = cv::Mat();
	    }
	    g_skipDiffCheck.store(true); 
            // Discard composite frames buffered before the robot moved
            //{
            //    std::lock_guard<std::mutex> lock(g_compositeMutex);
            //    g_newCompositeAvailable = false;
            //    g_prevComposite         = cv::Mat();
            //}
            ROS_INFO("Camera stabilisation complete. Starting IBVS loop.");
        }
        else
        {
            ROS_WARN("Initial move 2nd step: planning FAILED. "
                     "The robot may not be in the correct starting pose. "
                     "Proceeding to IBVS loop anyway, check robot position.");
        }
        ROS_INFO("----------------------------------");
    }

    ROS_INFO("Waiting for composite image with ≥%.0f%% active lenses...",
             MIN_ACTIVE_FRACTION * 100.0);

    // ── main control loop ────────────────────────────────────────────────────
    ros::Rate rate(1.0);  // 1 Hz outer loop — inner steps block on perception

    while (ros::ok())
    {
        // ── STEP 1: ACQUISITION ─────────────────────────────────────────────
        cv::Mat composite;
        {
            std::lock_guard<std::mutex> lock(g_compositeMutex);
            if (!g_newCompositeAvailable)
            {
                ROS_INFO_THROTTLE(5.0, "[1/8] Waiting for new composite frame...");
                rate.sleep();
                continue;
            }
            composite               = g_latestComposite.clone();
            g_newCompositeAvailable = false;
        }

        // Check active lens fraction
        float activeFrac = activeLensFraction(composite);
        ROS_INFO("[1/8] Frame received. Active lenses: %.0f%%", activeFrac * 100.0);

        if (activeFrac < MIN_ACTIVE_FRACTION)
        {
            ROS_INFO_THROTTLE(5.0,
                "[1/8] Too few active lenses (%.0f%% < %.0f%%). Waiting...",
                activeFrac * 100.0, MIN_ACTIVE_FRACTION * 100.0);
            rate.sleep();
            continue;
        }
        
        // Diff check: skipped immediately after a move (accept whatever frame
	// is currently available without requiring it to differ from the last).
	if (!g_skipDiffCheck.load())
	{

		// Check if frame is new compared to previous
		if (!isFrameNew(composite, g_prevComposite))
		{
		    ROS_INFO_THROTTLE(5.0, "[1/8] Frame unchanged, skipping (camera still updating).");
		    g_consecutiveStuckCycles++;
		    
		    ROS_WARN("[STUCK] Consecutive no-progress cycles: %d/%d (frame unchanged).", g_consecutiveStuckCycles, MAX_CONSECUTIVE_STUCK_CYCLES);
		    
		    if (g_consecutiveStuckCycles >= MAX_CONSECUTIVE_STUCK_CYCLES){
		    	
		    	ROS_ERROR("[STUCK] Stopping after %d consecutive cycles without progress.", g_consecutiveStuckCycles);
		    	break;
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
        // ── Load desired image from disk on first cycle ──────────────────────
	if (!g_desiredSet.load())
	{
		nh.param<std::string>("desired_image_path",
                           		desiredImagePath,
                           		"/home/justin/catkin_ws/src/robot_sim/"
                           		"experiment/compound_eye/desired_frame.png");

    		cv::Mat desiredComposite = cv::imread(desiredImagePath, cv::IMREAD_COLOR);
    		if (desiredComposite.empty())
    		{
        		ROS_WARN_THROTTLE(10.0,
            			"[4/8] Desired image not found at: %s\n"
            			"      Capture it by running:\n"
            			"        rosrun robot_sim save_desired_frame.py",
            			desiredImagePath.c_str());
        		rate.sleep();
        		continue;
    		}	

    		ROS_INFO("[4/8] Loaded desired image from: %s", desiredImagePath.c_str());
    		double desiredStamp = ros::Time::now().toSec();
    		
    		// Flush any responses to the desired-frame publish before continuing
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
	// Prevents waitForPerception from picking up responses to previous requests.
	{
	    std::lock_guard<std::mutex> lf(g_featureMutex);
	    g_newFeaturesAvailable = false;
	}
	{
	    std::lock_guard<std::mutex> ld(g_depthMutex);
	    g_newDepthAvailable = false;
	}
	// ─────────────────────────────────────────────────────────────────────

	sampleActiveLenses();
	
	publishSubimages(composite, false, stamp);

        // ── STEP 5: WAIT FOR PERCEPTION RESULTS ─────────────────────────────
        ROS_INFO("[5/8] Waiting for feature detection and depth estimation "
                 "(timeout %.0fs)...", PERCEPTION_TIMEOUT);

        Json::Value features, depth;
        if (!waitForPerception(features, depth, PERCEPTION_TIMEOUT))
        {
            ROS_WARN("[5/8] Perception timeout, skipping this frame.");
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
        // Reuse the same pose retrieval method already used in
        // applyVelocityCommand() (MoveIt getCurrentPose(END_EFFECTOR_LINK)).
	geometry_msgs::PoseStamped eeNowStamped = moveGroup.getCurrentPose(END_EFFECTOR_LINK);
	const double dx = eeNowStamped.pose.position.x - TARGET_X;
	const double dy = eeNowStamped.pose.position.y - TARGET_Y;
	const double dz = eeNowStamped.pose.position.z - TARGET_Z;
	const double realWorldError = std::sqrt(dx * dx + dy * dy + dz * dz);
	
	updateErrorPlot(errorNorm, imageErrorValid ? imageError : -1.0, realWorldError);
        
        ++g_iterationCount;
        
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
	    break;
	}
        
        if (g_iterationCount >= MAX_ITERATIONS)
	{
	    ROS_WARN("[6/8] Max iterations (%d) reached, stopping. "
		     "norm=%.6f, image=%.4f px, cartesian=%.4f m.",
		     MAX_ITERATIONS,
		     errorNorm,
		     imageErrorValid ? imageError : -1.0,
		     realWorldError);
	    break;
	}
        
        ROS_INFO("[7/8] Stacking into global interaction matrix L (%ldx6)...",
                 L_total.rows());

        // ── STEP 7: DAMPED PSEUDOINVERSE AND CONTROL LAW ────────────────────
        // Compute BOTH velocities so we can A/B-compare in the log,
	// then use whichever the mode selected.
	Eigen::Matrix<double,6,Eigen::Dynamic> L_pinv =
	    dampedPseudoinverse(L_total, LAMBDA_DAMPING);
	Eigen::VectorXd v_CE_analytical = -LAMBDA * L_pinv * e_total;

	Eigen::VectorXd v_CE(6);

	if (g_controlMode == ControlMode::LEARNED)
	{
	    Json::Value learnedVel;
	    if (!waitForLearnedVelocity(stamp, learnedVel, PERCEPTION_TIMEOUT))
	    {
		ROS_WARN("[7/8] Learned velocity timeout (stamp %.9f). "
		         "Skipping cycle.", stamp);
		rate.sleep();
		continue;
	    }
	    if (!learnedVel.isMember("valid") || !learnedVel["valid"].asBool())
	    {
		std::string reason = learnedVel.isMember("reason")
		    ? learnedVel["reason"].asString() : "unknown";
		ROS_WARN("[7/8] CE-LNet reported invalid: %s. Skipping cycle.",
		         reason.c_str());
		rate.sleep();
		continue;
	    }
	    const Json::Value& vArr = learnedVel["velocity_ce"];
	    if (!vArr.isArray() || vArr.size() != 6)
	    {
		ROS_WARN("[7/8] Malformed velocity_ce from CE-LNet. Skipping cycle.");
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
	// The Gazebo camera sensor attached to each ommatidium looks along the
	// LINK's +X axis (Gazebo convention), but the interaction matrix and the
	// extrinsics both assume the ROS convention (+Z optical, +X right, +Y down).
	// The world-space motion tests confirmed the CE base frame is correct, and
	// the click_probe tests confirmed the pixel behaviour matches the ROS math
	// only after the following cyclic permutation of the axes 
	// (math = v_CE and physical = actual_v_CE):
	//
	//     math Z  →  physical X   (optical axis)
	//     math X  →  physical Y   (image right)
	//     math Y  →  physical Z   (image down)
	//
	// Applied to both the linear and angular halves.
        Eigen::VectorXd actual_v_CE = v_CE;
        actual_v_CE(0) = v_CE(2);
        actual_v_CE(1) = v_CE(0);
        actual_v_CE(2) = v_CE(1);
        actual_v_CE(3) = v_CE(5);
        actual_v_CE(4) = v_CE(3);
        actual_v_CE(5) = v_CE(4);
         

        ROS_INFO("[7/8] Velocity command: "
                 "vx=%.4f vy=%.4f vz=%.4f  wx=%.4f wy=%.4f wz=%.4f",
                 actual_v_CE(0), actual_v_CE(1), actual_v_CE(2), actual_v_CE(3), actual_v_CE(4), actual_v_CE(5));

        // ── STEP 8: SEND COMMAND ─────────────────────────────────────────────
	ROS_INFO("[8/8] Sending Cartesian command to robot via MoveIt...");

	bool commandOk = false;
	// Retry amplitudes: 1× (same as computed), then progressively LARGER.
	// Larger steps are tried because the most common cause of the MoveIt
	// "ABORTED: postprocessing" rejection is a near-zero target delta
	// (currentPose + tiny delta ≈ currentPose), which sits below the
	// planner's tolerance and yields an invalid trajectory. Increasing
	// the step pushes it above the tolerance.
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
	    rate.sleep();
	    continue;
	}
	g_consecutiveStuckCycles = 0;
        
        g_skipDiffCheck.store(true);
        ROS_INFO("[8/8] Command executed. Waiting 15s for robot and cameras to stabilise...");
        ros::Duration(15.0).sleep();
        ROS_INFO("[8/8] Stabilisation complete. Proceeding to next cycle.");
        ROS_INFO("----------------------------------");

        rate.sleep();
    }

    spinner.stop();
    return 0;
}
