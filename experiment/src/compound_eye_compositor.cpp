/*
 * compound_eye_compositor.cpp
 * ===========================
 * ROS node that subscribes to the 91 individual ommatidium camera topics
 * published by Gazebo and composites them into a single output image that
 * reproduces the appearance of a real physical compound eye, including:
 *
 *   1. ELLIPTICAL DEFORMATION: peripheral lenses appear as ellipses because
 *      their circular aperture is seen at an oblique angle by the backing
 *      camera. A circle tilted by angle θ projects as an ellipse with
 *      semi-axes (r, r·cos(θ)) where the compression is along the radial
 *      direction (toward the image centre).
 *
 *   2. SIZE VARIATION: peripheral lenses appear larger than central ones
 *      because the same physical aperture subtends a larger solid angle when
 *      seen obliquely. The apparent radius scales as 1/cos(θ).
 *
 *   3. BARREL DISTORTION: disabled by default (BARREL_K = 0.0) so that
 *      pixel coordinates remain consistent with the pinhole intrinsic
 *      matrix K used by the IBVS interaction matrices. Set BARREL_K > 0
 *      only for visualisation purposes, not for control.
 *
 * Geometry:
 *   Each ommatidium has a tilt angle θ relative to the compound eye's
 *   optical axis, computed from its (azimuth, elevation) direction:
 *     θ = arccos(cos(az) * cos(el))
 *   The radial direction on the canvas points from the canvas centre toward
 *   the lens centre. The ellipse compression is applied along this direction.
 *
 * Published topic:
 *   /compound_eye/composite_image  (sensor_msgs/Image, BGR8)
 *
 * Build: see CMakeLists_additions.txt.
 * Dependencies: roscpp, sensor_msgs, cv_bridge, image_transport, OpenCV
 */

#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/image_encodings.h>
#include <image_transport/image_transport.h>
#include <cv_bridge/cv_bridge.h>
#include <std_msgs/Header.h>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <vector>
#include <string>
#include <mutex>
#include <cmath>

// ── constants ─────────────────────────────────────────────────────────────────
static const int    NUM_LENSES      = 19;
static const int    HEX_SIDE        = 2;
static const int    CELL_SIZE       = 96;   // base cell size; peripheral cells
                                             // are rendered larger
static const int HEX_PITCH = 129;
static const double FOV_SPACING_DEG = 8.0;  // must match xacro / extrinsics script

// Barrel distortion: set to 0.0 for IBVS consistency, >0 for visual effect only
static const double BARREL_K        = 0.0;

// How much peripheral lenses grow relative to centre.
// Scale factor for lens at tilt θ = BASE_SCALE / cos(θ).
// Keep ≤ 1.5 or peripheral cells will overlap badly.
static const double BASE_SCALE      = 1.0;

// ── hex grid ──────────────────────────────────────────────────────────────────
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

// Canvas pixel centre for a hex cell (flat-top layout, base spacing = CELL_SIZE)
cv::Point2i hexToPixel(int q, int r, int cell, int canvasCols, int canvasRows)
{
    double cx = cell * (q + r * 0.5);
    double cy = cell * (r * std::sqrt(3.0) / 2.0);
    return cv::Point2i(
        static_cast<int>(std::round(cx + canvasCols / 2.0)),
        static_cast<int>(std::round(cy + canvasRows / 2.0))
    );
}

// ── per-lens geometry precomputed at startup ──────────────────────────────────
struct LensGeometry
{
    double tiltAngle;      // θ: angle between ommatidium axis and optical axis [rad]
    double cosTheta;       // cos(θ)
    double azimuth;        // azimuth of lens direction [rad]
    double elevation;      // elevation of lens direction [rad]
    double radialAngle;    // angle of the radial direction on the canvas [rad]
    int    renderSize;     // rendered cell size in pixels (BASE_SCALE/cosθ * CELL_SIZE)
    double ellipseRatio;   // minor/major axis ratio = cos(θ)  (1.0 = circle)
};

std::vector<LensGeometry> precomputeLensGeometry(
    const std::vector<HexCoord>& coords, double spacingDeg)
{
    std::vector<LensGeometry> geoms(coords.size());

    for (size_t i = 0; i < coords.size(); ++i)
    {
        int q = coords[i].q;
        int r = coords[i].r;

        // Same formula as generate_hex_dirs.py / extrinsics script
        double dx  = spacingDeg * (q + r * 0.5);
        double dy  = spacingDeg * (r * std::sqrt(3.0) / 2.0);
        double az  = dx * M_PI / 180.0;   // azimuth  [rad]
        double el  = dy * M_PI / 180.0;   // elevation [rad]

        // Tilt angle between this ommatidium's axis and the central axis (+X)
        // Direction vector on unit sphere: (cos(el)*cos(az), cos(el)*sin(az), sin(el))
        // Dot product with (1,0,0) = cos(el)*cos(az)
        double cosTheta = std::cos(el) * std::cos(az);
        cosTheta = std::max(cosTheta, 0.05); // clamp to avoid division by near-zero
        double theta = std::acos(cosTheta);

        // Radial direction angle on the canvas (atan2 of pixel offset from centre)
        // Canvas x corresponds to azimuth, canvas y to elevation (flat-top hex)
        double radialAngle = std::atan2(dy, dx); // angle of (dx,dy) in canvas coords

        // Apparent size: grows as 1/cos(θ)
        int renderSize = static_cast<int>(
            std::round(BASE_SCALE * CELL_SIZE / cosTheta));
        renderSize = std::min(renderSize, CELL_SIZE * 2); // hard cap

        geoms[i].tiltAngle   = theta;
        geoms[i].cosTheta    = cosTheta;
        geoms[i].azimuth     = az;
        geoms[i].elevation   = el;
        geoms[i].radialAngle = radialAngle;
        geoms[i].renderSize  = renderSize;
        geoms[i].ellipseRatio = cosTheta; // minor/major = cos(θ)
    }
    return geoms;
}

// ── barrel distortion remap (optional, set BARREL_K=0 for IBVS) ──────────────
void buildBarrelRemap(int sz, double k, cv::Mat& mapX, cv::Mat& mapY)
{
    mapX.create(sz, sz, CV_32FC1);
    mapY.create(sz, sz, CV_32FC1);
    double cx = (sz - 1) / 2.0;
    double cy = (sz - 1) / 2.0;
    double maxR = std::sqrt(cx * cx + cy * cy);
    for (int row = 0; row < sz; ++row)
    {
        float* mx = mapX.ptr<float>(row);
        float* my = mapY.ptr<float>(row);
        for (int col = 0; col < sz; ++col)
        {
            double dx = (col - cx) / maxR;
            double dy = (row - cy) / maxR;
            double r2 = dx * dx + dy * dy;
            double factor = 1.0 + k * r2;
            mx[col] = static_cast<float>(cx + dx * factor * maxR);
            my[col] = static_cast<float>(cy + dy * factor * maxR);
        }
    }
}

// ── apply perspective ellipse warp to a square sub-image ─────────────────────
/*
 * Squash the sub-image along the radial direction by factor cos(θ),
 * and scale up by 1/cos(θ) in render size, to simulate:
 *   - peripheral lenses appearing larger (size ∝ 1/cos(θ))
 *   - peripheral lenses appearing elliptical (compressed radially by cos(θ))
 *
 * Steps:
 *   1. Resize the raw Gazebo frame (CELL_SIZE px) to renderSize px.
 *   2. Apply an affine transform that:
 *        a. Translates so the centre is at the origin.
 *        b. Rotates so the radial direction aligns with the X axis.
 *        c. Scales X by cos(θ)  (compress along radial direction).
 *        d. Rotates back.
 *        e. Translates back to centre.
 *   3. Apply a circular/elliptical mask matching the projected shape.
 *   4. Return the result as a renderSize × renderSize image (with black padding).
 */
cv::Mat applyPerspectiveWarp(const cv::Mat& src,
                              const LensGeometry& geom,
                              cv::Mat& barrelMapX,
                              cv::Mat& barrelMapY)
{
    int sz = geom.renderSize;

    // Step 1: resize to render size
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(sz, sz), 0, 0, cv::INTER_LINEAR);

    // Step 2: optional barrel distortion (only meaningful if BARREL_K > 0)
    cv::Mat afterBarrel;
    if (BARREL_K > 1e-6)
    {
        // Barrel maps were built for CELL_SIZE; rebuild for renderSize if needed
        cv::Mat bx, by;
        buildBarrelRemap(sz, BARREL_K, bx, by);
        cv::remap(resized, afterBarrel, bx, by,
                  cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
    }
    else
    {
        afterBarrel = resized;
    }

    // Step 3: affine ellipse warp
    // We want to compress the image along the radial canvas direction by cos(θ).
    // The radial direction makes angle `radialAngle` with the canvas X axis.
    double alpha  = geom.radialAngle;
    double cosA   = std::cos(alpha);
    double sinA   = std::sin(alpha);
    double scaleR = geom.ellipseRatio; // cos(θ): compress radial axis

    // Centre of the image
    double cx = sz / 2.0;
    double cy = sz / 2.0;

    // Build the 2×3 affine matrix:
    //   M = T(cx,cy) * R(-α) * S(scaleR, 1) * R(α) * T(-cx,-cy)
    // where S(scaleR,1) compresses X (which after R(α) aligns with radial dir).
    //
    // Expanded:
    //   M[0][0] = cosA^2 * scaleR + sinA^2
    //   M[0][1] = cosA*sinA*(scaleR - 1)
    //   M[1][0] = cosA*sinA*(scaleR - 1)
    //   M[1][1] = sinA^2 * scaleR + cosA^2
    //   M[0][2] = cx*(1 - M[0][0]) - cy*M[0][1]
    //   M[1][2] = cy*(1 - M[1][1]) - cx*M[1][0]

    double m00 = cosA * cosA * scaleR + sinA * sinA;
    double m01 = cosA * sinA * (scaleR - 1.0);
    double m10 = cosA * sinA * (scaleR - 1.0);
    double m11 = sinA * sinA * scaleR + cosA * cosA;
    double m02 = cx * (1.0 - m00) - cy * m01;
    double m12 = cy * (1.0 - m11) - cx * m10;

    cv::Mat M = (cv::Mat_<double>(2, 3)
        << m00, m01, m02,
           m10, m11, m12);

    cv::Mat warped = cv::Mat::zeros(sz, sz, CV_8UC3);
    cv::warpAffine(afterBarrel, warped, M, cv::Size(sz, sz),
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));

    // Step 4: elliptical mask
    // The projected aperture is an ellipse:
    //   semi-axis along tangential direction: sz/2
    //   semi-axis along radial direction:     sz/2 * cos(θ)
    // The ellipse is already encoded in the warped image — just mask with it.
    cv::Mat mask = cv::Mat::zeros(sz, sz, CV_8U);
    int semiMajor = sz / 2 - 1;
    int semiMinor = static_cast<int>(semiMajor * geom.ellipseRatio);
    semiMinor = std::max(semiMinor, 1);

    // Ellipse angle: the minor axis (compressed) is along the radial direction
    double ellipseAngleDeg = geom.radialAngle * 180.0 / M_PI;
    cv::ellipse(mask,
                cv::Point(sz / 2, sz / 2),
                cv::Size(semiMajor, semiMinor),
                ellipseAngleDeg,
                0, 360,
                cv::Scalar(255), -1);

    cv::Mat masked = cv::Mat::zeros(sz, sz, CV_8UC3);
    warped.copyTo(masked, mask);

    return masked;
}

// ── main node class ───────────────────────────────────────────────────────────
class CompoundEyeCompositor
{
public:
    CompoundEyeCompositor(ros::NodeHandle& nh)
        : nh_(nh), it_(nh)
    {
        hexCoords_ = buildHexGrid(HEX_SIDE);
        ROS_ASSERT_MSG(static_cast<int>(hexCoords_.size()) == NUM_LENSES,
                       "Expected 91 hex coordinates, got %zu", hexCoords_.size());

        lensGeoms_ = precomputeLensGeometry(hexCoords_, FOV_SPACING_DEG);

        // Build barrel remap for CELL_SIZE (used only if BARREL_K > 0)
        buildBarrelRemap(CELL_SIZE, BARREL_K, barrelMapX_, barrelMapY_);

        // Canvas: needs to be large enough for the biggest peripheral cells
        // Find max renderSize
        int maxCell = CELL_SIZE;
        for (const auto& g : lensGeoms_)
            maxCell = std::max(maxCell, g.renderSize);
                
        static const double GAP_FACTOR = 1.0; 

        int halfSpan = static_cast<int>(HEX_SIDE * HEX_PITCH * GAP_FACTOR) + maxCell;
        canvasCols_ = 2 * halfSpan;
        canvasRows_ = 2 * halfSpan;

        frames_.resize(NUM_LENSES);
        received_.assign(NUM_LENSES, false);

        subs_.resize(NUM_LENSES);
        for (int i = 0; i < NUM_LENSES; ++i)
        {
            std::string topic = "/compound_eye/cam_" + std::to_string(i) + "/image_raw";
            subs_[i] = it_.subscribe(
                topic, 1,
                [this, i](const sensor_msgs::ImageConstPtr& msg) {
                    this->cameraCallback(i, msg);
                });
        }

        pub_ = it_.advertise("/compound_eye/composite_image", 1);
        timer_ = nh_.createTimer(ros::Duration(0.1),
                                 &CompoundEyeCompositor::timerCallback, this);

        ROS_INFO("compound_eye_compositor ready (perspective effects enabled).");
        ROS_INFO("Canvas: %d x %d px. BARREL_K=%.2f",
                 canvasCols_, canvasRows_, BARREL_K);
    }

private:
    void cameraCallback(int idx, const sensor_msgs::ImageConstPtr& msg)
    {        
        cv_bridge::CvImageConstPtr cvPtr;
        try {
            cvPtr = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::BGR8);
        } catch (cv_bridge::Exception& e) {
            ROS_ERROR("cv_bridge exception at cam %d: %s", idx, e.what());
            return;
        }

        cv::Mat src = cvPtr->image;

        // Resize to base CELL_SIZE first (applyPerspectiveWarp handles the rest)
        cv::Mat resized;
        if (src.cols != CELL_SIZE || src.rows != CELL_SIZE)
            cv::resize(src, resized, cv::Size(CELL_SIZE, CELL_SIZE));
        else
            resized = src;

        // Apply perspective ellipse warp for this lens
        cv::Mat processed = applyPerspectiveWarp(resized, lensGeoms_[idx],
                                                  barrelMapX_, barrelMapY_);

        std::lock_guard<std::mutex> lock(mutex_);
        frames_[idx]   = processed;
        received_[idx] = true;
    }

    void timerCallback(const ros::TimerEvent&)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        publishComposite();
    }

    void publishComposite()
    {
        cv::Mat canvas = cv::Mat::zeros(canvasRows_, canvasCols_, CV_8UC3);

        for (int i = 0; i < NUM_LENSES; ++i)
        {
            if (frames_[i].empty()) continue;

            // Cell centre is still based on CELL_SIZE spacing for hex layout
            cv::Point2i centre = hexToPixel(
                hexCoords_[i].q, hexCoords_[i].r,
                HEX_PITCH, canvasCols_, canvasRows_);

            int sz = lensGeoms_[i].renderSize;
            int x0 = centre.x - sz / 2;
            int y0 = centre.y - sz / 2;

            if (x0 < 0 || y0 < 0 ||
                x0 + sz > canvas.cols ||
                y0 + sz > canvas.rows)
                continue;

            cv::Rect roi(x0, y0, sz, sz);

            // Blend: peripheral cells overlap, use max to avoid dark seams
            cv::Mat dst_roi = canvas(roi);
            cv::Mat src_roi = frames_[i];
            cv::max(dst_roi, src_roi, dst_roi);

            // Draw ellipse border (matches the aperture shape)
            int semiMajor = sz / 2 - 1;
            int semiMinor = static_cast<int>(semiMajor * lensGeoms_[i].ellipseRatio);
            semiMinor = std::max(semiMinor, 1);
            double ellipseAngleDeg = lensGeoms_[i].radialAngle * 180.0 / M_PI;
            cv::ellipse(canvas,
                        centre,
                        cv::Size(semiMajor, semiMinor),
                        ellipseAngleDeg,
                        0, 360,
                        cv::Scalar(40, 40, 40), 1);
        }

        std_msgs::Header header;
        header.stamp    = ros::Time::now();
        header.frame_id = "compound_eye_base_link";

        cv_bridge::CvImage outMsg(header,
                                  sensor_msgs::image_encodings::BGR8,
                                  canvas);
        pub_.publish(outMsg.toImageMsg());
    }

    ros::NodeHandle                          nh_;
    image_transport::ImageTransport          it_;
    std::vector<image_transport::Subscriber> subs_;
    image_transport::Publisher               pub_;
    ros::Timer                               timer_;

    std::vector<HexCoord>    hexCoords_;
    std::vector<LensGeometry> lensGeoms_;
    std::vector<cv::Mat>     frames_;
    std::vector<bool>        received_;
    std::mutex               mutex_;

    cv::Mat barrelMapX_, barrelMapY_;
    int canvasCols_, canvasRows_;
};

// ── main ──────────────────────────────────────────────────────────────────────
int main(int argc, char** argv)
{
    ros::init(argc, argv, "compound_eye_compositor");
    ros::NodeHandle nh;
    
    CompoundEyeCompositor compositor(nh);

    ros::MultiThreadedSpinner spinner(4);
    spinner.spin();

    return 0;
}
