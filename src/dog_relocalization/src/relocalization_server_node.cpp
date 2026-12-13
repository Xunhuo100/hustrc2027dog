#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <pcl/common/transforms.h>
#include <pcl/filters/filter.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/registration/icp.h>
#include <pcl_conversions/pcl_conversions.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_srvs/srv/trigger.hpp>

#include "Scancontext/Scancontext.h"

class RelocalizationServer : public rclcpp::Node {
public:
  using PointT = SCPointType;
  using PointCloudPtr = pcl::PointCloud<PointT>::Ptr;

  RelocalizationServer() : Node("dog_relocalization_server") {
    this->declare_parameter<std::string>("pointcloud_topic", "/livox/lidar");
    this->declare_parameter<std::string>("relocalization/map_dir", "");
    this->declare_parameter<std::string>("relocalization/global_map_path", "");
    this->declare_parameter<std::string>("relocalization/output_pose_yaml", "/tmp/dlio_initial_pose.yaml");
    this->declare_parameter<bool>("relocalization/output_base_pose", true);
    this->declare_parameter<std::vector<double>>(
      "relocalization/base_to_lidar_translation", {0.0, 0.0, 0.0});
    this->declare_parameter<std::vector<double>>(
      "relocalization/base_to_lidar_rpy", {0.0, 0.0, 0.0});
    this->declare_parameter<double>("relocalization/icp_coarse_distance", 2.5);
    this->declare_parameter<double>("relocalization/icp_fine_distance", 0.5);
    this->declare_parameter<double>("relocalization/max_fitness_score", 2.0);
    this->declare_parameter<double>("relocalization/voxel_leaf_size", 0.25);

    this->get_parameter("pointcloud_topic", this->pointcloud_topic_);
    this->get_parameter("relocalization/map_dir", this->map_dir_);
    this->get_parameter("relocalization/global_map_path", this->global_map_path_);
    this->get_parameter("relocalization/output_pose_yaml", this->output_pose_yaml_);
    this->get_parameter("relocalization/output_base_pose", this->output_base_pose_);
    std::vector<double> base_to_lidar_translation;
    std::vector<double> base_to_lidar_rpy;
    this->get_parameter("relocalization/base_to_lidar_translation", base_to_lidar_translation);
    this->get_parameter("relocalization/base_to_lidar_rpy", base_to_lidar_rpy);
    if (base_to_lidar_translation.size() != 3 || base_to_lidar_rpy.size() != 3) {
      throw std::runtime_error("base_to_lidar extrinsics must contain three values");
    }
    const Eigen::AngleAxisf yaw(static_cast<float>(base_to_lidar_rpy[2]), Eigen::Vector3f::UnitZ());
    const Eigen::AngleAxisf pitch(static_cast<float>(base_to_lidar_rpy[1]), Eigen::Vector3f::UnitY());
    const Eigen::AngleAxisf roll(static_cast<float>(base_to_lidar_rpy[0]), Eigen::Vector3f::UnitX());
    this->base_to_lidar_.setIdentity();
    this->base_to_lidar_.block<3, 3>(0, 0) = (yaw * pitch * roll).toRotationMatrix();
    this->base_to_lidar_.block<3, 1>(0, 3) = Eigen::Vector3f(
      static_cast<float>(base_to_lidar_translation[0]),
      static_cast<float>(base_to_lidar_translation[1]),
      static_cast<float>(base_to_lidar_translation[2]));
    this->get_parameter("relocalization/icp_coarse_distance", this->icp_coarse_distance_);
    this->get_parameter("relocalization/icp_fine_distance", this->icp_fine_distance_);
    this->get_parameter("relocalization/max_fitness_score", this->max_fitness_score_);
    this->get_parameter("relocalization/voxel_leaf_size", this->voxel_leaf_size_);

    if (!this->loadMapDatabase()) throw std::runtime_error("Invalid relocalization database");

    this->pointcloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
      this->pointcloud_topic_, rclcpp::SensorDataQoS(),
      std::bind(&RelocalizationServer::pointcloudCallback, this, std::placeholders::_1));

    this->trigger_srv_ = this->create_service<std_srvs::srv::Trigger>(
      "trigger_relocalization",
      std::bind(&RelocalizationServer::triggerCallback, this, std::placeholders::_1, std::placeholders::_2));

    RCLCPP_INFO(this->get_logger(), "Relocalization server ready. keyframes=%zu, topic=%s",
                this->keyframes_.size(), this->pointcloud_topic_.c_str());
    RCLCPP_INFO(this->get_logger(), "Global map for DLIO restart: %s",
                this->global_map_path_.c_str());
  }

private:
  void pointcloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
    PointCloudPtr cloud(new pcl::PointCloud<PointT>());
    pcl::fromROSMsg(*msg, *cloud);
    this->preprocessCloud(cloud);
    std::lock_guard<std::mutex> lock(this->latest_cloud_mutex_);
    this->latest_cloud_ = cloud;
    this->latest_stamp_ = msg->header.stamp;
    received_ = std::chrono::steady_clock::now();
  }

  void preprocessCloud(const PointCloudPtr& cloud) const {
    if (!cloud) {
      return;
    }

    std::vector<int> valid_indices;
    cloud->is_dense = false;
    pcl::removeNaNFromPointCloud(*cloud, *cloud, valid_indices);

    if (this->voxel_leaf_size_ > 0.0 && !cloud->empty()) {
      pcl::VoxelGrid<PointT> voxel;
      const float leaf = static_cast<float>(this->voxel_leaf_size_);
      voxel.setLeafSize(leaf, leaf, leaf);
      voxel.setInputCloud(cloud);
      voxel.filter(*cloud);
    }
  }

  void triggerCallback(const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                       std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
    PointCloudPtr query(new pcl::PointCloud<PointT>());
    {
      std::lock_guard<std::mutex> lock(this->latest_cloud_mutex_);
      if (!this->latest_cloud_ || this->latest_cloud_->empty()) {
        response->success = false;
        response->message = "No pointcloud received.";
        return;
      }
      const auto age = (this->now() - rclcpp::Time(latest_stamp_)).seconds();
      if (age < -0.05 || age > 0.5 ||
          std::chrono::steady_clock::now() - received_ > std::chrono::milliseconds(500)) {
        response->success = false;
        response->message = "Point cloud is stale or has an incompatible clock.";
        return;
      }
      pcl::copyPointCloud(*this->latest_cloud_, *query);
    }

    Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
    int matched_id = -1;
    double fitness = 0.0;
    if (!this->relocalize(query, pose, matched_id, fitness)) {
      response->success = false;
      response->message = "Relocalization failed.";
      return;
    }

    if (!this->writeInitialPoseYaml(pose)) {
      response->success = false;
      response->message = "Relocalization succeeded but failed to write output yaml.";
      return;
    }

    response->success = true;
    response->message = this->output_pose_yaml_;
    RCLCPP_INFO(this->get_logger(), "Relocalization succeeded. matched_id=%d fitness=%.4f output=%s",
                matched_id, fitness, this->output_pose_yaml_.c_str());
  }

  bool loadMapDatabase() {
    std::string map_dir = this->map_dir_;
    if (!map_dir.empty() && map_dir.back() == '/') {
      map_dir.pop_back();
    }

    const std::string pose_path = map_dir + "/pose.json";
    const std::string pcd_dir = map_dir + "/pcd";
    std::ifstream pose_file(pose_path);
    if (!pose_file.is_open()) {
      RCLCPP_ERROR(this->get_logger(), "Failed to open pose file: %s", pose_path.c_str());
      return false;
    }

    double tx, ty, tz, qw, qx, qy, qz;
    int index = 0;
    while (pose_file >> tx >> ty >> tz >> qw >> qx >> qy >> qz) {
      PointCloudPtr keyframe(new pcl::PointCloud<PointT>());
      const std::string pcd_path = pcd_dir + "/" + std::to_string(index) + ".pcd";
      if (pcl::io::loadPCDFile<PointT>(pcd_path, *keyframe) != 0) {
        RCLCPP_WARN(this->get_logger(), "Failed to load keyframe: %s", pcd_path.c_str());
        ++index;
        continue;
      }

      this->preprocessCloud(keyframe);
      if (keyframe->empty()) {
        RCLCPP_WARN(this->get_logger(), "Ignoring empty keyframe: %s", pcd_path.c_str());
        ++index;
        continue;
      }

      this->sc_manager_.makeAndSaveScancontextAndKeys(*keyframe);
      this->keyframes_.push_back(keyframe);
      this->positions_.push_back(Eigen::Vector3f(tx, ty, tz));
      this->orientations_.push_back(Eigen::Quaternionf(qw, qx, qy, qz));
      ++index;
    }

    if (this->keyframes_.empty()) {
      RCLCPP_ERROR(this->get_logger(), "No relocalization keyframes loaded from: %s", map_dir.c_str());
      return false;
    }
    return true;
  }

  bool relocalize(PointCloudPtr query, Eigen::Matrix4f& pose, int& matched_id, double& fitness) {
    if (this->keyframes_.empty()) {
      return false;
    }

    this->sc_manager_.makeAndSaveScancontextAndKeys(*query);
    const auto sc_result = this->sc_manager_.detectLoopClosureID();
    this->sc_manager_.dropBackScancontextAndKeys();

    matched_id = sc_result.first;
    if (matched_id < 0 || matched_id >= static_cast<int>(this->keyframes_.size())) {
      RCLCPP_WARN(this->get_logger(), "ScanContext found no valid candidate.");
      return false;
    }

    Eigen::Matrix4f T_sc = Eigen::Matrix4f::Identity();
    T_sc.block<3, 3>(0, 0) = Eigen::AngleAxisf(-sc_result.second, Eigen::Vector3f::UnitZ()).toRotationMatrix();
    pcl::transformPointCloud(*query, *query, T_sc);

    pcl::IterativeClosestPoint<PointT, PointT> icp;
    PointCloudPtr unused(new pcl::PointCloud<PointT>());
    Eigen::Matrix4f T_corr = Eigen::Matrix4f::Identity();

    icp.setInputTarget(this->keyframes_[matched_id]);
    icp.setInputSource(query);
    icp.setMaxCorrespondenceDistance(this->icp_coarse_distance_);
    icp.align(*unused);
    Eigen::Matrix4f T_current = icp.getFinalTransformation();
    pcl::transformPointCloud(*query, *query, T_current);
    T_corr = T_current * T_sc;

    icp.setInputSource(query);
    icp.setMaxCorrespondenceDistance(this->icp_fine_distance_);
    icp.align(*unused);
    T_current = icp.getFinalTransformation();
    T_corr = T_current * T_corr;
    fitness = icp.getFitnessScore();

    if (!icp.hasConverged() || !std::isfinite(fitness) || fitness > this->max_fitness_score_) {
      RCLCPP_WARN(this->get_logger(), "ICP rejected. converged=%d fitness=%.4f", icp.hasConverged(), fitness);
      return false;
    }

    Eigen::Matrix4f T_map_keyframe = Eigen::Matrix4f::Identity();
    T_map_keyframe.block<3, 3>(0, 0) = this->orientations_[matched_id].normalized().toRotationMatrix();
    T_map_keyframe.block<3, 1>(0, 3) = this->positions_[matched_id];
    pose = T_map_keyframe * T_corr;
    return true;
  }

  bool writeInitialPoseYaml(const Eigen::Matrix4f& pose) const {
    const Eigen::Matrix4f output_pose = this->output_base_pose_ ? pose * this->base_to_lidar_.inverse() : pose;
    Eigen::Matrix3f R = output_pose.block<3, 3>(0, 0);
    Eigen::Vector3f t = output_pose.block<3, 1>(0, 3);
    const float yaw_rad = std::atan2(R(1, 0), R(0, 0));
    const float pitch_rad = std::atan2(-R(2, 0), std::sqrt(R(2, 1) * R(2, 1) + R(2, 2) * R(2, 2)));
    const float roll_rad = std::atan2(R(2, 1), R(2, 2));
    const float rad2deg = 180.0f / static_cast<float>(M_PI);

    std::ofstream yaml(this->output_pose_yaml_);
    if (!yaml.is_open()) {
      return false;
    }

    yaml << std::showpoint;
    yaml << "dlio_odom_node:\n";
    yaml << "  ros__parameters:\n";
    yaml << "    initial_pose:\n";
    yaml << "      x: " << t.x() << "\n";
    yaml << "      y: " << t.y() << "\n";
    yaml << "      z: " << t.z() << "\n";
    yaml << "      roll: " << roll_rad * rad2deg << "\n";
    yaml << "      pitch: " << pitch_rad * rad2deg << "\n";
    yaml << "      yaw: " << yaw_rad * rad2deg << "\n";
    return true;
  }

  std::string pointcloud_topic_;
  std::string map_dir_;
  std::string global_map_path_;
  std::string output_pose_yaml_;
  bool output_base_pose_;
  Eigen::Matrix4f base_to_lidar_ = Eigen::Matrix4f::Identity();
  double icp_coarse_distance_;
  double icp_fine_distance_;
  double max_fitness_score_;
  double voxel_leaf_size_;

  SCManager sc_manager_;
  std::vector<PointCloudPtr> keyframes_;
  std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>> positions_;
  std::vector<Eigen::Quaternionf, Eigen::aligned_allocator<Eigen::Quaternionf>> orientations_;

  PointCloudPtr latest_cloud_;
  builtin_interfaces::msg::Time latest_stamp_;
  std::chrono::steady_clock::time_point received_;
  std::mutex latest_cloud_mutex_;

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr pointcloud_sub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr trigger_srv_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<RelocalizationServer>());
  rclcpp::shutdown();
  return 0;
}
