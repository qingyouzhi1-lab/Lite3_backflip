/**
 * @file lite3_test_policy_runner_onnx.cpp
 * @brief Implementation of Lite3TestPolicyRunnerONNX.
 *        This is the ONLY file that includes onnxruntime headers, so only
 *        this translation unit needs to be recompiled when policy logic changes.
 * @author Bo (Percy) Peng
 * @version 1.0
 * @date 2025-08-10
 *
 * @copyright Copyright (c) 2025  DeepRobotics
 */

#include "lite3_test_policy_runner_onnx.h"

#include <onnxruntime_cxx_api.h>

#include "basic_function.hpp"

#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <unordered_map>

// ---------------------------------------------------------------------------
// OrtImpl — all onnxruntime objects live here, invisible to callers
// ---------------------------------------------------------------------------
struct Lite3TestPolicyRunnerONNX::OrtImpl {
    Ort::Env env;
    Ort::SessionOptions session_options;
    Ort::MemoryInfo memory_info;
    Ort::Session session;

    std::vector<const char*> input_names;
    std::vector<const char*> output_names;

    OrtImpl()
        : env(ORT_LOGGING_LEVEL_WARNING, "ONNXPolicy"),
          session_options(),
          memory_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
          session(nullptr) {}

    // 预热与正式推理使用同一批次大小，输出缓冲区限定为 12 个关节。
    void Run(VecXf& observation, VecXf& action) {
        const std::array<int64_t, 2> in_shape{1, observation.size()}, out_shape{1, action.size()};
        auto input = Ort::Value::CreateTensor<float>(
            memory_info, observation.data(), observation.size(), in_shape.data(), in_shape.size());
        auto output = Ort::Value::CreateTensor<float>(
            memory_info, action.data(), action.size(), out_shape.data(), out_shape.size());
        session.Run(Ort::RunOptions{nullptr}, input_names.data(), &input, 1, output_names.data(), &output, 1);
    }
};

// ---------------------------------------------------------------------------
// Constructor / Destructor
// ---------------------------------------------------------------------------
Lite3TestPolicyRunnerONNX::Lite3TestPolicyRunnerONNX(std::string policy_name, bool backflip)
    : PolicyRunnerBase(policy_name),
      ort_(std::make_unique<OrtImpl>()),
      model_path_(backflip ? policy_name : GetAbsPath() + "/../policy/ppo/policy.onnx"),
      backflip_(backflip),
      obs_dim_(backflip ? 60 : 45),
      joint_pos_rl(12),
      joint_vel_rl(12),
      gravity_direction(0., 0., -1.) {
    std::cout << "[ONNX INIT] Loading model: " << model_path_ << std::endl;

    ort_->session_options.SetIntraOpNumThreads(1);
    ort_->session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    ort_->session = Ort::Session(ort_->env, model_path_.c_str(), ort_->session_options);
    ort_->input_names = {backflip_ ? "observation" : "obs"};
    ort_->output_names = {backflip_ ? "action" : "actions"};
    if (backflip_) {
        Ort::AllocatorWithDefaultOptions allocator;
        const auto matches = [](const Ort::TypeInfo& type, int width) {
            if (type.GetONNXType() != ONNX_TYPE_TENSOR) return false;
            const auto tensor = type.GetTensorTypeAndShapeInfo();
            const auto shape = tensor.GetShape();
            return tensor.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                   shape.size() == 2 && (shape[0] == 1 || shape[0] == -1) && shape[1] == width;
        };
        auto& session = ort_->session;
        if (session.GetInputCount() != 1 || session.GetOutputCount() != 1 ||
            std::strcmp(session.GetInputNameAllocated(0, allocator).get(), ort_->input_names[0]) != 0 ||
            std::strcmp(session.GetOutputNameAllocated(0, allocator).get(), ort_->output_names[0]) != 0 ||
            !matches(session.GetInputTypeInfo(0), obs_dim_) || !matches(session.GetOutputTypeInfo(0), act_dim_))
            throw std::runtime_error("Expected float32 observation [1,60] -> action [1,12]");
    }
    std::cout << "[ONNX INIT] Model loaded successfully.\n";

    robot_order = {
        "FL_HipX_joint", "FL_HipY_joint", "FL_Knee_joint",
        "FR_HipX_joint", "FR_HipY_joint", "FR_Knee_joint",
        "HL_HipX_joint", "HL_HipY_joint", "HL_Knee_joint",
        "HR_HipX_joint", "HR_HipY_joint", "HR_Knee_joint"};

    policy_order = {
        "FL_HipX_joint", "FL_HipY_joint", "FL_Knee_joint",
        "FR_HipX_joint", "FR_HipY_joint", "FR_Knee_joint",
        "HL_HipX_joint", "HL_HipY_joint", "HL_Knee_joint",
        "HR_HipX_joint", "HR_HipY_joint", "HR_Knee_joint"};

    if (backflip_) {
        action_scale_robot.assign(12, 0.25f);
        dof_pos_default_robot = Vec3f(0.02f, -0.77f, 1.54f).replicate(4, 1);
        dof_pos_default_policy = dof_pos_default_robot;
        kp_ = VecXf::Constant(12, 20.f);
        kd_ = VecXf::Constant(12, 0.7f);
    } else {
        action_scale_robot = {0.125f, 0.25f, 0.25f,
                              0.125f, 0.25f, 0.25f,
                              0.125f, 0.25f, 0.25f,
                              0.125f, 0.25f, 0.25f};

        dof_pos_default_policy.setZero(12);
        dof_pos_default_policy << 0.0000, -0.6500, 1.3000,
                                      0.0000, -0.6500, 1.3000,
                                      0.0000, -0.6500, 1.3000,
                                      0.0000, -0.6500, 1.3000;

        dof_pos_default_robot.setZero(12);
        dof_pos_default_robot << 0.0000, -0.6500, 1.3000,
                                      0.0000, -0.6500, 1.3000,
                                      0.0000, -0.6500, 1.3000,
                                      0.0000, -0.6500, 1.3000;


        kp_ = 30. * VecXf::Ones(12);
        kd_ =  1. * VecXf::Ones(12);
        max_cmd_vel_ << 0.8, 0.8, 0.8;
    }

    last_action.setZero(act_dim_);
    tmp_action = VecXf(act_dim_);
    ra.goal_joint_pos = VecXf::Zero(act_dim_);
    ra.goal_joint_vel = VecXf::Zero(act_dim_);
    ra.tau_ff         = VecXf::Zero(act_dim_);
    ra.kp = kp_;
    ra.kd = kd_;

    robot2policy_idx = generate_permutation(robot_order, policy_order);
    policy2robot_idx = generate_permutation(policy_order, robot_order);
    for (int i = 0; i < act_dim_; ++i) {
        std::cout << "robot2policy_idx[" << i << "]: " << robot2policy_idx[i] << std::endl;
        std::cout << "policy2robot_idx[" << i << "]: " << policy2robot_idx[i] << std::endl;
    }

    // Warm-up / sanity check
    VecXf dummy_input = VecXf::Ones(obs_dim_);
    action.resize(act_dim_);
    for (int i = 0; i < 2; ++i) {
        ort_->Run(dummy_input, action);
        if (!action.allFinite()) throw std::runtime_error("Non-finite policy warm-up output");
        std::cout << policy_name_ << " ONNX policy network test success" << std::endl;
    }

    decimation_ = backflip_ ? 4 : 12;
}

// The destructor must be defined in the .cpp where OrtImpl is complete.
Lite3TestPolicyRunnerONNX::~Lite3TestPolicyRunnerONNX() = default;

// ---------------------------------------------------------------------------
// Public interface
// ---------------------------------------------------------------------------
void Lite3TestPolicyRunnerONNX::DisplayPolicyInfo() {
    std::cout << "ONNX policy: " << policy_name_ << "\n";
    std::cout << "path: " << model_path_ << "\n";
    std::cout << "obs_dim: " << obs_dim_ << ", action_dim: " << act_dim_ << "\n";
}

void Lite3TestPolicyRunnerONNX::OnEnter() {
    run_cnt_ = 0;
    if (backflip_) {
        last_action.setZero(12);
        previous_action_.setZero(12);
        phase_step = 0;
    }
    current_obs_.setZero(obs_dim_);
    std::cout << "[ONNX ENTER] PolicyRunner entered: " << policy_name_ << std::endl;
}

RobotAction Lite3TestPolicyRunnerONNX::GetRobotAction(const RobotBasicState& ro) {
    Vec3f base_omega       = ro.base_omega * omega_scale_;
    if (backflip_ && (ro.joint_pos.size() != act_dim_ || ro.joint_vel.size() != act_dim_))
        throw std::runtime_error("Expected 12 joint positions and velocities");
    for (int i = 0; i < act_dim_; ++i) {
        joint_pos_rl(i) = ro.joint_pos(robot2policy_idx[i]);
        joint_vel_rl(i) = ro.joint_vel(robot2policy_idx[i]) * dof_vel_scale_;
    }
    joint_pos_rl -= dof_pos_default_policy;

    current_obs_.setZero(obs_dim_);
    if (backflip_) {
        const double phi = M_PI * std::min(phase_step, 100) / 100.;
        current_obs_ << base_omega, ro.projected_gravity, joint_pos_rl, joint_vel_rl,
                        last_action, previous_action_, std::sin(phi), std::cos(phi),
                        std::sin(phi/2), std::cos(phi/2), std::sin(phi/4), std::cos(phi/4);
        if (!current_obs_.allFinite()) throw std::runtime_error("Non-finite backflip observation");
        current_obs_ = current_obs_.cwiseMax(-100.f).cwiseMin(100.f);
    } else {
        Vec3f projected_gravity = ro.base_rot_mat.inverse() * gravity_direction;
        Vec3f cmd_vel = ro.cmd_vel_normlized.cwiseProduct(max_cmd_vel_);
        current_obs_ << base_omega,
                        projected_gravity,
                        cmd_vel,
                        joint_pos_rl,
                        joint_vel_rl,
                        last_action;
    }

    ort_->Run(current_obs_, action);
    if (backflip_) {
        if (!action.allFinite()) throw std::runtime_error("Non-finite policy output");
        // 新动作进入历史，本次执行上一拍的动作。
        previous_action_ = last_action;
        last_action = action.cwiseMax(-100.f).cwiseMin(100.f);
        action = previous_action_;
    } else {
        last_action = action;
    }

    for (int i = 0; i < act_dim_; ++i) {
        tmp_action(i)  = action(policy2robot_idx[i]);
        tmp_action(i) *= action_scale_robot[i];
    }
    tmp_action += dof_pos_default_robot;

    ra.goal_joint_pos = tmp_action;
    ra.goal_joint_vel = VecXf::Zero(act_dim_);
    ra.tau_ff         = VecXf::Zero(act_dim_);
    ra.kp = kp_;
    ra.kd = kd_;
    ++run_cnt_;

    return ra;
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------
std::vector<int> Lite3TestPolicyRunnerONNX::generate_permutation(
    const std::vector<std::string>& from,
    const std::vector<std::string>& to,
    int default_index)
{
    std::unordered_map<std::string, int> idx_map;
    for (int i = 0; i < (int)from.size(); ++i)
        idx_map[from[i]] = i;

    std::vector<int> perm;
    for (const auto& name : to) {
        auto it = idx_map.find(name);
        perm.push_back(it != idx_map.end() ? it->second : default_index);
    }
    return perm;
}
