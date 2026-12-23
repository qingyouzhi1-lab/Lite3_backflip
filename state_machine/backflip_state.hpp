// Copyright (c) 2026-2027 zh
// Lite3 单次后空翻，按运动主机时间驱动策略并检查支撑、翻转和落地。
#pragma once

#include "state_base.h"
#include "lite3_test_policy_runner_onnx.h"
#include <algorithm>
#include <chrono>
#include <fstream>

class BackflipState : public StateBase {
    using Clock = std::chrono::steady_clock;
    std::unique_ptr<Lite3TestPolicyRunnerONNX> policy_;
    RobotBasicState obs_;
    VecXf force_, goal_, target_;
    MatXf stand_cmd_;
    Clock::time_point last_feedback_;
    double start_, last_, next_policy_, stable_since_;
    int32_t imu_stamp_;
    bool imu_fresh_;
    double imu_updated_;
    float angle_;
    double supported_;
    bool pushing_, airborne_, inverted_, landed_, done_;
    const char* fault_ = nullptr;
    const char* prep_issue_ = nullptr;
    // 15000 从准备期首帧开始推理。仅接管的前四个策略周期保留站立指令过渡。
    static constexpr double policy_dt_ = 0.02, prep_time_ = 1.0, blend_time_ = 4 * policy_dt_;

    // 每腿顺序为 HipX、HipY、Knee，限值与训练的 lite3_hardware.py 对齐。
    const Vec3f lower_ = Vec3f(-24, -200, 34.5f) * (M_PI / 180.);
    const Vec3f upper_ = Vec3f(24, 20, 156) * (M_PI / 180.);
    const Vec3f speed_{26.16f, 26.1f, 17.1f};
    const Vec3f torque_{24, 24, 36};

    bool ReadFeedback() {
        obs_.base_rpy = ri_ptr_->GetImuRpy();
        // 实机 SDK 以度每秒返回，训练使用弧度每秒。
        obs_.base_omega = ri_ptr_->GetImuOmega() * (M_PI / 180.);
        obs_.joint_pos = ri_ptr_->GetJointPosition();
        obs_.joint_vel = ri_ptr_->GetJointVelocity();
        obs_.joint_tau = ri_ptr_->GetJointTorque();
        force_ = ri_ptr_->GetContactForce().cwiseAbs();
        if (!obs_.base_rpy.allFinite() || !obs_.base_omega.allFinite() || !force_.allFinite() ||
            !obs_.joint_pos.allFinite() || !obs_.joint_vel.allFinite() || !obs_.joint_tau.allFinite()) return false;
        obs_.projected_gravity = RmToProjectedGravity(RpyToRm(obs_.base_rpy));
        for (int i = 0; i < 12; ++i) {
            int j = i % 3;
            // 关闭实际关节角度越界中断，保留速度和力矩限幅检查。
            if (std::abs(obs_.joint_vel[i]) > speed_[j] || std::abs(obs_.joint_tau[i]) > torque_[j]) return false;
        }
        return true;
    }

    static constexpr double stable_window_ = 0.10;
    static constexpr float contact_threshold_ = 5.f;

    bool StablePose() const {
        const auto home = Vec3f(.02f, -.77f, 1.54f);
        return (obs_.joint_pos - home.replicate(4, 1)).cwiseAbs().maxCoeff() <= .30f &&
               -obs_.projected_gravity.z() > 0.9f &&
               obs_.base_omega.norm() < 1.f && obs_.joint_vel.cwiseAbs().maxCoeff() < 2.f;
    }

    const char* PhaseFault(double t, double dt) {
        const auto& g = obs_.projected_gravity;
        const auto& omega = obs_.base_omega;
        const auto contact = force_.array() > contact_threshold_;
        // 训练从 0.50 s 开始蹬地，0.75 s 结束。后足支撑且前足抬起才允许向后转。
        if (!pushing_ && t >= 0.50 && t < 0.75 && !contact.head(2).any() &&
            contact.tail(2).all() && omega.y() < 0) pushing_ = true;
        // 已关闭起跳前四足接触力归零保护（lost all support before push）。
        if (t >= 0) angle_ -= std::clamp(omega.y(), -20.f, 20.f) * dt;
        if (pushing_ && !contact.any()) airborne_ = true;
        if (airborne_ && g.z() > 0) inverted_ = true;
        // 经过倒立后累计三足支撑时间以确认落地，已关闭落地后失撑中断。
        supported_ = (inverted_ && contact.count() >= 3) ? supported_ + dt : 0.;
        if (inverted_ && supported_ >= 0.03 && -g.z() > 0.9f && angle_ >= 5.8f) landed_ = true;
        if (t >= 0.75 && !airborne_) return "takeoff timeout";
        if (t >= 1.0 && !inverted_) return "inversion timeout";
        if (t >= 1.4 && !landed_) return "landing timeout";
        if (angle_ > 2 * M_PI + 0.26) return "excess rotation";
        // 已关闭 Roll ±30°、Pitch ±45° 及空中姿态偏差（rotation tracking error）保护。
        return nullptr;
    }

    void Abort(const char* reason) {
        fault_ = reason;
    }

public:
    BackflipState(RobotType type, std::shared_ptr<ControllerData> data):
        StateBase(type, "backflip", data) {
        const auto path = GetAbsPath() + "/../policy/ppo/lite3_backflip.onnx";
        if (!std::ifstream(path)) {
            std::cerr << "Backflip unavailable: missing " << path << std::endl;
            return;
        }
        try {
            policy_ = std::make_unique<Lite3TestPolicyRunnerONNX>(path, true);
        } catch (const std::exception& e) {
            std::cerr << "Backflip unavailable: " << e.what() << std::endl;
        }
    }

    const char* Fault() const { return fault_; }

    bool Ready() {
        if (!policy_) {
            std::cerr << "Space rejected: backflip policy unavailable" << std::endl;
            return false;
        }
        if (ri_ptr_->GetImuTimestampMs() == 0 || !ReadFeedback() ||
            !StablePose() || force_.minCoeff() <= contact_threshold_) {
            std::cerr << "Space rejected: check IMU, joints and four-foot support" << std::endl;
            return false;
        }
        // 站稳后速度目标和前馈均为零，只接受有效的上一帧站立指令。
        stand_cmd_ = ri_ptr_->GetJointCommand();
        if (stand_cmd_.rows() != 12 || stand_cmd_.cols() != 5 || !stand_cmd_.allFinite() ||
            !stand_cmd_.rightCols(2).isZero(1e-6f) || (stand_cmd_.col(0).array() <= 0).any() ||
            (stand_cmd_.col(2).array() < 0).any() ||
            (stand_cmd_.col(1).array() < lower_.replicate(4, 1).array()).any() ||
            (stand_cmd_.col(1).array() > upper_.replicate(4, 1).array()).any()) {
            std::cerr << "Space rejected: invalid stand command" << std::endl;
            return false;
        }
        return true;
    }

    void OnEnter() override {
        msfb_.UpdateCurrentState(RobotMotionState::Backflip);
        uc_ptr_->SetMotionStateFeedback(msfb_);
        policy_->OnEnter();
        pushing_ = airborne_ = inverted_ = landed_ = done_ = false;
        fault_ = prep_issue_ = nullptr;
        angle_ = 0;
        supported_ = 0;
        target_ = goal_ = stand_cmd_.col(1);
        last_feedback_ = Clock::now();
        stable_since_ = last_ = next_policy_ = ri_ptr_->GetInterfaceTimeStamp();
        imu_fresh_ = false;
        imu_stamp_ = ri_ptr_->GetImuTimestampMs();
        imu_updated_ = last_;
        start_ = last_ + prep_time_;  // 先在相位零运行一秒，建立历史并调整到策略站姿。
    }

    void OnExit() override {}

    bool FeedbackExpired() const {
        return Clock::now() - last_feedback_ >= std::chrono::milliseconds(20);
    }

    void Run() override {
        double now = ri_ptr_->GetInterfaceTimeStamp();
        double t = now - start_, dt = now - last_;
        if (FeedbackExpired() || !std::isfinite(dt) || dt < 0 || dt >= 0.02 - 1e-6)
            return Abort("feedback timeout");
        if (dt == 0) return;
        last_feedback_ = Clock::now();
        last_ = now;
        if (LoseControlJudge()) return;
        const auto stamp = ri_ptr_->GetImuTimestampMs();
        if (stamp == 0 || stamp < imu_stamp_) return Abort("invalid IMU timestamp");
        if (stamp != imu_stamp_) {
            imu_fresh_ = true;
            imu_updated_ = now;
            imu_stamp_ = stamp;
        }
        if (now - imu_updated_ >= 0.02 - 1e-6) return Abort("IMU timeout");
        // 保持上一条站立指令，直到收到新的 IMU 帧。
        if (!imu_fresh_) return;
        if (!ReadFeedback()) return Abort("invalid feedback or joint limit");
        if (const char* fault = PhaseFault(t, dt)) return Abort(fault);
        // 放宽准备阶段支撑检查：准备及动作期不因瞬时失撑重置稳定计时，落地恢复仍检查四足支撑。
        const bool support_ok = !landed_ || (force_.array() > contact_threshold_).all();
        if (!support_ok || !StablePose()) {
            stable_since_ = now;
            if (next_policy_ <= start_ + 1e-6) {
                prep_issue_ = !support_ok
                    ? "unstable before launch: foot support"
                    : "unstable before launch: stance, tilt or speed";
            }
        }
        if (t >= 3. - 1e-6) {
            if (!landed_ || now - stable_since_ < stable_window_) return Abort("unstable landing");
            done_ = true;
            return;
        }
        if (now + 1e-6 >= next_policy_) {
            policy_->phase_step = std::max(0, int(std::round((next_policy_ - start_) / policy_dt_)));
            if (policy_->phase_step == 0 && next_policy_ >= start_ - 1e-6 && now - stable_since_ < stable_window_)
                return Abort(prep_issue_ ? prep_issue_ : "unstable before launch");
            try {
                goal_ = policy_->GetRobotAction(obs_).goal_joint_pos;
            } catch (const std::exception&) {
                return Abort("policy inference failed");
            }
            next_policy_ += policy_dt_;
        }
        // 限速和降扭在插值之后执行。
        float u = std::clamp((t + prep_time_) / blend_time_, 0., 1.);
        float w = u * u * (3.f - 2.f * u);
        MatXf cmd = MatXf::Zero(12, 5);
        for (int i = 0; i < 12; ++i) {
            int j = i % 3;
            float step = 13.5f * dt;
            float goal = std::clamp(goal_[i], lower_[j], upper_[j]);
            goal = (1.f - w) * stand_cmd_(i, 1) + w * goal;
            float kp = (1.f - w) * stand_cmd_(i, 0) + w * 20.f;
            float kd = (1.f - w) * stand_cmd_(i, 2) + w * 0.7f;
            target_[i] += std::clamp(goal - target_[i], -step, step);
            // 按速度降扭，并同比缩放两项增益，使当前反馈下的估算 PD 力矩不超限。
            float dq = obs_.joint_vel[i];
            float cap = torque_[j] * std::clamp((speed_[j] - std::abs(dq)) / (speed_[j] - 13.5f), 0.f, 1.f);
            float tau = kp * (target_[i] - obs_.joint_pos[i]) - kd * dq;
            float scale = std::abs(tau) > cap ? cap / std::abs(tau) : 1.f;
            cmd.row(i) << kp * scale, target_[i], kd * scale, 0.f, 0.f;
        }
        if (!cmd.allFinite() || FeedbackExpired()) return Abort("invalid or late command");
        if (!LoseControlJudge()) ri_ptr_->SetJointCommand(cmd);
    }

    bool LoseControlJudge() override {
        return fault_ || uc_ptr_->GetUserCommand().target_mode == int(RobotMotionState::JointDamping);
    }
    StateName GetNextStateName() override { return done_ ? kStandUp : kBackflip; }
};
