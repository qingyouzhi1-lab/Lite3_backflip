// Copyright (c) 2026-2027 zh
// MuJoCo 进程内调用官方策略类，接口仅收发仿真数组。
#if !defined(BUILD_SIMULATION) || !defined(LITE3_BACKFLIP_SIM)
#error "Simulation only"
#endif
#include "rl_control_state_onnx.hpp"

static std::unique_ptr<Lite3TestPolicyRunnerONNX> runner;

extern "C" int start_policy(const char* path) {
    try {
        runner = std::make_unique<Lite3TestPolicyRunnerONNX>(path, true);
        runner->OnEnter();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return -1;
    }
}

extern "C" int backflip_step_v2(const double* state, int phase, int rotating, float* out) {
    if (!runner || !Eigen::Map<const VecXd>(state, 33).allFinite()) return -1;
    try {
        RobotBasicState ro;
        ro.base_rpy = Eigen::Map<const Vec3d>(state).cast<float>();
        if (!ro.base_rpy.allFinite()) return -1;
        if (!rotating && RLControlStateONNX::PostureUnsafeCheck(ro.base_rpy)) return 1;
        ro.base_omega = Eigen::Map<const Vec3d>(state + 3).cast<float>();
        ro.projected_gravity = Eigen::Map<const Vec3d>(state + 6).cast<float>();
        ro.joint_pos = Eigen::Map<const VecXd>(state + 9, 12).cast<float>();
        ro.joint_vel = Eigen::Map<const VecXd>(state + 21, 12).cast<float>();
        runner->phase_step = phase;
        auto cmd = runner->GetRobotAction(ro);
        Eigen::Map<MatXf> result(out, 12, 5);
        result = cmd.ConvertToMat();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return -1;
    }
}
