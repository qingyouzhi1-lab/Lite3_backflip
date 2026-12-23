// Copyright (c) 2026-2027 zh
// 用合成反馈验证单次翻转和保护，不链接运动 SDK。
// 用法：在仓库根目录运行 bash tests/check_backflip.sh。
#include <limits.h>
#include <cassert>
#include "backflip_state.hpp"
#include "standup_state.hpp"

MotionStateFeedback StateBase::msfb_;

struct Commands : UserCommandInterface {
    UserCommand command{};
    void Start() override {}
    void Stop() override {}
    UserCommand GetUserCommand() override { return command; }
    void SetMotionStateFeedback(const MotionStateFeedback& f) override {
        command.target_mode = f.current_state;
    }
};

struct Robot : RobotInterface {
    Robot(): RobotInterface("test", 12) {}
    double now = 0;
    int writes = 0;
    bool frozen = false;
    float knee = 1.54f;
    Vec3f rpy = Vec3f::Zero(), rate = Vec3f::Zero();
    VecXf force = VecXf::Constant(4, 20), velocity = VecXf::Zero(12);
    void Start() override {}
    void Stop() override {}
    int32_t GetImuTimestampMs() override { return frozen ? 1 : 1 + int(std::round(now*1000)); }
    double GetInterfaceTimeStamp() override { return now; }
    VecXf GetJointPosition() override { return Vec3f(.02f,-.77f,knee).replicate(4,1); }
    VecXf GetJointVelocity() override { return velocity; }
    VecXf GetJointTorque() override { return VecXf::Zero(12); }
    Vec3f GetImuRpy() override { return rpy; }
    Vec3f GetImuAcc() override { return Vec3f::Zero(); }
    Vec3f GetImuOmega() override { return rate; }
    VecXf GetContactForce() override { return force; }
    void SetJointCommand(Eigen::Matrix<float,Eigen::Dynamic,5> input) override {
        assert(input.allFinite() && input.rows()==12);
        joint_cmd_ = input;
        ++writes;
    }
};

int main(int argc, char**) {
    auto data = std::make_shared<ControllerData>();
    auto r = std::make_shared<Robot>();
    auto u = std::make_shared<Commands>();
    data->ri_ptr = r;
    data->uc_ptr = u;
    data->cp_ptr = std::make_shared<ControlParameters>(Lite3);
    BackflipState flip(Lite3, data);
    StandUpState stand(Lite3, "stand", data);
    if (argc > 1) {
        assert(!flip.Ready() && r->writes==0);
        return 0;
    }
    stand.OnEnter();
    stand.Run();
    assert(stand.GetNextStateName()==kStandUp);
    r->now = 3.1;
    stand.Run();
    assert(stand.GetNextStateName()==kStandUp && u->command.target_mode==StandReady);
    u->command.target_mode = Backflip;
    assert(stand.GetNextStateName()==kBackflip);
    r->force.setZero();
    assert(!flip.Ready());
    r->force.setConstant(20);
    r->knee = 2.6f;
    assert(!flip.Ready());
    r->knee = 1.54f;
    r->rpy.x()=NAN;
    assert(!flip.Ready());
    r->rpy.setZero();

    const MatXf stand_cmd = r->joint_cmd_;
    r->joint_cmd_(0,1) = NAN;
    assert(!flip.Ready());
    r->joint_cmd_ = stand_cmd;
    r->joint_cmd_(0,1) = 0.6f;
    assert(!flip.Ready());

    auto begin = [&](){
        r->joint_cmd_ = stand_cmd;
        r->now=0; r->rate.setZero(); r->rpy.setZero(); r->velocity.setZero(); r->force.setConstant(20);
        assert(flip.Ready());
        flip.OnEnter();
        int writes = r->writes;
        flip.Run();
        assert(!flip.LoseControlJudge() && r->writes==writes);
    };
    auto abort = [&](){
        int writes = r->writes;
        flip.Run();
        assert(flip.LoseControlJudge() && r->writes==writes);
    };
    // 接管仅占前四个策略周期，随后保持策略增益直至准备结束。
    begin();
    VecXf prev = stand_cmd.col(1);
    for (int i = 1; i <= 1000; ++i) {
        r->now = i * .001;
        flip.Run();
        assert(!flip.LoseControlJudge());
        const auto& cmd = r->joint_cmd_;
        assert((cmd.col(1) - prev).cwiseAbs().maxCoeff() <= .013501f);
        if (i == 1) {
            constexpr float u = 1.f / 80.f;
            constexpr float w = u * u * (3.f - 2.f * u);
            assert(cmd.col(1).isApprox((1.f - w) * prev + w * r->GetJointPosition()));
        }
        if (i == 40) {
            assert(std::abs(cmd(0,0) - 60.f) < 1e-4f && std::abs(cmd(0,2) - 1.6f) < 1e-4f);
            assert(cmd.col(1).isApprox(.5f * (stand_cmd.col(1) + r->GetJointPosition())));
        }
        if (i >= 80) {
            assert(cmd.col(0).isConstant(20.f) && cmd.col(2).isConstant(.7f));
            assert(cmd.col(1).isApprox(r->GetJointPosition()));
        }
        prev = cmd.col(1);
    }
    // 临近限速时，插值后的增益仍须服从降扭曲线。
    begin(); r->now = .001; r->velocity[2] = 17.f;
    flip.Run();
    assert(!flip.LoseControlJudge());
    const auto& c = r->joint_cmd_;
    assert(std::abs(c(2,0) * (c(2,1) - r->knee) - c(2,2) * 17.f) <= 1.001f);
    // 准备期支撑检查已放宽，瞬时或连续单/双足失撑不中断准备。
    auto check_prep = [&](int foot, int first, int second, int skipped) {
        begin();
        for (int i = 1; i <= 1000; ++i) {
            if (i == skipped) continue;
            r->now = i * .001;
            r->force.setConstant(20);
            if (i == first || i == second) {
                if (foot < 0) r->force.head(2).setZero();
                else r->force[foot] = 0.f;
            }
            flip.Run();
            assert(!flip.LoseControlJudge());
        }
    };
    check_prep(0, 950, 0, 0);
    check_prep(0, 950, 951, 0);
    check_prep(-1, 950, 0, 0);
    check_prep(2, 950, 0, 0);
    check_prep(0, 1000, 0, 0);
    begin(); r->now=.02; abort();
    begin(); r->frozen=true;
    const int before_freeze = r->writes;
    for (int i=1; i<20; ++i) {r->now=i*.001; flip.Run(); assert(!flip.LoseControlJudge());}
    assert(r->writes==before_freeze);
    r->now=.020; abort(); r->frozen=false;
    begin(); std::this_thread::sleep_for(std::chrono::milliseconds(23)); abort();
    begin(); r->now=.001; u->command.target_mode=JointDamping; abort();
    begin(); r->now=.001; r->velocity[2]=18; abort();
    // 已关闭：起跳前足端接触力归零、Roll/Pitch 倾角保护、实际关节角度越界中断。
    begin(); r->now=.001; r->force.setZero(); flip.Run(); assert(!flip.LoseControlJudge());
    begin(); r->now=.001; r->rpy.x()=.6; flip.Run(); assert(!flip.LoseControlJudge());
    begin(); r->now=.001; r->rpy.y()=.9; flip.Run(); assert(!flip.LoseControlJudge());
    begin(); r->now=.001; r->knee=2.9f; flip.Run(); assert(!flip.LoseControlJudge()); r->knee=1.54f;
    begin();
    for(int i=1;i<=1751 && !flip.LoseControlJudge();++i) {r->now=i*.001; flip.Run();}
    assert(flip.LoseControlJudge());

    // 两段相同的合成翻转，第一段模拟触地后短暂失撑（落地后失撑中断已关闭）。
    for (bool bounce : {true,false}) {
        begin();
        for (int i=1; i<=4001; ++i) {
            r->now=i*.001;
            if(i==1510) r->force.head(2).setZero();
            if(i==1610) r->force.setZero();
            if(i==1930) r->force.setConstant(20);
            if(bounce && i>=2080 && i<2130) r->force.setZero();
            if(bounce && i==2130) r->force.setConstant(20);
            r->rate.y()=(i>=1510 && i<1910) ? -900.f : 0.f;
            const double angle = -2*M_PI*std::clamp((i-1509)/400.,0.,1.);
            r->rpy.y() = std::asin(std::sin(angle));
            r->rpy.x() = r->rpy.z() = std::cos(angle) < 0 ? M_PI : 0;
            flip.Run();
            assert(!flip.LoseControlJudge());
            if (flip.GetNextStateName()==kStandUp) {
                assert(i==4000);
                break;
            }
        }
        assert(!flip.LoseControlJudge() && flip.GetNextStateName()==kStandUp);
    }
    stand.OnEnter();
    stand.Run();
    assert(r->joint_cmd_.col(1).isApprox(r->GetJointPosition()));
    std::cout << "PASS: stand, feedback, support, speed, damping, rotation, landing and recovery" << std::endl;
}
