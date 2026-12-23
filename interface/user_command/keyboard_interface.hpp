#pragma once

#include "user_command_interface.h"
#include "custom_types.h"
#include <atomic>
#include <cerrno>
#include <chrono>
#include <mutex>
#include <poll.h>
#include <stdexcept>
#include <cstdio>
#include <functional>
#include <termios.h>

#define AXIS_STEP 0.1

using namespace interface;
using namespace types;

class KeyboardInterface : public UserCommandInterface
{
private:
    UserCommand usr_cmd_;
    // MotionStateFeedback msfb_;
    std::atomic<bool> start_thread_flag_{false};
    std::thread kb_thread_;
    std::mutex mtx_;
#ifndef BUILD_SIMULATION
    bool space_armed_ = false;
    std::chrono::steady_clock::time_point space_deadline_;
#endif
    
    void ClipNumber(float &num, float low, float up){
        if(low > up) std::cerr << "error clip" << std::endl;
        if(num < low) num = low;
        if(num > up) num = up;
    }

    double GetCurrentTimeStamp(){
        static timespec startup_timestamp;
        timespec now_timestamp;
        if (startup_timestamp.tv_sec + startup_timestamp.tv_nsec == 0) {
            clock_gettime(CLOCK_MONOTONIC,&startup_timestamp);
        }
        clock_gettime(CLOCK_MONOTONIC,&now_timestamp);
        return (now_timestamp.tv_sec-startup_timestamp.tv_sec)*1e3 
            + (now_timestamp.tv_nsec-startup_timestamp.tv_nsec)/1e6;
    }

public:
    KeyboardInterface(){
        if (!isatty(STDIN_FILENO)) throw std::runtime_error("Keyboard control requires an interactive terminal");
        std::memset(&usr_cmd_, 0, sizeof(usr_cmd_));
        std::cout << "Using Keyboard Command Interface" << std::endl;
    }
    ~KeyboardInterface(){ Stop(); }

    virtual void Start(){
        start_thread_flag_ = true;
        kb_thread_ = std::thread(std::bind(&KeyboardInterface::Run, this));
    }
    virtual void Stop(){
        start_thread_flag_ = false;
        if (kb_thread_.joinable()) kb_thread_.join();
    }
    virtual UserCommand GetUserCommand() override {
        std::lock_guard<std::mutex> lock(mtx_);
#ifndef BUILD_SIMULATION
        // 运动主机反馈中断时，不能在恢复后执行过期的空格请求。
        if (msfb_.current_state == RobotMotionState::StandReady &&
            usr_cmd_.target_mode == RobotMotionState::Backflip &&
            std::chrono::steady_clock::now() >= space_deadline_) usr_cmd_.target_mode = RobotMotionState::StandReady;
#endif
        return usr_cmd_;
    }

    virtual void SetMotionStateFeedback(const MotionStateFeedback& msfb){
        std::lock_guard<std::mutex> lock(mtx_);
#ifndef BUILD_SIMULATION
        // 状态切换与按键可能交错。阻尼请求保持到阻尼结束，站稳反馈不清除已收到的行走或趴下请求。
        const bool damping = usr_cmd_.target_mode == RobotMotionState::JointDamping &&
            !(msfb_.current_state == RobotMotionState::JointDamping && msfb.current_state == RobotMotionState::WaitingForStand);
        const bool stand_command = msfb.current_state == RobotMotionState::StandReady &&
            (usr_cmd_.target_mode == RobotMotionState::RLControlMode || usr_cmd_.target_mode == RobotMotionState::LieDown);
        msfb_ = msfb;
        if (damping || stand_command) return;
#else
        msfb_ = msfb;
#endif
        usr_cmd_.target_mode = msfb.current_state;
    }


    void Run(){
        struct termios oldt, newt;
        if (tcgetattr(STDIN_FILENO, &oldt) != 0) {
            std::cerr << "Cannot read terminal settings" << std::endl;
            return;
        }
        newt = oldt;
        newt.c_lflag &= ~(ICANON | ECHO);
        newt.c_cc[VMIN] = 1;
        newt.c_cc[VTIME] = 0;
        if (tcsetattr(STDIN_FILENO, TCSANOW, &newt) != 0) {
            std::cerr << "Cannot set terminal mode" << std::endl;
            return;
        }

        pollfd terminal{STDIN_FILENO, POLLIN, 0};
        char input;
        double forward_time_record = GetCurrentTimeStamp();
        double side_time_record = GetCurrentTimeStamp();
        double turnning_time_record = GetCurrentTimeStamp();
        std::cout << "Start Keyboard Listening" << std::endl;
        while (start_thread_flag_) {
            // 即使没有新按键，也要检查三个速度指令是否已超时。
            int ready = poll(&terminal, 1, 10);
            if (ready < 0 && errno == EINTR) continue;
            if (ready < 0 || (terminal.revents & (POLLHUP | POLLERR | POLLNVAL)) ||
                (ready > 0 && read(STDIN_FILENO, &input, 1) != 1)) {
                std::lock_guard<std::mutex> lock(mtx_);
                usr_cmd_ = {};
                usr_cmd_.target_mode = int(RobotMotionState::JointDamping);
                break;
            }
            double current_time = GetCurrentTimeStamp();
            std::lock_guard<std::mutex> lock(mtx_);
            if(current_time - forward_time_record > 300.) usr_cmd_.forward_vel_scale = 0;
            if(current_time - side_time_record > 300.) usr_cmd_.side_vel_scale = 0;
            if(current_time - turnning_time_record > 300.) usr_cmd_.turnning_vel_scale = 0;
            if(ready > 0){
                if(input == 'r'){
#ifndef BUILD_SIMULATION
                    usr_cmd_ = {};
#endif
                    usr_cmd_.target_mode = int(RobotMotionState::JointDamping);
                }
#ifndef BUILD_SIMULATION
                // 等待起立时没有阻尼状态切换，允许 z 再次起立。
                if (usr_cmd_.target_mode == RobotMotionState::JointDamping &&
                    !(msfb_.current_state == RobotMotionState::WaitingForStand && input == 'z')) continue;
                // 终端没有松键事件。空格只消耗一次许可，按住不重触发，站稳后按 z 再次允许。
                if (input == ' ') {
                    if (space_armed_ && msfb_.current_state == RobotMotionState::StandReady &&
                        usr_cmd_.target_mode == RobotMotionState::StandReady) {
                        space_deadline_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
                        usr_cmd_.target_mode = RobotMotionState::Backflip;
                    }
                    space_armed_ = false;
                    continue;
                }
                if (input == 'z' && (msfb_.current_state == RobotMotionState::WaitingForStand ||
                                     usr_cmd_.target_mode == RobotMotionState::StandReady)) space_armed_ = true;
#endif
                // usr_cmd_.down_shift = false;
                // usr_cmd_.up_shift = false;
                switch(msfb_.current_state) {
                    case RobotMotionState::WaitingForStand:
                        if(input=='z'){
                            usr_cmd_.target_mode = int(RobotMotionState::StandingUp);
                        }
                    break;
                    case RobotMotionState::StandingUp:
                    case RobotMotionState::StandReady:
                        if(input=='c'){
                            usr_cmd_.target_mode = int(RobotMotionState::RLControlMode);
                        }else if(input=='x' || input=='X'){
                            usr_cmd_.target_mode = int(RobotMotionState::LieDown);
                        }
                    break;
                    case RobotMotionState::RLControlMode:
                        if(input=='x' || input=='X'){
                            usr_cmd_.target_mode = int(RobotMotionState::LieDown);
                        }
                        if(input=='w') {
                            usr_cmd_.forward_vel_scale+=AXIS_STEP;
                            forward_time_record = current_time;
                        }  
                        else if(input=='s') {
                            usr_cmd_.forward_vel_scale-=AXIS_STEP;
                            forward_time_record = current_time;
                        }

                        if(input=='a') {
                            usr_cmd_.side_vel_scale+=AXIS_STEP;
                            side_time_record = current_time;
                        }
                        else if(input=='d') {
                            usr_cmd_.side_vel_scale-=AXIS_STEP;
                            side_time_record = current_time;
                        }
                        
                        if(input=='q') {
                            usr_cmd_.turnning_vel_scale+=AXIS_STEP;
                            turnning_time_record = current_time;
                        }
                        else if(input=='e') {
                            usr_cmd_.turnning_vel_scale-=AXIS_STEP;
                            turnning_time_record = current_time;
                        }

                        ClipNumber(usr_cmd_.forward_vel_scale, -1., 1.);
                        ClipNumber(usr_cmd_.side_vel_scale, -1., 1.);
                        ClipNumber(usr_cmd_.turnning_vel_scale, -1., 1.);
                    break;
                    default:
                        break;
                }
            }
        }
        tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
    }

};

