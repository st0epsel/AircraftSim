// Quad, Angle in C++: the sticks command roll and pitch angle, an outer loop turns the error
// into body rates, an inner loop holds these. It also runs on ArduPilot.
#include "flight_code.h"
using namespace flight_code;

class QuadAngle : public Controller {
    Param max_angle{"max_angle", 45.0f, 10.0f, 70.0f};   // [deg] at full stick
    Param max_yaw{"max_yaw", 200.0f, 30.0f, 600.0f};     // [deg/s] at full stick
    Param k_angle{"k_angle", 7.0f, 0.0f, 20.0f};         // [1/s] angle error to rate
    Param kp{"kp", 0.10f, 0.0f, 1.0f};
    Param ki{"ki", 0.15f, 0.0f, 2.0f};
    Param kp_yaw{"kp_yaw", 0.6f, 0.0f, 3.0f};
    Debug roll_error{"roll_error"};    // [rad]
    Debug pitch_error{"pitch_error"};  // [rad]

    static constexpr float RAD = 3.14159265f / 180.0f;
    float integral[3];

public:
    void reset(const Input &) override { integral[0] = integral[1] = integral[2] = 0.0f; }

    void update(const Input &in, Output &out) override {
        const float dt = in.time.dt;
        const float roll = in.attitude.euler[0], pitch = in.attitude.euler[1];
        roll_error = in.rc.roll * max_angle * RAD - roll;
        pitch_error = in.rc.pitch * max_angle * RAD - pitch;
        // Wanted change of the angles, then the body rates that produce it.
        const float roll_dot = limit(k_angle * roll_error.value, -7.0f, 7.0f);
        const float pitch_dot = limit(k_angle * pitch_error.value, -7.0f, 7.0f);
        const float yaw_dot = in.rc.yaw * max_yaw * RAD;
        const float want[3] = {
            roll_dot - sinf(pitch) * yaw_dot,
            cosf(roll) * pitch_dot + sinf(roll) * cosf(pitch) * yaw_dot,
            -sinf(roll) * pitch_dot + cosf(roll) * cosf(pitch) * yaw_dot,
        };
        float u[3];
        for (int i = 0; i < 3; i++) {
            const float error = want[i] - in.imu.gyro[i];
            integral[i] = in.rc.throttle < 0.03f ? 0.0f : limit(integral[i] + error * dt, -0.5f, 0.5f);
            u[i] = limit((i == 2 ? kp_yaw : kp) * error + ki * integral[i], -1.0f, 1.0f);
        }
        out.torque(u[0], u[1], u[2], in.rc.throttle);
    }
};
FLIGHT_CODE(QuadAngle, TORQUE, 400)
