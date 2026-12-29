// Quad, Acro in C++: the sticks command body rates, a PID per axis holds them.
// The same controller as quad_rate.py. It also runs on ArduPilot.
#include "flight_code.h"
using namespace flight_code;

class QuadRate : public Controller {
    Param max_rate{"max_rate", 400.0f, 50.0f, 1000.0f};  // [deg/s] at full stick
    Param kp{"kp", 0.10f, 0.0f, 1.0f};
    Param ki{"ki", 0.15f, 0.0f, 2.0f};
    Param kd{"kd", 0.0010f, 0.0f, 0.02f};
    Param kp_yaw{"kp_yaw", 0.6f, 0.0f, 3.0f};
    Debug roll_error{"roll_error"};

    static constexpr float PI_F = 3.14159265f;
    static constexpr float D_CUTOFF = 60.0f;  // [Hz] of the low-pass on the measured rate for D
    float integral[3];
    float slow[3];  // low-passed rates

public:
    void reset(const Input &) override {
        for (int i = 0; i < 3; i++) { integral[i] = 0.0f; slow[i] = 0.0f; }
    }

    void update(const Input &in, Output &out) override {
        const float sticks[3] = {in.rc.roll, in.rc.pitch, in.rc.yaw};
        const float dt = in.time.dt;
        const float a = 1.0f - expf(-2.0f * PI_F * D_CUTOFF * dt);
        float u[3];
        for (int i = 0; i < 3; i++) {
            const float error = sticks[i] * max_rate * PI_F / 180.0f - in.imu.gyro[i];
            if (in.rc.throttle < 0.03f) {  // on the ground nothing may add up
                integral[i] = 0.0f;
            } else {
                integral[i] = limit(integral[i] + error * dt, -0.5f, 0.5f);
            }
            const float before = slow[i];
            slow[i] += a * (in.imu.gyro[i] - slow[i]);
            const float rate_dot = (slow[i] - before) / dt;
            const float p = i == 2 ? kp_yaw : kp;
            const float d = i == 2 ? 0.0f : kd.value;
            u[i] = limit(p * error + ki * integral[i] - d * rate_dot, -1.0f, 1.0f);
            if (i == 0) { roll_error = error; }
        }
        out.torque(u[0], u[1], u[2], in.rc.throttle);
    }
};
FLIGHT_CODE(QuadRate, TORQUE, 400)
