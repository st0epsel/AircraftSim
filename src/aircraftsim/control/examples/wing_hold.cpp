// Aeroplane, roll and pitch hold in C++: the sticks command the angles, with gains that follow
// the airspeed. Throttle is the pilot's. It also runs on ArduPilot (Plane).
#include "flight_code.h"
using namespace flight_code;

class WingHold : public Controller {
    Param max_roll{"max_roll", 50.0f, 10.0f, 80.0f};     // [deg] at full stick
    Param max_pitch{"max_pitch", 20.0f, 5.0f, 45.0f};    // [deg] at full stick
    Param cruise{"cruise", 20.0f, 5.0f, 80.0f};          // [m/s] at which the gains count as given
    Param k_roll{"k_roll", 0.8f, 0.0f, 5.0f};
    Param d_roll{"d_roll", 0.08f, 0.0f, 1.0f};
    Param k_pitch{"k_pitch", 1.0f, 0.0f, 5.0f};
    Param i_pitch{"i_pitch", 0.6f, 0.0f, 5.0f};
    Param d_pitch{"d_pitch", 0.12f, 0.0f, 1.0f};
    Param d_yaw{"d_yaw", 0.1f, 0.0f, 1.0f};
    Debug roll_error{"roll_error"};    // [rad]
    Debug pitch_error{"pitch_error"};  // [rad]

    static constexpr float RAD = 3.14159265f / 180.0f;
    float integral;

public:
    void reset(const Input &) override { integral = 0.0f; }

    void update(const Input &in, Output &out) override {
        // A surface turns the aircraft with the square of the speed.
        const float v = fmaxf(in.airspeed.speed, 0.5f * cruise);
        const float scale = limit(cruise * cruise / (v * v), 0.2f, 3.0f);
        roll_error = in.rc.roll * max_roll * RAD - in.attitude.euler[0];
        pitch_error = in.rc.pitch * max_pitch * RAD - in.attitude.euler[1];
        const float aileron = scale * (k_roll * roll_error.value - d_roll * in.imu.gyro[0]);
        const float elevator = scale * (k_pitch * pitch_error.value + integral - d_pitch * in.imu.gyro[1]);
        if (fabsf(elevator) < 1.0f && in.position.height > 2.0f) {  // not at the stop, not on the ground
            integral = limit(integral + i_pitch * pitch_error.value * in.time.dt, -0.5f, 0.5f);
        }
        // Against yaw that doesn't belong to the turn.
        const float turn = 9.81f * sinf(in.attitude.euler[0]) / v;
        const float rudder = in.rc.yaw - scale * d_yaw * (in.imu.gyro[2] - turn);
        out.torque(limit(aileron, -1.0f, 1.0f), limit(elevator, -1.0f, 1.0f), limit(rudder, -1.0f, 1.0f), in.rc.throttle);
    }
};
FLIGHT_CODE(WingHold, TORQUE, 50)
