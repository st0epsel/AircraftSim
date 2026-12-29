// What ArduPilot knows, as the channels of flight_code.h, and the parameters of the flight code
// as ArduPilot parameters. Used by the adapters for Copter and Plane. Placed by install.py.
#pragma once

#include <AP_AHRS/AP_AHRS.h>
#include <AP_BattMonitor/AP_BattMonitor.h>
#include <AP_HAL/AP_HAL.h>
#include <AP_Math/AP_Math.h>
#include <AP_Param/AP_Param.h>

#include "flight_code.h"

namespace flight_code {

static constexpr uint8_t AP_PARAMS = 16;  // P1..P16: the Params of the flight code, in their order

// Time, sensors and estimates. The caller fills `rc`; course and obstacles stay inactive.
class Inputs {
public:
    Input in{};

    void restart() { _start_us = _last_us = AP_HAL::micros64(); }

    void update(float loop_dt) {
        const uint64_t now = AP_HAL::micros64();
        const float dt = (now - _last_us) * 1.0e-6f;
        in.time.t = (now - _start_us) * 1.0e-6f;
        // The first update and one after a pause must not look like a long step.
        in.time.dt = (dt < 0.2f * loop_dt || dt > 5.0f * loop_dt) ? loop_dt : dt;
        _last_us = now;

        AP_AHRS &ahrs = AP::ahrs();
        set(in.imu.gyro, ahrs.get_gyro_latest());
        set(in.imu.accel, ahrs.get_accel() - ahrs.get_accel_bias());
        Quaternion q;
        if (ahrs.get_quaternion(q)) {
            in.attitude.quat[0] = q.q1; in.attitude.quat[1] = q.q2;
            in.attitude.quat[2] = q.q3; in.attitude.quat[3] = q.q4;
        }
        in.attitude.euler[0] = ahrs.get_roll_rad();
        in.attitude.euler[1] = ahrs.get_pitch_rad();
        in.attitude.euler[2] = ahrs.get_yaw_rad();

        // Without a position estimate the last values stay.
        Vector3f v;
        if (ahrs.get_relative_position_NED_origin_float(v)) { set(in.position.ned, v); }
        float down;
        ahrs.get_relative_position_D_home(down);
        in.position.height = -down;  // above home, not above the ground below
        if (ahrs.get_velocity_NED(v)) { set(in.velocity.ned, v); }
        float speed;
        if (ahrs.airspeed_TAS(speed)) { in.airspeed.speed = speed; }

#if AP_BATTERY_ENABLED
        const AP_BattMonitor &battery = AP::battery();
        in.battery.voltage = battery.voltage();
        float amps;
        in.battery.current = battery.current_amps(amps) ? amps : 0.0f;
        uint8_t percent;
        in.battery.charge = battery.capacity_remaining_pct(percent) ? percent * 0.01f : 0.0f;
#endif
    }

private:
    uint64_t _start_us = 0, _last_us = 0;
    static void set(float (&to)[3], const Vector3f &from) { to[0] = from.x; to[1] = from.y; to[2] = from.z; }
};

// The values in the file are the defaults; a parameter set by the user wins, within its limits.
inline void params_begin(AP_Float (&p)[AP_PARAMS]) {
    uint8_t i = 0;
    for (Param *q = Param::first(); q != nullptr && i < AP_PARAMS; q = q->next) { p[i++].set_default(q->value); }
}
inline void params_apply(AP_Float (&p)[AP_PARAMS]) {
    uint8_t i = 0;
    for (Param *q = Param::first(); q != nullptr && i < AP_PARAMS; q = q->next, i++) {
        const float v = p[i].get();
        if (!isnan(v)) { q->value = limit(v, q->low, q->high); }
    }
}

inline bool usable(const Output &out) {
    for (uint8_t i = 0; i < 4; i++) {
        if (isnan(out.value[i]) || isinf(out.value[i])) { return false; }
    }
    return true;
}

}  // namespace flight_code

// The parameter table of both adapters. SRC and ANGLE have the numbers 1 and 2.
#define FLIGHT_CODE_PARAMS(CLASS)                                                       \
    AP_GROUPINFO("P1", 3, CLASS, _p[0], 0),    AP_GROUPINFO("P2", 4, CLASS, _p[1], 0),   \
    AP_GROUPINFO("P3", 5, CLASS, _p[2], 0),    AP_GROUPINFO("P4", 6, CLASS, _p[3], 0),   \
    AP_GROUPINFO("P5", 7, CLASS, _p[4], 0),    AP_GROUPINFO("P6", 8, CLASS, _p[5], 0),   \
    AP_GROUPINFO("P7", 9, CLASS, _p[6], 0),    AP_GROUPINFO("P8", 10, CLASS, _p[7], 0),  \
    AP_GROUPINFO("P9", 11, CLASS, _p[8], 0),   AP_GROUPINFO("P10", 12, CLASS, _p[9], 0), \
    AP_GROUPINFO("P11", 13, CLASS, _p[10], 0), AP_GROUPINFO("P12", 14, CLASS, _p[11], 0),\
    AP_GROUPINFO("P13", 15, CLASS, _p[12], 0), AP_GROUPINFO("P14", 16, CLASS, _p[13], 0),\
    AP_GROUPINFO("P15", 17, CLASS, _p[14], 0), AP_GROUPINFO("P16", 18, CLASS, _p[15], 0)
