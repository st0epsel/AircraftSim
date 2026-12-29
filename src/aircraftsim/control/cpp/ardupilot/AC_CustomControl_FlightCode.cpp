#include "AC_CustomControl_config.h"

#if AP_COPTER_CUSTOMCONTROL_ENABLED

#include "AC_CustomControl_FlightCode.h"

#include <GCS_MAVLink/GCS.h>
#include <RC_Channel/RC_Channel.h>

const AP_Param::GroupInfo AC_CustomControl_FlightCode::var_info[] = {
    // @Param: SRC
    // @DisplayName: What the flight code gets as sticks
    // @Values: 0:Sticks of the pilot,1:Target angles of ArduPilot
    AP_GROUPINFO("SRC", 1, AC_CustomControl_FlightCode, _source, 0),
    // @Param: ANGLE
    // @DisplayName: Angle of a full stick with SRC 1
    // @Units: deg
    AP_GROUPINFO("ANGLE", 2, AC_CustomControl_FlightCode, _angle_max, 45.0f),
    // @Param: P1
    // @DisplayName: Parameters of the flight code, in the order of the file
    FLIGHT_CODE_PARAMS(AC_CustomControl_FlightCode),
    AP_GROUPEND
};

AC_CustomControl_FlightCode::AC_CustomControl_FlightCode(AC_CustomControl &frontend, AP_AHRS_View *&ahrs,
                                                         AC_AttitudeControl *&att_control,
                                                         AP_MotorsMulticopter *&motors, float dt)
    : AC_CustomControl_Backend(frontend, ahrs, att_control, motors, dt), _program(flight_code::program()), _loop_dt(dt) {
    AP_Param::setup_object_defaults(this, var_info);
    flight_code::params_begin(_p);
}

void AC_CustomControl_FlightCode::reset() { _fresh = true; }

void AC_CustomControl_FlightCode::pilot() {
    flight_code::Rc &c = _inputs.in.rc;
    if (_source == 1) {
        const float full = radians(MAX(_angle_max.get(), 1.0f));
        const Vector3f want = _att_control->get_att_target_euler_rad();
        c.roll = flight_code::limit(want.x / full, -1.0f, 1.0f);
        c.pitch = flight_code::limit(want.y / full, -1.0f, 1.0f);
        c.yaw = 0.0f;  // leave yaw to ArduPilot: CC_AXIS_MASK 3
    } else {
        c.roll = rc().get_roll_channel().norm_input_dz();
        c.pitch = rc().get_pitch_channel().norm_input_dz();
        c.yaw = rc().get_yaw_channel().norm_input_dz();
    }
    // The throttle stays ArduPilot's in every mode; this is what it sends to the mixer.
    c.throttle = flight_code::limit(_motors->get_throttle(), 0.0f, 1.0f);
    c.mode = 1.0f;
    c.arm = _motors->armed() ? 1.0f : 0.0f;
}

Vector3f AC_CustomControl_FlightCode::update() {
    const Vector3f stock{_motors->get_roll(), _motors->get_pitch(), _motors->get_yaw()};
    if (_program.level != flight_code::TORQUE) {
        if (!_warned) { GCS_SEND_TEXT(MAV_SEVERITY_ERROR, "Flight code: only the level TORQUE runs here"); }
        _warned = true;
        return stock;
    }
    if (_fresh) { _inputs.restart(); }
    _inputs.update(_loop_dt);
    pilot();
    flight_code::params_apply(_p);

    // On the ground nothing may build up.
    const AP_Motors::SpoolState spool = _motors->get_spool_state();
    if (_fresh || spool == AP_Motors::SpoolState::SHUT_DOWN || spool == AP_Motors::SpoolState::GROUND_IDLE) {
        _program.controller.reset(_inputs.in);
        _fresh = false;
    }
    _program.controller.update(_inputs.in, _out);
    if (!flight_code::usable(_out)) {  // not a number: ArduPilot's own controller flies this step
        if (!_warned) { GCS_SEND_TEXT(MAV_SEVERITY_CRITICAL, "Flight code: output is not a number"); }
        _warned = true;
        _fresh = true;
        return stock;
    }
    return Vector3f{flight_code::limit(_out.value[0], -1.0f, 1.0f), flight_code::limit(_out.value[1], -1.0f, 1.0f),
                    flight_code::limit(_out.value[2], -1.0f, 1.0f)};
}

#endif  // AP_COPTER_CUSTOMCONTROL_ENABLED
