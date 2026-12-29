#include "AP_CustomControl_config.h"

#if AP_PLANE_CUSTOMCONTROL_ENABLED

#include "AP_CustomControl_FlightCode.h"

#include <GCS_MAVLink/GCS.h>
#include <RC_Channel/RC_Channel.h>
#include <SRV_Channel/SRV_Channel.h>

const AP_Param::GroupInfo AP_CustomControl_FlightCode::var_info[] = {
    // @Param: SRC
    // @DisplayName: What the flight code gets as sticks
    // @Values: 0:Sticks of the pilot,1:Target angles of ArduPilot
    AP_GROUPINFO("SRC", 1, AP_CustomControl_FlightCode, _source, 0),
    // @Param: ANGLE
    // @DisplayName: Angle of a full stick with SRC 1
    // @Units: deg
    AP_GROUPINFO("ANGLE", 2, AP_CustomControl_FlightCode, _angle_max, 45.0f),
    // @Param: P1
    // @DisplayName: Parameters of the flight code, in the order of the file
    FLIGHT_CODE_PARAMS(AP_CustomControl_FlightCode),
    AP_GROUPEND
};

AP_CustomControl_FlightCode::AP_CustomControl_FlightCode(AP_CustomControl &frontend, float dt)
    : AP_CustomControl_Backend(frontend, dt), _program(flight_code::program()) {
    AP_Param::setup_object_defaults(this, var_info);
    flight_code::params_begin(_p);
}

void AP_CustomControl_FlightCode::reset() { _fresh = true; }

bool AP_CustomControl_FlightCode::can_run() {
    if (_program.level != flight_code::TORQUE) {
        if (!_warned) { GCS_SEND_TEXT(MAV_SEVERITY_ERROR, "Flight code: only the level TORQUE runs here"); }
        _warned = true;
        return false;
    }
    if (!rc().has_valid_input()) { return false; }  // as ArduPilot's own example: not in a failsafe
    switch (_frontend.flight_mode) {
    case 0:   // MANUAL
    case 2:   // STABILIZE
    case 3:   // TRAINING
    case 4:   // ACRO
    case 16:  // INITIALISING
    case 23:  // QACRO
        return false;  // the pilot's way out: these modes always fly without it
    }
    return true;
}

void AP_CustomControl_FlightCode::pilot() {
    flight_code::Rc &c = _inputs.in.rc;
    if (_source == 1) {
        const float full = MAX(_angle_max.get(), 1.0f);
        c.roll = flight_code::limit(get_roll_target_deg() / full, -1.0f, 1.0f);
        c.pitch = flight_code::limit(get_pitch_target_deg() / full, -1.0f, 1.0f);
    } else {
        c.roll = rc().get_roll_channel().norm_input_dz();
        c.pitch = rc().get_pitch_channel().norm_input_dz();
    }
    c.yaw = rc().get_yaw_channel().norm_input_dz();
    c.throttle = flight_code::limit(SRV_Channels::get_output_scaled(SRV_Channel::k_throttle) * 0.01f, 0.0f, 1.0f);
    c.mode = 1.0f;
    c.arm = _frontend.ground_mode ? 0.0f : 1.0f;
}

void AP_CustomControl_FlightCode::update() {
    if (_fresh) { _inputs.restart(); }
    _inputs.update(_dt);
    pilot();
    flight_code::params_apply(_p);
    if (_fresh || !_frontend.is_flying) {  // on the ground nothing may build up
        _program.controller.reset(_inputs.in);
        _fresh = false;
    }
    _program.controller.update(_inputs.in, _out);
    if (!flight_code::usable(_out)) {  // nothing written: ArduPilot's own values stay
        if (!_warned) { GCS_SEND_TEXT(MAV_SEVERITY_CRITICAL, "Flight code: output is not a number"); }
        _warned = true;
        _fresh = true;
        return;
    }
    // CP_MASK chooses the axes: 1 roll, 2 pitch, 4 yaw. The throttle stays ArduPilot's.
    const SRV_Channel::Function to[3] = {SRV_Channel::k_aileron, SRV_Channel::k_elevator, SRV_Channel::k_rudder};
    for (uint8_t i = 0; i < 3; i++) {
        if (_frontend.get_mask() & (1U << i)) {
            _frontend.set_output_scaled(to[i], 4500.0f * flight_code::limit(_out.value[i], -1.0f, 1.0f));
        }
    }
}

#endif  // AP_PLANE_CUSTOMCONTROL_ENABLED
