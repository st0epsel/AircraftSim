// Flight code from AircraftSim as a custom controller of ArduCopter. Placed by install.py.
#pragma once

#include "AC_CustomControl_config.h"

#if AP_COPTER_CUSTOMCONTROL_ENABLED

#include "AC_CustomControl_Backend.h"
#include "flight_code_inputs.h"

class AC_CustomControl_FlightCode : public AC_CustomControl_Backend {
public:
    AC_CustomControl_FlightCode(AC_CustomControl &frontend, AP_AHRS_View *&ahrs, AC_AttitudeControl *&att_control,
                                AP_MotorsMulticopter *&motors, float dt);
    Vector3f update() override;
    void reset() override;

    static const struct AP_Param::GroupInfo var_info[];

private:
    flight_code::Program _program;
    flight_code::Inputs _inputs;
    flight_code::Output _out{};
    const float _loop_dt;
    bool _fresh = true;      // reset() of the flight code is due: it needs the inputs
    bool _warned = false;
    AP_Int8 _source;         // 0: the sticks; 1: the angles ArduPilot wants (works in every mode)
    AP_Float _angle_max;     // [deg] a full stick stands for, with source 1
    AP_Float _p[flight_code::AP_PARAMS];

    void pilot();
};

#endif  // AP_COPTER_CUSTOMCONTROL_ENABLED
