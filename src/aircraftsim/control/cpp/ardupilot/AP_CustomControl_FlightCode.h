// Flight code from AircraftSim as a custom controller of ArduPlane. Placed by install.py.
#pragma once

#include "AP_CustomControl_config.h"

#if AP_PLANE_CUSTOMCONTROL_ENABLED

#include "AP_CustomControl_Backend.h"
#include "flight_code_inputs.h"

class AP_CustomControl_FlightCode : public AP_CustomControl_Backend {
public:
    AP_CustomControl_FlightCode(AP_CustomControl &frontend, float dt);
    void update() override;
    bool can_run() override;
    void reset() override;

    static const struct AP_Param::GroupInfo var_info[];

private:
    flight_code::Program _program;
    flight_code::Inputs _inputs;
    flight_code::Output _out{};
    bool _fresh = true;      // reset() of the flight code is due: it needs the inputs
    bool _warned = false;
    AP_Int8 _source;         // 0: the sticks; 1: the angles ArduPilot wants
    AP_Float _angle_max;     // [deg] a full stick stands for, with source 1
    AP_Float _p[flight_code::AP_PARAMS];

    void pilot();
};

#endif  // AP_PLANE_CUSTOMCONTROL_ENABLED
