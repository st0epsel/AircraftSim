// Flight code in C++: include this file, write one class, name it with FLIGHT_CODE.
//
//     #include "flight_code.h"
//     using namespace flight_code;
//
//     class Damp : public Controller {
//         Param kp{"kp", 0.02f, 0.0f, 1.0f};              // can be changed in the viewer
//         void reset(const Input &in) override {}
//         void update(const Input &in, Output &out) override {
//             out.torque(-kp * in.imu.gyro[0], 0.0f, 0.0f, in.rc.throttle);
//         }
//     };
//     FLIGHT_CODE(Damp, TORQUE, 400)
//
// The same file runs in AircraftSim and, with an adapter from the folder `ardupilot`, in
// ArduPilot. It therefore needs no heap, no exceptions and nothing but the C++ library's math.
// Units are SI and radians; world axes north, east, down; body axes forward, right, down.
// Every value: docs/concepts/signal-channels.md. The layout is that of control/channels.py.
#pragma once

#include <math.h>
#include <stdint.h>

namespace flight_code {

struct Time      { float t, dt; };                 // [s] since the start; since the last update
struct Rc        { float roll, pitch, yaw;         // -1..1: right, nose up, nose right
                   float throttle, mode, arm, flaps, brake,                             // 0..1
                         transition,               // 0 hover .. 1 wing flight
                         aux[6]; };                // -1..1, the free functions
struct Imu       { float gyro[3], accel[3]; };     // [rad/s]; specific force [m/s^2]
struct Attitude  { float quat[4], euler[3]; };     // w, x, y, z; roll, pitch, yaw [rad]
struct Position  { float ned[3], height; };        // [m]; above the ground [m]
struct Velocity  { float ned[3]; };                // [m/s]
struct Airspeed  { float speed; };                 // [m/s]
struct Magnetometer { float field[3]; };           // [uT] body axes
struct Gps       { float ned[3], velocity[3],      // [m], [m/s]
                         fresh; };                 // 1: a new measurement
struct Battery   { float charge, voltage, current; };                                // 0..1, V, A
struct Course    { float active, gate[3], heading, point[3], direction[3]; };
struct Obstacles { float active, distance, direction[3]; };

struct Input {
    Time time;
    Rc rc;
    Imu imu;
    Attitude attitude;
    Position position;
    Velocity velocity;
    Airspeed airspeed;
    Magnetometer magnetometer;  // the ArduPilot adapters don't fill in these two yet
    Gps gps;
    Battery battery;
    Course course;        // not on ArduPilot: active = 0
    Obstacles obstacles;  // not on ArduPilot: active = 0
};

enum Level { STICKS, TORQUE, ACTUATORS };

struct Output {
    float value[16];
    // Each -1..1, throttle 0..1.
    void torque(float roll, float pitch, float yaw, float throttle) { set(roll, pitch, yaw, throttle, 0.0f); }
    // As the pilot's sticks; mode 0 = manual / Acro, 1 = stabilised / Angle.
    void sticks(float roll, float pitch, float yaw, float throttle, float mode) { set(roll, pitch, yaw, throttle, mode); }
    // Motors 0..1, surfaces -1..1.
    void actuator(int i, float v) { if (i >= 0 && i < 16) { value[i] = v; } }

private:
    void set(float a, float b, float c, float d, float e) {
        value[0] = a; value[1] = b; value[2] = c; value[3] = d; value[4] = e;
    }
};

// Members of a controller that the outside knows by name: a list without a heap.
template <class T> class Listed {
public:
    const char *const name;
    T *next = nullptr;
    static T *&first() { static T *head = nullptr; return head; }

protected:
    Listed(const char *name_, T *self) : name(name_) {
        T **end = &first();
        while (*end != nullptr) { end = &(*end)->next; }
        *end = self;
    }
    Listed(const Listed &) = delete;
    Listed &operator=(const Listed &) = delete;
};

// A number that can be changed while the aircraft flies. Use it like a float.
class Param : public Listed<Param> {
public:
    float value;
    const float low, high;
    Param(const char *name_, float value_, float low_, float high_)
        : Listed<Param>(name_, this), value(value_), low(low_), high(high_) {}
    operator float() const { return value; }
};

// A value to watch: `error = 0.3f;` shows and records /debug/error. At most 16.
class Debug : public Listed<Debug> {
public:
    float value = 0.0f;
    explicit Debug(const char *name_) : Listed<Debug>(name_, this) {}
    Debug &operator=(float v) { value = v; return *this; }
};

class Controller {
public:
    // Before the first update, and whenever this controller takes over again: clear integrators
    // and filters here.
    virtual void reset(const Input &in) = 0;
    virtual void update(const Input &in, Output &out) = 0;

protected:
    ~Controller() = default;
};

inline float limit(float x, float low, float high) { return x < low ? low : (x > high ? high : x); }

struct Program { Controller &controller; Level level; float rate; };
Program program();  // defined by FLIGHT_CODE

}  // namespace flight_code

#define FLIGHT_CODE(CLASS, LEVEL, RATE)                                        \
    namespace flight_code {                                                    \
    Program program() {                                                        \
        static CLASS instance;                                                 \
        return Program{instance, LEVEL, static_cast<float>(RATE)};             \
    }                                                                          \
    }
