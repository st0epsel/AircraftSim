// Quad, the neural network of quad_net.py in C++: it flies to a point that the sticks move.
// The weights are in quad_net.h, exported after the training.
#include "flight_code.h"
#include "quad_net.h"
using namespace flight_code;

class QuadNet : public Controller {
    Debug position_error{"position_error"};  // [m]
    static constexpr float SPEED = 6.0f, CLIMB = 3.0f, TURN = 2.0f, HOVER = 0.2857f;
    float target[3];  // [m] NED

public:
    void reset(const Input &in) override {
        for (int i = 0; i < 3; i++) { target[i] = in.position.ned[i]; }
    }

    void update(const Input &in, Output &out) override {
        const float *q = in.attitude.quat, *here = in.position.ned, *v = in.velocity.ned;
        const float c = cosf(in.attitude.euler[2]), s = sinf(in.attitude.euler[2]);
        const float ahead = -SPEED * in.rc.pitch, right = SPEED * in.rc.roll;
        const float middle = 2.0f * in.rc.throttle - 1.0f;
        const float up = fabsf(middle) < 0.1f ? 0.0f : CLIMB * middle;
        const float wish[3] = {c * ahead - s * right, s * ahead + c * right, -up};

        // A target that is too far away waits.
        float gap[3], square = 1e-9f;
        for (int i = 0; i < 3; i++) {
            gap[i] = target[i] + wish[i] * in.time.dt - here[i];
            square += gap[i] * gap[i];
        }
        const float shorter = fmaxf(1.0f, sqrtf(square) / 3.0f);
        for (int i = 0; i < 3; i++) { gap[i] /= shorter; target[i] = here[i] + gap[i]; }

        const float slow[3] = {wish[0] - v[0], wish[1] - v[1], wish[2] - v[2]};
        const float down[3] = {2.0f * (q[1] * q[3] - q[0] * q[2]), 2.0f * (q[2] * q[3] + q[0] * q[1]),
                               1.0f - 2.0f * (q[1] * q[1] + q[2] * q[2])};
        float f[quad_net::N_IN] = {
            c * gap[0] + s * gap[1], c * gap[1] - s * gap[0], gap[2],
            (c * slow[0] + s * slow[1]) / 3.0f, (c * slow[1] - s * slow[0]) / 3.0f, slow[2] / 3.0f,
            down[0], down[1], down[2]};
        for (int i = 0; i < 3; i++) { f[9 + i] = (in.imu.gyro[i] - TURN * in.rc.yaw * down[i]) / 4.0f; }
        f[12] = 1.0f;

        float u[quad_net::N_OUT];
        quad_net::forward(f, u);
        out.torque(u[0], u[1], u[2], HOVER + 0.5f * u[3]);
        position_error = sqrtf(gap[0] * gap[0] + gap[1] * gap[1] + gap[2] * gap[2] + 1e-9f);
    }
};
FLIGHT_CODE(QuadNet, TORQUE, 120)
