// A place for a filter of your own, in C++. Every function in this file is a block of the canvas,
// unless it is static. It needs no heap and only float, so it also fits a microcontroller.

struct FilterMemory {  // afresh whenever the diagram takes over
    float estimate[3] = {0.0f, 0.0f, 0.0f};
};

// Passes on the last measurement. Replace it with your filter.
void my_filter(const float position[3],  // input with 3 values
               float fresh,              // input: 1 when there is a new measurement
               float dt,                 // time since the last update [s]
               FilterMemory &memory,
               float out[3],             // output with 3 values
               float trust = 1.0f) {     // a constant, changed on the canvas or in flight
    (void)dt;  // not used yet
    for (int i = 0; i < 3; i++) {
        if (fresh > 0.5f) { memory.estimate[i] += trust * (position[i] - memory.estimate[i]); }
        out[i] = memory.estimate[i];
    }
}
