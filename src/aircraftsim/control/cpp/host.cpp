// Runs flight code as a program of its own beside AircraftSim, over standard input and output.
// Messages as in control/node.py. Not needed on a microcontroller.
#include "flight_code.h"

#include <stdio.h>
#include <string.h>
#include <string>
#include <unistd.h>
#include <vector>

using namespace flight_code;

static FILE *out_file;

static void answer(int32_t kind, const void *data, int32_t size) {
    int32_t head[2] = {kind, size};
    fwrite(head, 4, 2, out_file);
    if (size > 0) { fwrite(data, 1, static_cast<size_t>(size), out_file); }
    fflush(out_file);
}

int main() {
    // What the flight code prints goes to the log; the real output belongs to the simulation.
    out_file = fdopen(dup(1), "wb");
    dup2(2, 1);
    setvbuf(stdout, nullptr, _IOLBF, 0);

    Program p = program();
    const char *levels[] = {"sticks", "torque", "actuators"};
    char text[256];
    snprintf(text, sizeof text, "{\"inputs\": %d, \"level\": \"%s\", \"rates\": [%g], \"debug\": [",
             static_cast<int>(sizeof(Input) / sizeof(float)), levels[p.level], static_cast<double>(p.rate));
    std::string about = text;
    for (Debug *d = Debug::first(); d != nullptr; d = d->next) {
        about += std::string(d == Debug::first() ? "" : ", ") + "\"" + d->name + "\"";
    }
    about += "], \"params\": [";
    for (Param *q = Param::first(); q != nullptr; q = q->next) {
        snprintf(text, sizeof text, "%s{\"name\": \"%s\", \"value\": %.9g, \"low\": %.9g, \"high\": %.9g}",
                 q == Param::first() ? "" : ", ", q->name, static_cast<double>(q->value),
                 static_cast<double>(q->low), static_cast<double>(q->high));
        about += text;
    }
    about += "]}";
    answer(0, about.data(), static_cast<int32_t>(about.size()));

    int32_t head[2];
    bool fresh = true;
    std::vector<float> data;
    Output out{};
    while (fread(head, 4, 2, stdin) == 2) {
        data.assign(static_cast<size_t>(head[1]), 0.0f);
        if (fread(data.data(), 4, data.size(), stdin) != data.size()) { break; }
        if (head[0] == 1) {
            Input in;
            if (data.size() * sizeof(float) != sizeof in) { return 2; }
            memcpy(&in, data.data(), sizeof in);
            if (fresh) { out = Output{}; p.controller.reset(in); }
            fresh = false;
            p.controller.update(in, out);
            float all[32] = {};
            memcpy(all, out.value, sizeof out.value);
            int i = 16;
            for (Debug *d = Debug::first(); d != nullptr && i < 32; d = d->next) { all[i++] = d->value; }
            answer(0, all, sizeof all);
        } else {
            if (head[0] == 2) { fresh = true; }
            if (head[0] == 3) {
                int i = 0;
                for (Param *q = Param::first(); q != nullptr; q = q->next) {
                    if (i++ == static_cast<int>(data[0])) { q->value = limit(data[1], q->low, q->high); }
                }
            }
            answer(0, nullptr, 0);
        }
    }
    return 0;
}
