#include <iostream>
#include <unordered_map>
#include <vector>
#include <cmath>
#include "Simulator.h"
#include "UAV.h"

using namespace std;

int main() {
    SimParameters params;
    vector<SimCommand> cmd;
    read_sim_params("SimParams.ini", params);
    read_sim_commands("SimCmds.txt", cmd);

    cout << "Sim Commands:" << endl;
    for (const auto& c : cmd) {
        cout << "Time: " << c.time << ", UAV: " << c.uav_num
                  << ", X: " << c.x << ", Y: " << c.y << endl;
    }

    // Build a map from step index -> list of commands due at that step.
    // Keying on int avoids floating point comparison issues entirely.
    unordered_map<int, vector<SimCommand>> cmdMap;
    for (const auto& c : cmd) {
        int step = static_cast<int>(round(c.time / params.dt));
        cmdMap[step].push_back(c);
    }

    vector<UAV> uavs;
    uavs.reserve(params.n_uav);
    for (int i = 0; i < params.n_uav; i++) {
        uavs.emplace_back(i, params.x0, params.y0, params.az, params.v0, params.r0, false);
    }

    double t = 0.0;
    int step_count = 0;
    while (t < params.time_lim) {

        // O(1) lookup — only commands for this exact step are processed
        auto it = cmdMap.find(step_count);
        if (it != cmdMap.end()) {
            for (const auto& c : it->second) {
                if (c.uav_num >= 0 && c.uav_num < static_cast<int>(uavs.size())) {
                    uavs[c.uav_num].setTarget(c.x, c.y);
                    if(c.dir == "c"){
                        uavs[c.uav_num].setOrbitDirection(true);
                    }else{
                        uavs[c.uav_num].setOrbitDirection(false);
                    }
                    if(c.through == "t"){
                        uavs[c.uav_num].setThrough(true);
                    }else{
                        uavs[c.uav_num].setThrough(false);
                    }
                    cout << "Command: Set UAV " << c.uav_num
                              << " target to (" << c.x << ", " << c.y << ") with direction " << c.dir << 
                              " and through " << c.through << endl;
                } else {
                    cerr << "Error: Invalid UAV number " << c.uav_num << " in command" << endl;
                }
            }
        }

        for (auto& u : uavs) {
            u.update(t, params.dt);
        }

        step_count++;
        t = step_count * params.dt;
    }

    return 0;
}