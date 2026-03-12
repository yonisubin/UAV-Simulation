#ifndef SIM_MAIN_H
#define SIM_MAIN_H

#include <string>
#include <vector>

// Structure representing simulation parameters
struct SimParameters {
    double dt;
    int n_uav;
    double r0;
    double x0;
    double y0;
    double z0;
    double v0;
    double az;
    double time_lim;
};

// Structure representing a single simulation command
struct SimCommand {
    double time;
    int uav_num;
    double x;
    double y;
    std::string dir;
    std::string through;
};

// Function declarations
void read_sim_params(const std::string& filename, SimParameters& params);
void read_sim_commands(const std::string& filename, std::vector<SimCommand>& cmd);

#endif // SIM_MAIN_H
