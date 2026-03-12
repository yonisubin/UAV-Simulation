#include <iostream>
#include <fstream>
#include <sstream>
#include "Simulator.h"

using namespace std;

void read_sim_params(const string& filename, SimParameters& params)
{
    ifstream file(filename);
    if (!file.is_open())
    {
        cerr << "Error opening " << filename << endl;
        return;
    }

    string line;
    while (getline(file, line))
    {
        if (line.empty() || line[0] == '#')
            continue;

        stringstream ss(line);
        string key;
        char equals;
        ss >> key >> equals;
        
        if (key == "Dt")
        {
            ss >> params.dt;
        }
        else if (key == "N_uav")
        {
            ss >> params.n_uav;
        }
        else if (key == "R0")
        {
            ss >> params.r0;
        }
        else if (key == "X0")
        {
            ss >> params.x0;
        }
        else if (key == "Y0")
        {
            ss >> params.y0;
        }
        else if (key == "Z0")
        {
            ss >> params.z0;
        }
        else if (key == "V0")
        {
            ss >> params.v0;
        }
        else if (key == "Az")
        {
            ss >> params.az;
        }
        else if (key == "TimeLim")
        {
            ss >> params.time_lim;
        }
    }

    file.close();
}
void read_sim_commands(const string& filename, vector<SimCommand>& cmd)
{
    ifstream file(filename);
    if (!file.is_open())
    {
        cerr << "Error opening " << filename << endl;
        return;
    }
    string line;
    while (getline(file, line))
    {        
        if (line.empty() || line[0] == '#')
            continue;

        stringstream ss(line);
        SimCommand c;
        ss >> c.time >> c.uav_num >> c.x >> c.y >> c.dir >> c.through;
        cmd.push_back(c);
    }

    file.close();
}