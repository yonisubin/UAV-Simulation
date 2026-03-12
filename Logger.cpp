#include "Logger.h"
#include <iostream>
#include <cmath>

using namespace std;

Logger::Logger(int id) : id(id) {
    string filename = "UAV" + to_string(id) + ".txt";
    logFile.open(filename);
    if (!logFile.is_open()) {
        cerr << "Error opening " << filename << endl;
    }
}

Logger::~Logger() {
    if (logFile.is_open()) {
        logFile.close();
    }
}

void Logger::log(double t, double x, double y, double az) {
    if (logFile.is_open()) {
        // Round to 2 decimal places for cleaner output
        // UAV holds more exact values, but we round for logging to make it easier to read and plot
        x=round(x * 100.0) / 100.0;
        y=round(y * 100.0) / 100.0;
        az=round(az * 100.0) / 100.0;
        logFile << t << " " << x << " " << y << " " << az << "\n";
    } else {
        cerr << "Error writing to UAV" << id << ".txt" << endl;
    }
}

