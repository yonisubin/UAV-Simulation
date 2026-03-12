#ifndef LOGGER_H
#define LOGGER_H

#include <fstream>
#include <string>

class Logger {
private:
    std::ofstream logFile;
    int id;

public:
    Logger(int id);
    ~Logger();

    // Rule of 5
    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;
    Logger(Logger&&) = default;
    Logger& operator=(Logger&&) = default;

    void log(double t, double x, double y, double az);
};

#endif