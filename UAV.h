#ifndef UAV_H
#define UAV_H

#include "Logger.h"

class UAV {
private:
    int id;
    double x, y;
    double az;
    double v;
    double r;

    double x_target;
    double y_target;
    bool reachedTarget;
    bool clockwise;
    bool through;

    Logger logger;
    static constexpr double ARRIVAL_DISTANCE = 0.01;


public:
    static constexpr double PI = 3.14159265358979323846;

    UAV(int id, double x0, double y0, double az0, 
        double v0, double r0, bool clockwise = true, bool through=false);

    // Rule of 5 handling
    UAV(const UAV&) = delete;
    UAV& operator=(const UAV&) = delete;
    UAV(UAV&&) = default;
    UAV& operator=(UAV&&) = default;

    int getId() const;
    void setTarget(double x_target, double y_target);
    void update(double t, double dt);
    void updateAroundTarget(double t, double dt);
    void updateThroughTarget(double t, double dt);
    void setOrbitDirection(bool clockwise);
    void setThrough(bool through);
    void setVelocity(double v);
};

#endif