#include "UAV.h"
#include <cmath>
#include <iostream>
#include <algorithm>

using namespace std;

UAV::UAV(int id, double x0, double y0, double az0, double v0, double r0, bool clockwise, bool through)
    : id(id),
      x(x0),
      y(y0),
      az(az0),
      v(v0),
      r(r0),
      x_target(x0),
      y_target(y0),
      reachedTarget(false),
      logger(id),
      clockwise(clockwise),
      through(through)
{
}

int UAV::getId() const {
    return id;
}

void UAV::setOrbitDirection(bool clockwise) {
    this->clockwise = clockwise;
}

void UAV::setTarget(double x_target, double y_target) {
    this->x_target = x_target;
    this->y_target = y_target;
    this->reachedTarget = false;
}

void UAV::update(double t, double dt) {
    
    if(!through)
        updateAroundTarget(t, dt);
    else
        updateThroughTarget(t, dt);
    logger.log(t, x, y, az);
}

void UAV::updateAroundTarget(double t, double dt) {
    double dx = x_target - x;
    double dy = y_target - y;
    double distance = sqrt(dx * dx + dy * dy);

    double theta = atan2(dy, dx); // angle toward target
    double target_az;

    if (distance > r) {
        double ratio = r / distance;
        if (ratio > 1.0) ratio = 1.0;

        double alpha = asin(ratio);

        // Two possible tangents
        double az1 = theta + alpha;
        double az2 = theta - alpha;

        // Compute which one gives clockwise motion
        // Velocity direction for each candidate
        double vx1 = cos(az1);
        double vy1 = sin(az1);

        double vx2 = cos(az2);
        double vy2 = sin(az2);

        // Position relative to target
        double rx = x - x_target;
        double ry = y - y_target;

        // Angular momentum L = r x v
        double L1 = rx * vy1 - ry * vx1;
        double L2 = rx * vy2 - ry * vx2;

        // We want CLOCKWISE => L < 0
        if (L1 < 0 && this->clockwise || L2 < 0 && !this->clockwise)
            target_az = az1;
        else
            target_az = az2;

    } else {
        // Inside circle -> enforce pure clockwise tangential direction
        double rx = x - x_target;
        double ry = y - y_target;

        double norm = sqrt(rx * rx + ry * ry);
        if (norm > 1e-6) {
            rx /= norm;
            ry /= norm;

            // Clockwise tangent = rotate radial vector RIGHT
            target_az = atan2(-rx, ry);
        } else {
            target_az = az;
        }
    }

    // Normalize angle error
    double angle_error = target_az - az;
    while (angle_error > PI)  angle_error -= 2.0 * PI;
    while (angle_error < -PI) angle_error += 2.0 * PI;

    // Limit turn rate
    double max_turn = (v / r) * dt;
    if (angle_error > max_turn)  angle_error = max_turn;
    if (angle_error < -max_turn) angle_error = -max_turn;

    az += angle_error;

    x += v * cos(az) * dt;
    y += v * sin(az) * dt;
}

void UAV::updateThroughTarget(double t, double dt) { // after reaching target orbit in direction
    double dx = x_target - x;
    double dy = y_target - y;
    double distance = sqrt(dx * dx + dy * dy);

    if (!reachedTarget) {
        // Move directly toward target
        double target_az = atan2(dy, dx);

        // Normalize angle error
        double angle_error = target_az - az;
        while (angle_error > PI)  angle_error -= 2.0 * PI;
        while (angle_error < -PI) angle_error += 2.0 * PI;

        // Limit turn rate
        double max_turn = (v / r) * dt;
        if (angle_error > max_turn)  angle_error = max_turn;
        if (angle_error < -max_turn) angle_error = -max_turn;

        az += angle_error;

        if (distance < ARRIVAL_DISTANCE) {
            reachedTarget = true;
            cout << "UAV " << id << " reached target at time " << t << endl;
        }
    } else {
        if (clockwise) {
            az -= (v / r) * dt; // turn right
        } else {
            az += (v / r) * dt; // turn left
        }
    }

    x += v * cos(az) * dt;
    y += v * sin(az) * dt;
}

void UAV::setThrough(bool through) {
    this->through = through;
}
void UAV::setVelocity(double v) {
    this->v = v;
}