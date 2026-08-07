#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

using namespace std;

constexpr double G = 6.67430e-11;
constexpr double AU = 1.495978707e11;

struct Vec3 {
    double x;
    double y;
    double z;
};

struct Body {
    double mass;

    Vec3 position;
    Vec3 velocity;
};

Vec3 compute_acceleration(
    int body_index,
    const vector<Body>& bodies
) {
    Vec3 acceleration{0.0, 0.0, 0.0};

    const Body& body_i = bodies[body_index];

    for (int j = 0; j < bodies.size(); j++) {
        if (j == body_index) {
            continue;
        }

        const Body& body_j = bodies[j];

        double dx = body_j.position.x - body_i.position.x;
        double dy = body_j.position.y - body_i.position.y;
        double dz = body_j.position.z - body_i.position.z;

        double distance_squared =
            dx * dx +
            dy * dy +
            dz * dz;

        double distance = sqrt(distance_squared);

        double factor =
            G * body_j.mass /
            (distance_squared * distance);

        acceleration.x += factor * dx;
        acceleration.y += factor * dy;
        acceleration.z += factor * dz;
    }

    return acceleration;
}

int main() {
    vector<Body> bodies;

    Body sun{
        1.989e30,
        {0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0}
    };

    Body earth{
        5.972e24,
        {AU, 0.0, 0.0},
        {0.0, 29780.0, 0.0}
    };

    bodies.push_back(sun);
    bodies.push_back(earth);

    double dt = 3600.0;

    int total_steps = 24 * 365;

    ofstream output("simulation.csv");

    if (!output.is_open()) {
        cerr << "Failed to create simulation.csv\n";
        return 1;
    }

    output << "step,time,id,x,y,z\n";

    for (int step = 0; step < total_steps; step++) {

        for (int i = 0; i < bodies.size(); i++) {
            output
                << step << ","
                << step * dt << ","
                << i << ","
                << bodies[i].position.x << ","
                << bodies[i].position.y << ","
                << bodies[i].position.z
                << "\n";
        }

        vector<Vec3> accelerations(bodies.size());

        for (int i = 0; i < bodies.size(); i++) {
            accelerations[i] =
                compute_acceleration(i, bodies);
        }

        for (int i = 0; i < bodies.size(); i++) {
            bodies[i].velocity.x += accelerations[i].x * dt;
            bodies[i].velocity.y += accelerations[i].y * dt;
            bodies[i].velocity.z += accelerations[i].z * dt;

            bodies[i].position.x += bodies[i].velocity.x * dt;
            bodies[i].position.y += bodies[i].velocity.y * dt;
            bodies[i].position.z += bodies[i].velocity.z * dt;
        }
    }

    output.close();

    cout << "Simulation finished.\n";
    cout << "Output written to simulation.csv\n";

    return 0;
}