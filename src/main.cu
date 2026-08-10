#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

constexpr double G = 6.67430e-11;
constexpr double SOFTENING = 1.0e7;

struct Body {
    double x;
    double y;
    double z;

    double vx;
    double vy;
    double vz;

    double mass;
};

struct Vec3 {
    double x;
    double y;
    double z;
};

__global__ void compute_accelerations(
    const Body* bodies,
    Vec3* accelerations,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) {
        return;
    }

    double ax = 0.0;
    double ay = 0.0;
    double az = 0.0;

    Body current = bodies[i];

    for (int j = 0; j < n; j++) {
        if (i == j) {
            continue;
        }

        double dx = bodies[j].x - current.x;
        double dy = bodies[j].y - current.y;
        double dz = bodies[j].z - current.z;

        double distance_squared =
            dx * dx +
            dy * dy +
            dz * dz +
            SOFTENING * SOFTENING;

        double distance = sqrt(distance_squared);

        double factor =
            G * bodies[j].mass /
            (distance_squared * distance);

        ax += factor * dx;
        ay += factor * dy;
        az += factor * dz;
    }

    accelerations[i] = {
        ax,
        ay,
        az
    };
}

__global__ void integrate(
    Body* bodies,
    const Vec3* accelerations,
    int n,
    double dt
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) {
        return;
    }

    bodies[i].vx += accelerations[i].x * dt;
    bodies[i].vy += accelerations[i].y * dt;
    bodies[i].vz += accelerations[i].z * dt;

    bodies[i].x += bodies[i].vx * dt;
    bodies[i].y += bodies[i].vy * dt;
    bodies[i].z += bodies[i].vz * dt;
}

void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) {
        std::cerr
            << "CUDA error: "
            << cudaGetErrorString(error)
            << "\n";

        std::exit(1);
    }
}

int main(int argc, char** argv) {
    int n = 1000;

    if (argc > 1) {
        n = std::atoi(argv[1]);
    }

    constexpr int steps = 2000;
    constexpr int save_every = 10;

    constexpr double dt = 60.0;
    constexpr double radius = 1.0e11;

    std::vector<Body> bodies(n);

    std::mt19937_64 rng(42);

    std::uniform_real_distribution<double> position_dist(
        -radius,
        radius
    );

    std::uniform_real_distribution<double> velocity_dist(
        -5000.0,
        5000.0
    );

    std::uniform_real_distribution<double> mass_dist(
        1.0e20,
        1.0e24
    );

    for (Body& body : bodies) {
        body.x = position_dist(rng);
        body.y = position_dist(rng);
        body.z = position_dist(rng);

        body.vx = velocity_dist(rng);
        body.vy = velocity_dist(rng);
        body.vz = velocity_dist(rng);

        body.mass = mass_dist(rng);
    }

    Body* device_bodies = nullptr;
    Vec3* device_accelerations = nullptr;

    check_cuda(cudaMalloc(
        &device_bodies,
        n * sizeof(Body)
    ));

    check_cuda(cudaMalloc(
        &device_accelerations,
        n * sizeof(Vec3)
    ));

    check_cuda(cudaMemcpy(
        device_bodies,
        bodies.data(),
        n * sizeof(Body),
        cudaMemcpyHostToDevice
    ));

    std::ofstream output("simulation.csv");

    output << "step,time,id,x,y,z\n";

    constexpr int threads = 256;

    int blocks =
        (n + threads - 1) /
        threads;

    for (int step = 0; step < steps; step++) {
        compute_accelerations<<<blocks, threads>>>(
            device_bodies,
            device_accelerations,
            n
        );

        check_cuda(cudaGetLastError());

        integrate<<<blocks, threads>>>(
            device_bodies,
            device_accelerations,
            n,
            dt
        );

        check_cuda(cudaGetLastError());

        if (step % save_every == 0) {
            check_cuda(cudaMemcpy(
                bodies.data(),
                device_bodies,
                n * sizeof(Body),
                cudaMemcpyDeviceToHost
            ));

            for (int i = 0; i < n; i++) {
                output
                    << step << ","
                    << step * dt << ","
                    << i << ","
                    << bodies[i].x << ","
                    << bodies[i].y << ","
                    << bodies[i].z
                    << "\n";
            }
        }
    }

    check_cuda(cudaDeviceSynchronize());

    cudaFree(device_accelerations);
    cudaFree(device_bodies);

    output.close();

    std::cout
        << "Simulation finished with "
        << n
        << " bodies.\n";

    return 0;
}