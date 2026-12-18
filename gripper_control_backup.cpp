#include <franka/gripper.h>
#include <iostream>
#include <string>
#include <cmath>

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "Usage: status | open SPEED | grasp SPEED FORCE | stop\n";
            return 1;
        }

        std::string cmd = argv[1];
        franka::Gripper gripper("172.16.0.2");
        auto state = gripper.readOnce();

        if (cmd == "status") {
            std::cout << "Width: " << state.width << "\n";
            std::cout << "Max width: " << state.max_width << "\n";
            std::cout << "Grasped: " << state.is_grasped << "\n";
            return 0;
        }

        bool ok = false;

        if (cmd == "stop") {
            ok = gripper.stop();
        } else if (cmd == "open" || cmd == "grasp") {
            if (argc != (cmd == "open" ? 3 : 4))
                return 1;

            double speed = std::stod(argv[2]);
            if (!std::isfinite(speed) || speed <= 0)
                return 1;

            if (!std::isfinite(state.max_width) ||
                state.max_width < 0.042) {
                std::cerr << "Opening limit check failed\n";
                return 1;
            }

            if (cmd == "open") {
                ok = gripper.move(0.042, speed);
            } else {
                double force = std::stod(argv[3]);
                if (!std::isfinite(force) || force <= 0)
                    return 1;

                ok = gripper.grasp(0.038, speed, force);
            }
        } else {
            return 1;
        }

        state = gripper.readOnce();

        std::cout << "Success: " << ok << "\n";
        std::cout << "Width: " << state.width << "\n";
        std::cout << "Grasped: " << state.is_grasped << "\n";

        return ok ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
