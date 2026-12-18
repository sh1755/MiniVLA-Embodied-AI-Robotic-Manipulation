#include <franka/robot.h>
#include <franka/gripper.h>
#include <iostream>
#include <thread>
#include <chrono>

int main() {
    std::string stage = "Connection";

    try {
        franka::Robot robot("172.16.0.2");
        franka::Gripper gripper("172.16.0.2");

        while (true) {
            stage = "Robot state";
            auto r = robot.readOnce();

            stage = "Gripper state";
            auto g = gripper.readOnce();

            std::cout
                << r.O_T_EE[12] << ","
                << r.O_T_EE[13] << ","
                << r.O_T_EE[14] << ","
                << g.width << ","
                << g.is_grasped
                << std::endl;

            std::this_thread::sleep_for(
                std::chrono::milliseconds(100));
        }

    } catch (const std::exception& e) {
        std::cerr << stage << ": "
                  << e.what() << std::endl;
        return 1;
    }
}
