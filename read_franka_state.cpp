#include <franka/robot.h>
#include <franka/gripper.h>
#include <iostream>
#include <thread>
#include <chrono>

int main() {
    try {
        franka::Robot robot("172.16.0.2");
        franka::Gripper gripper("172.16.0.2");

        while (true) {
            auto state = robot.readOnce();
            auto grip = gripper.readOnce();

            std::cout
                << state.O_T_EE[12] << ","
                << state.O_T_EE[13] << ","
                << state.O_T_EE[14] << ","
                << grip.width
                << std::endl;

            std::this_thread::sleep_for(
                std::chrono::milliseconds(100));
        }
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
