#include <franka/robot.h>
#include <franka/gripper.h>
#include <iostream>
#include <thread>
#include <chrono>
#include <iomanip>

int main() {
    try {
        franka::Robot robot("172.16.0.2");
        franka::Gripper gripper("172.16.0.2");

        std::cerr << "Franka bridge connected\n";
        std::cout << std::fixed << std::setprecision(7);

        while (true) {
            auto r = robot.readOnce();
            auto g = gripper.readOnce();

            std::cout
                << r.O_T_EE[12] << ","
                << r.O_T_EE[13] << ","
                << r.O_T_EE[14] << ","
                << g.width << ","
                << g.max_width << ","
                << g.is_grasped
                << std::endl;

            std::this_thread::sleep_for(
                std::chrono::milliseconds(100));
        }
    }
    catch (const std::exception& e) {
        std::cerr << "Bridge error: "
                  << e.what() << std::endl;
        return 1;
    }
}
