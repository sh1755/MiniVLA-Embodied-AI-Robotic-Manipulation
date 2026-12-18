#include <franka/gripper.h>
#include <iostream>

int main() {
    try {
        franka::Gripper gripper("172.16.0.2");
        auto state = gripper.readOnce();

        std::cout << "Width: " << state.width
                  << " m" << std::endl;
        std::cout << "Max width: " << state.max_width
                  << " m" << std::endl;
        std::cout << "Grasped: " << state.is_grasped
                  << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
