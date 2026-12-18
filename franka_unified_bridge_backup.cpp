#include <franka/robot.h>
#include <franka/gripper.h>
#include <iostream>
#include <thread>
#include <chrono>
#include <future>
#include <string>
#include <poll.h>

int main() {
    try {
        franka::Robot robot("172.16.0.2");
        franka::Gripper gripper("172.16.0.2");

        std::future<bool> command;
        std::string active;

        std::cerr << "Unified Franka bridge connected\n";
        std::cerr << "o: open | c: grasp | q: exit\n";

        while (true) {

            if (command.valid() &&
                command.wait_for(std::chrono::seconds(0))
                == std::future_status::ready) {

                bool ok = command.get();

                std::cout << "RESULT,"
                          << active << ","
                          << ok << std::endl;

                active.clear();

                if (!ok) {
                    std::cerr << "Command failed\n";
                    break;
                }
            }

            auto rs = robot.readOnce();
            auto gs = gripper.readOnce();

            std::cout << rs.O_T_EE[12] << ","
                      << rs.O_T_EE[13] << ","
                      << rs.O_T_EE[14] << ","
                      << gs.width << ","
                      << gs.is_grasped
                      << std::endl;

            pollfd input{0, POLLIN, 0};

            if (poll(&input, 1, 0) > 0) {
                if (input.revents & POLLIN) {

                    std::string key;
                    if (!std::getline(std::cin, key))
                        break;

                    if (command.valid()) {
                        std::cerr << "Command busy\n";
                    }
                    else if (key == "q") {
                        break;
                    }
                    else if (key == "o") {

                        if (!(gs.max_width >= 0.042))
                            throw std::runtime_error(
                                "Opening limit check failed");

                        active = "open";
                        command = std::async(
                            std::launch::async, [&]() {
                                return gripper.move(
                                    0.042, 0.02);
                            });
                    }
                    else if (key == "c") {
                        active = "grasp";
                        command = std::async(
                            std::launch::async, [&]() {
                                return gripper.grasp(
                                    0.038, 0.02, 5.0);
                            });
                    }
                }
                else if (input.revents & (POLLHUP | POLLERR)) {
                    break;
                }
            }

            std::this_thread::sleep_for(
                std::chrono::milliseconds(100));
        }

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Bridge error: "
                  << e.what() << std::endl;
        return 1;
    }
}
