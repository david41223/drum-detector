// the smallest useful loop: open the detector, watch for drums, shout the
// colour when one shows up. pass a model path as argv[1] if it's not
// ./model/best.onnx.
#include "DrumDetector.hpp"

#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    const std::string model = argc > 1 ? argv[1] : "model/best.onnx";

    DrumDetector det(model);          // no debug dir → jpg writer never starts
    det.start_inference();

    while (true) {
        auto color = det.wait_for_drum(std::chrono::seconds(5));
        if (!color.has_value()) {     // our 5s ran out or the session cap hit
            std::puts("no drum — done");
            break;
        }
        std::puts(*color == DrumColor::BLUE ? "drum: BLUE" : "drum: PINK");
        det.mark_ready_for_next();    // pretend we just yanked it off the table
    }

    det.stop_inference();
    return 0;
}
