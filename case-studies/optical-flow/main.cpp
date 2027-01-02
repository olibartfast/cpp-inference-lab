#include "include/optical_flow_factory.hpp"
#include "include/benchmark.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <getopt.h>

struct ProgramOptions {
    std::string mode;
    std::vector<std::string> algorithms;
    std::string model_path;
    std::string video_path;
    std::string image1_path;
    std::string image2_path;
    std::string output_path = "output";
    bool save_visualization = true;
    bool show_window = false;
    bool benchmark_mode = false;
    bool save_csv = false;
    std::string csv_filename = "benchmark_results.csv";
};

void printUsage(const char* program_name) {
    std::cout << "Usage: " << program_name << " [OPTIONS]\n\n";
    std::cout << "Modes:\n";
    std::cout << "  video   Process a video file\n";
    std::cout << "  image   Process two images\n";
    std::cout << "  benchmark   Compare multiple algorithms\n\n";
    std::cout << "Required Options:\n";
    std::cout << "  --mode, -m MODE              Processing mode (video, image, benchmark)\n";
    std::cout << "  --algorithm, -a ALGO         Algorithm to use (can be specified multiple times)\n\n";
    std::cout << "Input Options:\n";
    std::cout << "  --video, -v PATH             Video file path (for video mode)\n";
    std::cout << "  --image1, -1 PATH            First image path (for image mode)\n";
    std::cout << "  --image2, -2 PATH            Second image path (for image mode)\n";
    std::cout << "  --model, -p PATH             Model path (required for Optical Flow algorithm)\n\n";
    std::cout << "Output Options:\n";
    std::cout << "  --output, -o PATH            Output file prefix (default: output)\n";
    std::cout << "  --show, -s                   Show visualization window\n";
    std::cout << "  --csv FILE                   Save benchmark results to CSV file\n\n";
    std::cout << "Other Options:\n";
    std::cout << "  --list, -l                   List available algorithms\n";
    std::cout << "  --help, -h                   Show this help message\n\n";
    std::cout << "Examples:\n";
    std::cout << "  " << program_name << " -m video -a farneback -v video.mp4\n";
    std::cout << "  " << program_name << " -m image -a optical-flow -p optical_flow_model.pt -1 img1.jpg -2 img2.jpg\n";
    std::cout << "  " << program_name << " -m benchmark -a farneback -a dis -a lk -v video.mp4 --csv results.csv\n";
}

bool parseArguments(int argc, char** argv, ProgramOptions& options) {
    static struct option long_options[] = {
        {"mode", required_argument, 0, 'm'},
        {"algorithm", required_argument, 0, 'a'},
        {"video", required_argument, 0, 'v'},
        {"image1", required_argument, 0, '1'},
        {"image2", required_argument, 0, '2'},
        {"model", required_argument, 0, 'p'},
        {"output", required_argument, 0, 'o'},
        {"show", no_argument, 0, 's'},
        {"csv", required_argument, 0, 'c'},
        {"list", no_argument, 0, 'l'},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}
    };

    int opt;
    int option_index = 0;
    bool list_algorithms = false;

    while ((opt = getopt_long(argc, argv, "m:a:v:1:2:p:o:sc:lh", long_options, &option_index)) != -1) {
        switch (opt) {
            case 'm':
                options.mode = optarg;
                break;
            case 'a':
                options.algorithms.push_back(optarg);
                break;
            case 'v':
                options.video_path = optarg;
                break;
            case '1':
                options.image1_path = optarg;
                break;
            case '2':
                options.image2_path = optarg;
                break;
            case 'p':
                options.model_path = optarg;
                break;
            case 'o':
                options.output_path = optarg;
                break;
            case 's':
                options.show_window = true;
                break;
            case 'c':
                options.save_csv = true;
                options.csv_filename = optarg;
                break;
            case 'l':
                list_algorithms = true;
                break;
            case 'h':
                return false;
            default:
                return false;
        }
    }

    if (list_algorithms) {
        OpticalFlowFactory::printAvailableAlgorithms();
        exit(0);
    }

    return true;
}

bool validateOptions(ProgramOptions& options) {
    if (options.mode.empty()) {
        std::cerr << "Error: Mode must be specified (-m or --mode)\n";
        return false;
    }

    if (options.algorithms.empty()) {
        std::cerr << "Error: At least one algorithm must be specified (-a or --algorithm)\n";
        return false;
    }

    options.benchmark_mode = (options.mode == "benchmark" || options.algorithms.size() > 1);

    if (options.mode == "video") {
        if (options.video_path.empty()) {
            std::cerr << "Error: Video path required for video mode (-v or --video)\n";
            return false;
        }
    } else if (options.mode == "image") {
        if (options.image1_path.empty() || options.image2_path.empty()) {
            std::cerr << "Error: Both image paths required for image mode (-1 and -2)\n";
            return false;
        }
    } else if (options.mode == "benchmark") {
        if (options.video_path.empty() && (options.image1_path.empty() || options.image2_path.empty())) {
            std::cerr << "Error: Video or image paths required for benchmark mode\n";
            return false;
        }
    } else {
        std::cerr << "Error: Invalid mode. Use 'video', 'image', or 'benchmark'\n";
        return false;
    }

    // Check if Optical Flow is in algorithms and model path is provided
    for (const auto& algo : options.algorithms) {
        std::string lower_algo = algo;
        std::transform(lower_algo.begin(), lower_algo.end(), lower_algo.begin(), ::tolower);
        if (lower_algo == "optical-flow" && options.model_path.empty()) {
            std::cerr << "Error: Model path required for Optical Flow algorithm (-p or --model)\n";
            return false;
        }
    }

    return true;
}

void processVideo(const ProgramOptions& options) {
    cv::VideoCapture cap(options.video_path);
    if (!cap.isOpened()) {
        std::cerr << "Error: Cannot open video file: " << options.video_path << std::endl;
        return;
    }

    int frame_width = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int frame_height = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    double fps = cap.get(cv::CAP_PROP_FPS);

    std::vector<BenchmarkStats> all_stats;

    // Process with each algorithm
    for (const auto& algo_name : options.algorithms) {
        std::cout << "\n" << std::string(60, '=') << std::endl;
        std::cout << "Processing with algorithm: " << algo_name << std::endl;
        std::cout << std::string(60, '=') << std::endl;

        try {
            // Create strategy
            auto strategy = OpticalFlowFactory::createByName(algo_name, options.model_path);
            std::cout << "\n" << strategy->getInfo() << std::endl << std::endl;

            // Create benchmark
            Benchmark benchmark;

            // Create video writer
            std::string output_filename = options.output_path + "_" + algo_name + ".avi";
            cv::VideoWriter video_out(output_filename, cv::VideoWriter::fourcc('M','J','P','G'),
                                     fps, cv::Size(frame_width * 2, frame_height));

            // Reset video to beginning
            cap.set(cv::CAP_PROP_POS_FRAMES, 0);

            cv::Mat frame, prev_frame;
            int frame_count = 0;

            while (cap.read(frame)) {
                if (prev_frame.empty()) {
                    prev_frame = frame.clone();
                    continue;
                }

                // Compute optical flow
                cv::Mat flow = strategy->compute(prev_frame, frame);
                benchmark.addMeasurement(strategy->getLastComputeTime());

                if (!flow.empty()) {
                    // Visualize
                    cv::Mat flow_vis = strategy->visualize(flow);

                    // Resize to match original frame size
                    if (flow_vis.size() != frame.size()) {
                        cv::resize(flow_vis, flow_vis, frame.size());
                    }

                    // Create side-by-side display
                    cv::Mat display(frame_height, frame_width * 2, CV_8UC3);
                    frame.copyTo(display(cv::Rect(0, 0, frame_width, frame_height)));
                    flow_vis.copyTo(display(cv::Rect(frame_width, 0, frame_width, frame_height)));

                    // Write to video
                    video_out.write(display);

                    // Show window if requested
                    if (options.show_window) {
                        cv::imshow("Original | Flow", display);
                        if (cv::waitKey(1) == 'q') break;
                    }
                }

                prev_frame = frame.clone();
                frame_count++;

                if (frame_count % 10 == 0) {
                    std::cout << "Processed " << frame_count << " frames..." << std::endl;
                }
            }

            video_out.release();

            // Calculate and print statistics
            auto stats = benchmark.calculateStats(strategy->getName(), strategy->usesGPU());
            stats.print();
            all_stats.push_back(stats);

            std::cout << "Output saved to: " << output_filename << std::endl;

        } catch (const std::exception& e) {
            std::cerr << "Error processing with " << algo_name << ": " << e.what() << std::endl;
            continue;
        }
    }

    cap.release();
    cv::destroyAllWindows();

    // Print comparison if multiple algorithms
    if (all_stats.size() > 1) {
        Benchmark::printComparison(all_stats);

        if (options.save_csv) {
            Benchmark::saveToCSV(options.csv_filename, all_stats);
        }
    }
}

void processImages(const ProgramOptions& options) {
    cv::Mat image1 = cv::imread(options.image1_path);
    cv::Mat image2 = cv::imread(options.image2_path);

    if (image1.empty() || image2.empty()) {
        std::cerr << "Error: Cannot load images" << std::endl;
        return;
    }

    std::vector<BenchmarkStats> all_stats;

    // Process with each algorithm
    for (const auto& algo_name : options.algorithms) {
        std::cout << "\n" << std::string(60, '=') << std::endl;
        std::cout << "Processing with algorithm: " << algo_name << std::endl;
        std::cout << std::string(60, '=') << std::endl;

        try {
            // Create strategy
            auto strategy = OpticalFlowFactory::createByName(algo_name, options.model_path);
            std::cout << "\n" << strategy->getInfo() << std::endl << std::endl;

            // Create benchmark
            Benchmark benchmark;

            // Compute optical flow
            cv::Mat flow = strategy->compute(image1, image2);
            benchmark.addMeasurement(strategy->getLastComputeTime());

            if (!flow.empty()) {
                // Visualize
                cv::Mat flow_vis = strategy->visualize(flow);

                // Resize to match original image size
                if (flow_vis.size() != image1.size()) {
                    cv::resize(flow_vis, flow_vis, image1.size());
                }

                // Create side-by-side display
                cv::Mat display(image1.rows, image1.cols * 2, CV_8UC3);
                image1.copyTo(display(cv::Rect(0, 0, image1.cols, image1.rows)));
                flow_vis.copyTo(display(cv::Rect(image1.cols, 0, image1.cols, image1.rows)));

                // Save output
                std::string output_filename = options.output_path + "_" + algo_name + ".jpg";
                cv::imwrite(output_filename, display);
                std::cout << "Output saved to: " << output_filename << std::endl;

                // Show window if requested
                if (options.show_window) {
                    cv::imshow("Original | Flow", display);
                    cv::waitKey(0);
                }
            }

            // Calculate and print statistics
            auto stats = benchmark.calculateStats(strategy->getName(), strategy->usesGPU());
            stats.print();
            all_stats.push_back(stats);

        } catch (const std::exception& e) {
            std::cerr << "Error processing with " << algo_name << ": " << e.what() << std::endl;
            continue;
        }
    }

    cv::destroyAllWindows();

    // Print comparison if multiple algorithms
    if (all_stats.size() > 1) {
        Benchmark::printComparison(all_stats);

        if (options.save_csv) {
            Benchmark::saveToCSV(options.csv_filename, all_stats);
        }
    }
}

int main(int argc, char** argv) {
    ProgramOptions options;

    if (!parseArguments(argc, argv, options)) {
        printUsage(argv[0]);
        return 1;
    }

    if (!validateOptions(options)) {
        std::cerr << "\nUse --help or -h for usage information\n";
        return 1;
    }

    // Process based on mode
    if (options.mode == "video" || options.mode == "benchmark") {
        if (!options.video_path.empty()) {
            processVideo(options);
        } else {
            processImages(options);
        }
    } else if (options.mode == "image") {
        processImages(options);
    }

    return 0;
}
