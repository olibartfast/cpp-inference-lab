#ifndef BENCHMARK_HPP
#define BENCHMARK_HPP

#include "optical_flow_strategy.hpp"
#include <vector>
#include <string>
#include <chrono>
#include <numeric>
#include <algorithm>
#include <fstream>
#include <iomanip>

/**
 * @brief Statistics for benchmark results
 */
struct BenchmarkStats {
    std::string algorithm_name;
    int frame_count;
    double total_time;
    double min_time;
    double max_time;
    double avg_time;
    double median_time;
    double std_deviation;
    double fps;
    bool uses_gpu;

    void print() const {
        std::cout << "\n" << std::string(60, '=') << std::endl;
        std::cout << "Algorithm: " << algorithm_name << std::endl;
        std::cout << std::string(60, '=') << std::endl;
        std::cout << "Device: " << (uses_gpu ? "GPU" : "CPU") << std::endl;
        std::cout << "Frames processed: " << frame_count << std::endl;
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Total time: " << total_time << " seconds" << std::endl;
        std::cout << "Average time per frame: " << avg_time << " seconds" << std::endl;
        std::cout << "Min time: " << min_time << " seconds" << std::endl;
        std::cout << "Max time: " << max_time << " seconds" << std::endl;
        std::cout << "Median time: " << median_time << " seconds" << std::endl;
        std::cout << "Std deviation: " << std_deviation << " seconds" << std::endl;
        std::cout << "Average FPS: " << fps << std::endl;
        std::cout << std::string(60, '=') << std::endl;
    }
};

/**
 * @brief Benchmark manager for optical flow algorithms
 */
class Benchmark {
public:
    Benchmark() = default;

    /**
     * @brief Add a timing measurement
     * @param time_seconds Time in seconds
     */
    void addMeasurement(double time_seconds) {
        measurements_.push_back(time_seconds);
    }

    /**
     * @brief Calculate statistics from measurements
     * @param algorithm_name Name of the algorithm
     * @param uses_gpu Whether GPU was used
     * @return Benchmark statistics
     */
    BenchmarkStats calculateStats(const std::string& algorithm_name, bool uses_gpu) const {
        if (measurements_.empty()) {
            return BenchmarkStats();
        }

        BenchmarkStats stats;
        stats.algorithm_name = algorithm_name;
        stats.frame_count = measurements_.size();
        stats.uses_gpu = uses_gpu;

        // Total time
        stats.total_time = std::accumulate(measurements_.begin(), measurements_.end(), 0.0);

        // Min and max
        stats.min_time = *std::min_element(measurements_.begin(), measurements_.end());
        stats.max_time = *std::max_element(measurements_.begin(), measurements_.end());

        // Average
        stats.avg_time = stats.total_time / stats.frame_count;

        // Median
        std::vector<double> sorted_measurements = measurements_;
        std::sort(sorted_measurements.begin(), sorted_measurements.end());
        if (sorted_measurements.size() % 2 == 0) {
            stats.median_time = (sorted_measurements[sorted_measurements.size() / 2 - 1] +
                               sorted_measurements[sorted_measurements.size() / 2]) / 2.0;
        } else {
            stats.median_time = sorted_measurements[sorted_measurements.size() / 2];
        }

        // Standard deviation
        double sum_squared_diff = 0.0;
        for (double measurement : measurements_) {
            double diff = measurement - stats.avg_time;
            sum_squared_diff += diff * diff;
        }
        stats.std_deviation = std::sqrt(sum_squared_diff / stats.frame_count);

        // FPS
        stats.fps = 1.0 / stats.avg_time;

        return stats;
    }

    /**
     * @brief Clear all measurements
     */
    void clear() {
        measurements_.clear();
    }

    /**
     * @brief Get number of measurements
     * @return Number of measurements
     */
    size_t getMeasurementCount() const {
        return measurements_.size();
    }

    /**
     * @brief Save results to CSV file
     * @param filename Output filename
     * @param stats Statistics to save
     */
    static void saveToCSV(const std::string& filename, const std::vector<BenchmarkStats>& stats) {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Failed to open file: " << filename << std::endl;
            return;
        }

        // Write header
        file << "Algorithm,Device,Frames,Total_Time(s),Avg_Time(s),Min_Time(s),Max_Time(s),"
             << "Median_Time(s),Std_Dev(s),FPS\n";

        // Write data
        for (const auto& stat : stats) {
            file << stat.algorithm_name << ","
                 << (stat.uses_gpu ? "GPU" : "CPU") << ","
                 << stat.frame_count << ","
                 << std::fixed << std::setprecision(6)
                 << stat.total_time << ","
                 << stat.avg_time << ","
                 << stat.min_time << ","
                 << stat.max_time << ","
                 << stat.median_time << ","
                 << stat.std_deviation << ","
                 << stat.fps << "\n";
        }

        file.close();
        std::cout << "\nBenchmark results saved to: " << filename << std::endl;
    }

    /**
     * @brief Compare multiple algorithms and print summary
     * @param stats_list List of benchmark statistics to compare
     */
    static void printComparison(const std::vector<BenchmarkStats>& stats_list) {
        if (stats_list.empty()) {
            return;
        }

        std::cout << "\n" << std::string(80, '=') << std::endl;
        std::cout << "BENCHMARK COMPARISON" << std::endl;
        std::cout << std::string(80, '=') << std::endl;
        std::cout << std::left << std::setw(20) << "Algorithm"
                  << std::setw(10) << "Device"
                  << std::setw(12) << "Avg Time(s)"
                  << std::setw(10) << "FPS"
                  << std::setw(12) << "Std Dev(s)" << std::endl;
        std::cout << std::string(80, '-') << std::endl;

        for (const auto& stats : stats_list) {
            std::cout << std::left << std::setw(20) << stats.algorithm_name
                      << std::setw(10) << (stats.uses_gpu ? "GPU" : "CPU")
                      << std::fixed << std::setprecision(6)
                      << std::setw(12) << stats.avg_time
                      << std::setw(10) << std::setprecision(2) << stats.fps
                      << std::setw(12) << std::setprecision(6) << stats.std_deviation << std::endl;
        }

        // Find fastest algorithm
        auto fastest = std::min_element(stats_list.begin(), stats_list.end(),
            [](const BenchmarkStats& a, const BenchmarkStats& b) {
                return a.avg_time < b.avg_time;
            });

        std::cout << std::string(80, '=') << std::endl;
        std::cout << "Fastest: " << fastest->algorithm_name
                  << " (" << fastest->avg_time << "s per frame, "
                  << fastest->fps << " FPS)" << std::endl;
        std::cout << std::string(80, '=') << std::endl;
    }

private:
    std::vector<double> measurements_;
};

#endif // BENCHMARK_HPP
