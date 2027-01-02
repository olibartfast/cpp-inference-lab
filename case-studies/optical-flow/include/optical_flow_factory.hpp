#ifndef OPTICAL_FLOW_FACTORY_HPP
#define OPTICAL_FLOW_FACTORY_HPP

#include "optical_flow_strategy.hpp"
#include "optical_flow_model_strategy.hpp"
#include "dense_flow_strategy.hpp"
#include "sparse_flow_strategy.hpp"
#include <memory>
#include <string>
#include <map>
#include <stdexcept>

/**
 * @brief Factory class for creating optical flow strategy instances
 *
 * This factory implements the Factory pattern to create different types
 * of optical flow algorithms based on a string identifier.
 */
class OpticalFlowFactory {
public:
    enum class AlgorithmType {
        OPTICAL_FLOW,
        FARNEBACK,
        DIS_ULTRAFAST,
        DIS_FAST,
        DIS_MEDIUM,
        LUCAS_KANADE,
#ifdef HAVE_OPENCV_CUDAOPTFLOW
        FARNEBACK_CUDA,
#endif
    };

    /**
     * @brief Create an optical flow strategy by type
     * @param type The algorithm type
     * @param params Optional algorithm-specific parameters (e.g., model path for Optical Flow)
     * @return Shared pointer to the created strategy
     */
    static OpticalFlowStrategyPtr create(AlgorithmType type, const std::string& params = "") {
        OpticalFlowStrategyPtr strategy;

        switch (type) {
            case AlgorithmType::OPTICAL_FLOW:
                strategy = std::make_shared<OpticalFlowModelStrategy>();
                break;

            case AlgorithmType::FARNEBACK:
                strategy = std::make_shared<FarnebackStrategy>();
                break;

            case AlgorithmType::DIS_ULTRAFAST:
                strategy = std::make_shared<DISStrategy>(DISStrategy::ULTRAFAST);
                break;

            case AlgorithmType::DIS_FAST:
                strategy = std::make_shared<DISStrategy>(DISStrategy::FAST);
                break;

            case AlgorithmType::DIS_MEDIUM:
                strategy = std::make_shared<DISStrategy>(DISStrategy::MEDIUM);
                break;

            case AlgorithmType::LUCAS_KANADE:
                strategy = std::make_shared<LucasKanadeStrategy>();
                break;

#ifdef HAVE_OPENCV_CUDAOPTFLOW
            case AlgorithmType::FARNEBACK_CUDA:
                strategy = std::make_shared<FarnebackCudaStrategy>();
                break;
#endif

            default:
                throw std::runtime_error("Unknown algorithm type");
        }

        if (strategy && !strategy->initialize(params)) {
            throw std::runtime_error("Failed to initialize algorithm: " + strategy->getName());
        }

        return strategy;
    }

    /**
     * @brief Create an optical flow strategy by name
     * @param name The algorithm name (case-insensitive)
     * @param params Optional algorithm-specific parameters
     * @return Shared pointer to the created strategy
     */
    static OpticalFlowStrategyPtr createByName(const std::string& name, const std::string& params = "") {
        static std::map<std::string, AlgorithmType> name_map = {
            {"optical-flow", AlgorithmType::OPTICAL_FLOW},
            {"farneback", AlgorithmType::FARNEBACK},
            {"dis-ultrafast", AlgorithmType::DIS_ULTRAFAST},
            {"dis-fast", AlgorithmType::DIS_FAST},
            {"dis-medium", AlgorithmType::DIS_MEDIUM},
            {"dis", AlgorithmType::DIS_MEDIUM}, // Default DIS preset
            {"lucas-kanade", AlgorithmType::LUCAS_KANADE},
            {"lk", AlgorithmType::LUCAS_KANADE},
#ifdef HAVE_OPENCV_CUDAOPTFLOW
            {"farneback-cuda", AlgorithmType::FARNEBACK_CUDA},
#endif
        };

        std::string lower_name = name;
        std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(), ::tolower);

        auto it = name_map.find(lower_name);
        if (it == name_map.end()) {
            throw std::runtime_error("Unknown algorithm name: " + name);
        }

        return create(it->second, params);
    }

    /**
     * @brief Get a list of available algorithm names
     * @return Vector of algorithm names
     */
    static std::vector<std::string> getAvailableAlgorithms() {
        std::vector<std::string> algorithms = {
            "optical-flow",
            "farneback",
            "dis-ultrafast",
            "dis-fast",
            "dis-medium",
            "lucas-kanade (lk)",
        };

#ifdef HAVE_OPENCV_CUDAOPTFLOW
        algorithms.push_back("farneback-cuda");
#endif

        return algorithms;
    }

    /**
     * @brief Print available algorithms to stdout
     */
    static void printAvailableAlgorithms() {
        std::cout << "Available Optical Flow Algorithms:" << std::endl;
        std::cout << "===================================" << std::endl;

        auto algorithms = getAvailableAlgorithms();
        for (size_t i = 0; i < algorithms.size(); ++i) {
            std::cout << (i + 1) << ". " << algorithms[i] << std::endl;
        }

        std::cout << "\nUsage: Specify algorithm name with --algorithm or -a flag" << std::endl;
        std::cout << "Example: --algorithm optical-flow or -a farneback" << std::endl;
    }
};

#endif // OPTICAL_FLOW_FACTORY_HPP
